"""Versioned inputs for adjusted-price and return-only research."""

import csv
import hashlib
import io
import re
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from zipfile import BadZipFile, ZipFile

import numpy as np
import pandas as pd

from .audit import FILE_LOCK, atomic_bytes, read_json, timestamp, write_json
from .settings import WorkbenchError, fingerprint

DEFAULT_SYMBOLS = ("SPY", "QQQ", "DIA", "IWM", "XLK", "XLF", "XLE", "XLV", "AAPL", "MSFT", "AMZN")
FRENCH_SOURCE = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html"
EXECUTION = {
    "adjusted_open": "Decision after close · execution and daily marks at the next open",
    "lagged_close": "Decision after close · execution at the following session's close",
}
KINDS = {
    "etf": "ETF / equity historical prices",
    "french": "French synthetic portfolio · published daily returns",
    "synthetic": "Synthetic fixture · simulated prices",
}
MAX_UPLOAD = 32 * 1024 * 1024


def symbol_code(value):
    code = value.strip().upper()
    if not re.fullmatch(r"[A-Z0-9^][A-Z0-9._=^\-]{0,29}", code):
        raise WorkbenchError(f"Invalid symbol {value!r}.")
    return code


def datestr(value):
    return pd.Timestamp(value).date().isoformat()


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _date_series(values, template="%Y-%m-%d"):
    try:
        return pd.to_datetime(values, format=template, errors="raise")
    except ValueError as exc:
        raise WorkbenchError(f"Invalid session date. Use {template}.") from exc


def _csv_prices(raw, symbol, adjusted):
    try:
        frame = pd.read_csv(io.BytesIO(raw), encoding="utf-8-sig", float_precision="round_trip", keep_default_na=False)
    except (UnicodeError, pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
        raise WorkbenchError("Provide a readable UTF-8 daily CSV file.") from exc
    frame.columns = [re.sub(r"[\s-]+", "_", col.strip().lower()) for col in frame.columns]
    if frame.columns.duplicated().any() or "date" not in frame or frame.empty:
        raise WorkbenchError("Provide a nonempty CSV with a Date column and unique headers.")
    if not frame["date"].astype(str).str.fullmatch(r"\d{4}-\d{2}-\d{2}").all():
        raise WorkbenchError("Use daily session dates in YYYY-MM-DD format.")
    frame["date"] = _date_series(frame["date"])
    if "symbol" not in frame:
        if not symbol:
            raise WorkbenchError("Supply a Symbol column or set the symbol of the single-symbol file.")
        frame["symbol"] = symbol
    frame["symbol"] = frame["symbol"].fillna("").astype(str).map(symbol_code)

    if {"adj_close", "adj_open"}.issubset(frame.columns):
        close = pd.to_numeric(frame["adj_close"], errors="coerce")
        opening = pd.to_numeric(frame["adj_open"], errors="coerce")
    elif {"open", "close", "adj_close"}.issubset(frame.columns):
        close = pd.to_numeric(frame["adj_close"], errors="coerce")
        raw_open = pd.to_numeric(frame["open"], errors="coerce")
        raw_close = pd.to_numeric(frame["close"], errors="coerce")
        if not ((raw_open > 0) & (raw_close > 0) & np.isfinite(raw_open) & np.isfinite(raw_close)).all():
            raise WorkbenchError("Raw Open and Close must be positive and finite to derive adjusted opens.")
        opening = raw_open * (close / raw_close)
    elif adjusted and {"open", "close"}.issubset(frame.columns):
        close = pd.to_numeric(frame["close"], errors="coerce")
        opening = pd.to_numeric(frame["open"], errors="coerce")
    else:
        raise WorkbenchError("Provide Adj Open and Adj Close, or Open/Close/Adj Close. Certify adjustment for Open/Close alone.")
    if not ((opening > 0) & (close > 0) & np.isfinite(opening) & np.isfinite(close)).all():
        raise WorkbenchError("Adjusted opens and closes must be positive and finite.")
    if frame.duplicated(["date", "symbol"]).any():
        raise WorkbenchError("A CSV must contain a single observation per symbol and session.")
    return frame[["date", "symbol"]].assign(adj_open=opening, adj_close=close)


def _french_csv(raw):
    if raw.startswith(b"PK"):
        try:
            with ZipFile(io.BytesIO(raw)) as archive:
                members = [member for member in archive.infolist() if member.filename.lower().endswith(".csv")]
                if len(members) != 1 or members[0].file_size > MAX_UPLOAD:
                    raise WorkbenchError("Use a French ZIP with one daily CSV file up to 32 MiB.")
                raw = archive.read(members[0])
        except (BadZipFile, RuntimeError, NotImplementedError) as exc:
            raise WorkbenchError("The French download is not a readable CSV archive.") from exc
    return list(csv.reader(io.StringIO(raw.decode("utf-8-sig", errors="replace"))))


def _french_table(raw, *, industry=False):
    rows = _french_csv(raw)
    header = None
    observations = []
    if industry:
        # The official industry file also contains a second equal-weighted table.
        section = next((i for i, row in enumerate(rows) if row and "value weighted returns" in row[0].lower()), None)
        if section is None and any(row and "equal weighted returns" in row[0].lower() for row in rows):
            raise WorkbenchError("The industry file must include the daily value-weighted table.")
        if section is not None:
            if "daily" not in rows[section][0].lower():
                raise WorkbenchError("Download a daily industry portfolio file.")
            rows = rows[section + 1:]
    for row in rows:
        if not row or not any(field.strip() for field in row):
            if observations:
                break
            continue
        if re.fullmatch(r"\d{8}", row[0].strip()):
            observations.append(row)
        elif observations:
            break
        else:
            header = row
    if not observations or not header or len(header) < 2 or any(len(row) != len(header) for row in observations):
        raise WorkbenchError("Use the daily table in the original Kenneth French CSV format.")
    names = [symbol_code(name) for name in header[1:]]
    if len(names) != len(set(names)):
        raise WorkbenchError("The French file contains duplicate column names.")
    result = pd.DataFrame(observations, columns=["date", *names]).set_index("date")
    result.index = _date_series(result.index.str.strip(), "%Y%m%d").rename("date")
    if result.index.has_duplicates:
        raise WorkbenchError("The French file contains duplicate sessions.")
    numeric = result.apply(pd.to_numeric, errors="coerce").replace([-99.99, -999.0], np.nan) / 100
    return numeric.replace([np.inf, -np.inf], np.nan).sort_index()


class DataStore:
    def __init__(self, home):
        self.raw = home / "data" / "raw"
        self.processed = home / "data" / "processed"

    def list(self):
        records = [read_json(path) for path in self.processed.glob("*/manifest.json")]
        return sorted(records, key=lambda item: (item["kind"] == "synthetic", item["label"].casefold(), item["id"]))

    def get(self, dataset_id):
        if not re.fullmatch(r"[a-z0-9-]{1,80}", dataset_id):
            raise WorkbenchError("Invalid dataset identifier.")
        catalog = self.processed / dataset_id / "manifest.json"
        if not catalog.exists():
            raise FileNotFoundError("Dataset not found. Import the recorded source files first.")
        return read_json(catalog)

    def _store(self, kind, label, source, download_date, files, frame, benchmark, *, factors=()):
        label = label.strip()
        if not 1 <= len(label) <= 100 or not 1 <= len(source.strip()) <= 500:
            raise WorkbenchError("Supply a dataset name (1–100 characters) and source description (1–500).")
        if download_date:
            try:
                download_date = date.fromisoformat(str(download_date)).isoformat()
            except ValueError as exc:
                raise WorkbenchError("Use YYYY-MM-DD for the source download date.") from exc
        else:
            download_date = None
        sources = []
        for index, (role, original, raw) in enumerate(files, 1):
            original = str(original).replace("\\", "/").rsplit("/", 1)[-1]
            filename = f"{index:02d}-{re.sub(r'[^A-Za-z0-9._-]', '_', original)[:120]}"
            sources.append({
                "role": role, "source_file": original, "stored_file": filename,
                "sha256": _sha(raw), "bytes": len(raw),
            })
        frame = frame.sort_values(["date", "symbol"])
        summary = frame.groupby("symbol")["date"].agg(["min", "max", "size"])
        series = {
            name: {"start": datestr(row["min"]), "end": datestr(row["max"]), "observations": int(row["size"])}
            for name, row in summary.iterrows()
        }
        assets = [name for name in series if name not in factors]
        if benchmark not in assets:
            raise WorkbenchError(f"The benchmark {benchmark} is missing from the import.")
        if len(assets) < 2:
            raise WorkbenchError("The dataset must contain a benchmark and at least one long instrument.")
        trade_assets = [s for s in assets if s != benchmark]
        preferred = [name for name in ("QQQ", "DIA", "IWM", "SIM-QQQ", "SIM-DIA", "SIM-IWM") if name in trade_assets]
        defaults = preferred or trade_assets[:3]
        normalized = frame.to_csv(index=False, date_format="%Y-%m-%d", float_format="%.17g", lineterminator="\n").encode("utf-8")
        identity = {
            "label": label, "kind": kind, "source": source.strip(), "download_date": download_date,
            "files": sources, "normalized_sha256": _sha(normalized), "benchmark": benchmark,
            "factor_columns": list(factors),
        }
        dataset_id = f"{kind}-{fingerprint(identity)[:20]}"
        execution = "lagged_close" if kind == "french" else "adjusted_open"
        manifest = {
            **identity, "id": dataset_id, "kind_label": KINDS[kind], "imported_at": timestamp(),
            "coverage": {"start": datestr(frame.date.min()), "end": datestr(frame.date.max())},
            "series": series, "symbols": assets, "default_symbols": defaults, "execution": execution,
        }
        base = self.processed / dataset_id
        with FILE_LOCK:
            if (base / "manifest.json").exists():
                return self.get(dataset_id)
            for entry, (_, _, raw) in zip(sources, files):
                atomic_bytes(self.raw / dataset_id / entry["stored_file"], raw)
            atomic_bytes(base / "observations.csv", normalized)
            write_json(base / "manifest.json", manifest)
        return manifest

    def import_prices(self, files, label, source, download_date=None, benchmark="SPY", adjusted=False, *, kind="etf"):
        frames = [_csv_prices(raw, symbol, adjusted) for _, raw, symbol in files]
        if not frames:
            raise WorkbenchError("Select at least one daily price CSV.")
        frame = pd.concat(frames, ignore_index=True)
        if frame.duplicated(["date", "symbol"]).any():
            raise WorkbenchError("Input files repeat at least one symbol and session.")
        originals = [("prices", name, raw) for name, raw, _ in files]
        return self._store(kind, label, source, download_date, originals, frame, symbol_code(benchmark))

    def import_french(self, industry, factors, label="Kenneth French daily industry portfolios", download_date=None):
        industries = _french_table(industry[1], industry=True)
        factor_frame = _french_table(factors[1])
        if not {"MKT-RF", "RF"}.issubset(factor_frame.columns):
            raise WorkbenchError("The market factors file must contain Mkt-RF and RF.")
        extra = list(factor_frame.columns)
        if set(industries.columns).intersection(["MARKET", *extra]):
            raise WorkbenchError("Industry portfolio names conflict with the market factors.")
        joined = industries.join(factor_frame.assign(MARKET=factor_frame["MKT-RF"] + factor_frame["RF"]), how="inner")
        if joined.empty or np.nanmin(joined[["MARKET", *industries.columns]].to_numpy(), initial=0) <= -1:
            raise WorkbenchError("Daily industry and market series must overlap and have valid simple returns above -100%.")
        frame = joined.melt(ignore_index=False, var_name="symbol", value_name="return").dropna().reset_index()
        if frame.empty:
            raise WorkbenchError("No overlapping daily industry and factor observations were found.")
        return self._store(
            "french", label, FRENCH_SOURCE, download_date,
            [("daily value-weighted industries", *industry), ("daily market factors", *factors)],
            frame, "MARKET", factors=extra,
        )

    def download_yahoo(self, settings, symbols, start, end, benchmark, label):
        if not settings.enable_yahoo:
            raise WorkbenchError("Yahoo download is disabled. Use a CSV or enable permitted use in the local settings.")
        if start >= end or end >= date.today():
            raise WorkbenchError("Supply an inclusive historical date range ending before today.")
        symbols = list(dict.fromkeys([symbol_code(benchmark), *map(symbol_code, symbols)]))
        if len(symbols) < 2 or len(symbols) > 25:
            raise WorkbenchError("Select between 2 and 25 symbols including the benchmark.")
        try:
            import yfinance as yf
        except ImportError as exc:
            raise WorkbenchError("Install the optional requirements-yahoo.txt dependencies to download prices.") from exc
        files = []
        for symbol in symbols:
            try:
                prices = yf.Ticker(symbol).history(
                    start=start.isoformat(), end=(end + timedelta(days=1)).isoformat(),
                    interval="1d", actions=False, auto_adjust=True, timeout=15, raise_errors=True,
                )
                if prices.empty or not {"Open", "Close"}.issubset(prices.columns):
                    raise ValueError("no adjusted OHLC data")
                output = prices[["Open", "Close"]].copy()
                output.index = output.index.strftime("%Y-%m-%d")
                raw = output.to_csv(index_label="Date").encode("utf-8")
            except Exception as exc:
                raise WorkbenchError(f"Yahoo download failed for {symbol}: {exc}") from exc
            files.append((f"{symbol}.csv", raw, symbol))
        source = f"Yahoo Finance via yfinance {yf.__version__} · auto_adjust=True · requested {start} to {end} inclusive"
        return self.import_prices(files, label, source, timestamp()[:10], benchmark, adjusted=True)

    def fixture(self, start="2005-01-03", end="2025-12-31", seed=41):
        """An explicit, reproducible sample for UI and integration tests."""
        index = pd.bdate_range(start, end)
        generator = np.random.default_rng(seed)
        count = len(index)
        drift = 0.00025 + 0.0006 * np.sin(np.arange(count) / 51)
        scale = 0.007 + 0.009 * np.sin(np.arange(count) / 183) ** 4
        benchmark = generator.normal(drift, scale)
        frames = []
        for code, beta, noise in [("SPY", 1, 0), ("QQQ", 1.2, 0.005), ("DIA", 0.85, 0.004), ("IWM", 1.1, 0.008)]:
            daily = beta * benchmark + generator.normal(0, noise, count)
            close = 100 * np.exp(np.cumsum(daily))
            opening = close * np.exp(-0.73 * daily)
            frames.append(pd.DataFrame({
                "date": index, "symbol": "SIM-" + code, "adj_open": opening, "adj_close": close,
            }))
        raw = pd.concat(frames).to_csv(index=False, date_format="%Y-%m-%d", float_format="%.17g").encode("utf-8")
        label = "Synthetic market fixture"
        source = f"Generated test fixture v1 · PCG64 seed {seed} · simulated weekdays, no market observations"
        return self.import_prices([("synthetic-fixture.csv", raw, None)], label, source, benchmark="SIM-SPY", kind="synthetic")

    def market(self, scope):
        manifest = self.get(scope.dataset)
        raw = (self.processed / scope.dataset / "observations.csv").read_bytes()
        if _sha(raw) != manifest["normalized_sha256"]:
            raise WorkbenchError("The processed dataset failed its hash check. Reimport it from the original files.")
        frame = pd.read_csv(io.BytesIO(raw), parse_dates=["date"], float_precision="round_trip", keep_default_na=False)
        benchmark = symbol_code(scope.benchmark or manifest["benchmark"])
        if scope.symbols:
            symbols = [symbol_code(value) for value in scope.symbols]
        else:
            symbols = [name for name in manifest["default_symbols"] if name != benchmark]
            symbols = symbols or [name for name in manifest["symbols"] if name != benchmark][:3]
        if benchmark in symbols or len(set(symbols)) != len(symbols):
            raise WorkbenchError("Use distinct long instruments and a separate benchmark.")
        basket = [*symbols, benchmark]
        if missing := set(basket) - set(manifest["symbols"]):
            raise WorkbenchError(f"Unknown or non-investable series: {', '.join(sorted(missing))}.")
        if manifest["kind"] == "french" and benchmark != "MARKET":
            raise WorkbenchError("The French experiment uses MARKET (Mkt-RF + RF) as the hedge benchmark.")
        selected = frame[frame.symbol.isin(basket)]
        coverage = selected.groupby("symbol")["date"].agg(["min", "max"])
        start, end = coverage["min"].max(), coverage["max"].min()
        selected = selected[(selected.date >= start) & (selected.date <= end)]
        fields = ["adj_close", "adj_open"] if manifest["execution"] == "adjusted_open" else ["return"]
        panels = [selected.pivot(index="date", columns="symbol", values=field).reindex(columns=basket) for field in fields]
        if not len(panels[0]) or panels[0].isna().any(axis=None):
            raise WorkbenchError("The selected series lack complete common sessions. Repair gaps or choose a different basket.")
        if len(panels) == 2:
            close, opening = panels
            observed = close.pct_change(fill_method=None)
            execution = opening.pct_change(fill_method=None)
        else:
            observed = execution = panels[0]
        if not np.isfinite(observed.iloc[1:].to_numpy()).all() or not np.isfinite(execution.iloc[1:].to_numpy()).all():
            raise WorkbenchError("The selected series produce non-finite returns.")
        return Market(manifest, frame, benchmark, tuple(symbols), observed, execution)


@dataclass(frozen=True)
class Market:
    manifest: dict
    source: pd.DataFrame
    benchmark: str
    symbols: tuple[str, ...]
    observed: pd.DataFrame
    execution: pd.DataFrame

    @property
    def index(self):
        return self.observed.index

    @property
    def weights(self):
        return np.full(len(self.symbols), 1 / len(self.symbols))

    def through(self, value=None):
        """Resolve a date (including a weekend) to the latest observed session."""
        if value is None:
            return self.index[-1]
        index = self.index.searchsorted(pd.Timestamp(value), side="right") - 1
        if index < 0:
            raise WorkbenchError("The selected date precedes the basket's common history.")
        return self.index[index]

    def history(self, as_of, start=None, focus=None):
        focus = symbol_code(focus or self.benchmark)
        if focus not in self.manifest["symbols"]:
            raise WorkbenchError(f"Chart instrument {focus} is not available.")
        cutoff = pd.Timestamp(as_of)
        selection = self.source[(self.source.symbol == focus) & (self.source.date <= cutoff)].set_index("date")
        if self.manifest["execution"] == "adjusted_open":
            returns = selection["adj_close"].pct_change(fill_method=None)
        else:
            returns = selection["return"]
        index = self.index[self.index <= cutoff]
        index = index[index >= pd.Timestamp(start)] if start else index[-125:]
        if not len(index):
            raise WorkbenchError("The chart range has no sessions at or before the decision date.")
        native_returns = returns.reindex(index)
        if self.manifest["execution"] == "adjusted_open":
            levels = selection["adj_close"].reindex(index)
            first = levels.first_valid_index()
            levels = 100 * (levels / levels.loc[first]) if first is not None else levels
        else:
            first = native_returns.first_valid_index()
            if first is None:
                levels = native_returns
            else:
                growth = (1 + native_returns.loc[first:]).cumprod(skipna=False)
                levels = (100 * growth / growth.iloc[0]).reindex(index)
        bench = self.observed[self.benchmark].loc[:cutoff]
        rolling = bench.rolling(20).std() * np.sqrt(252)
        return {
            "focus": focus, "dates": [datestr(day) for day in index],
            "index_level": values(levels), "returns": values(native_returns),
            "rolling_vol": values(rolling.reindex(index)),
        }


def values(series):
    return [float(value) if np.isfinite(value) else None for value in series]
