"""Import, train, and run paired experiments from a local shell."""

import argparse
import json
import sys
from datetime import date
from pathlib import Path

from .data import DEFAULT_SYMBOLS, DataStore
from .evaluation import run_experiment, save_report
from .forecasting import Forecaster, choose_plan
from .schemas import Experiment
from .settings import Settings, WorkbenchError


def configure():
    parser = argparse.ArgumentParser(prog="python -m app.cli", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list", help="Show local datasets and provenance")
    commands.add_parser("fixture", help="Generate the explicitly synthetic test dataset")
    prices = commands.add_parser("import-csv", help="Import adjusted ETF or equity prices")
    prices.add_argument("files", type=Path, nargs="*", help="Daily CSV files containing a Symbol column")
    prices.add_argument("--single", action="append", default=[], metavar="SYMBOL=PATH", help="Map a single-symbol CSV to its symbol")
    prices.add_argument("--label", required=True)
    prices.add_argument("--source", required=True)
    prices.add_argument("--download-date", type=date.fromisoformat)
    prices.add_argument("--benchmark", default="SPY")
    prices.add_argument("--adjusted", action="store_true", help="Certify that bare Open and Close are total-return adjusted")
    french = commands.add_parser("import-french", help="Import the official French daily industry and factor CSV files or ZIP archives")
    french.add_argument("--industries", required=True, type=Path)
    french.add_argument("--factors", required=True, type=Path)
    french.add_argument("--label", default="Kenneth French daily industry portfolios")
    french.add_argument("--download-date", type=date.fromisoformat)
    yahoo = commands.add_parser("download", help="Download Yahoo Finance prices if enabled and permitted")
    yahoo.add_argument("--symbols", nargs="+", default=list(DEFAULT_SYMBOLS))
    yahoo.add_argument("--benchmark", default="SPY")
    yahoo.add_argument("--start", required=True, type=date.fromisoformat)
    yahoo.add_argument("--end", required=True, type=date.fromisoformat)
    yahoo.add_argument("--label", default="Yahoo Finance market history")
    for command in ("train", "evaluate"):
        task = commands.add_parser(command, help="Fit and cache forecasts" if command == "train" else "Run and export an offline experiment")
        task.add_argument("--config", type=Path, required=True)
        task.add_argument("--dataset", help="Override the dataset ID in the experiment configuration")
        if command == "evaluate":
            task.add_argument("--output", type=Path, help="Parent directory for the experiment report and CSV files")
            task.add_argument("--start", type=date.fromisoformat, help="Override the requested test-window start")
            task.add_argument("--end", type=date.fromisoformat, help="Override the requested test-window end")
            task.add_argument("--backend", choices=["rules", "ollama", "api"], help="Override the inference backend")
            task.add_argument("--cache-only", action="store_true", help="Require a cached response for LLM decisions")
    return parser


def run(args, settings):
    store = DataStore(settings.home)
    if args.command == "list":
        return store.list()
    if args.command == "fixture":
        return store.fixture()
    if args.command == "import-csv":
        imports = [(path.name, path.read_bytes(), None) for path in args.files]
        for mapping in args.single:
            symbol, delimiter, source = mapping.partition("=")
            if not delimiter or not symbol or not source:
                raise WorkbenchError("Use --single SYMBOL=PATH for a file without a Symbol column.")
            path = Path(source)
            imports.append((path.name, path.read_bytes(), symbol))
        return store.import_prices(imports, args.label, args.source, args.download_date, args.benchmark, args.adjusted)
    if args.command == "import-french":
        return store.import_french((args.industries.name, args.industries.read_bytes()),
                                   (args.factors.name, args.factors.read_bytes()), args.label, args.download_date)
    if args.command == "download":
        return store.download_yahoo(settings, args.symbols, args.start, args.end, args.benchmark, args.label)

    raw = json.loads(args.config.read_text(encoding="utf-8-sig"))
    if not isinstance(raw, dict):
        raise WorkbenchError("The experiment configuration must be a JSON object.")
    if args.dataset:
        raw["dataset"] = args.dataset
    if args.command == "evaluate":
        for field in ("start", "end", "backend", "cache_only"):
            value = getattr(args, field)
            if value:
                raw[field] = value
    config = Experiment.model_validate(raw)
    if args.command == "train":
        market = store.market(config)
        plan = choose_plan(market.index, config.split)
        engine = Forecaster(settings.home)
        return {"split": plan.describe(), "models": [
            engine.train(market, plan, model, config.seed)["metadata"] for model in config.forecast_models
        ]}
    report = run_experiment(settings, config)
    output = args.output or settings.home / "experiments" / "results"
    directory = save_report(output, report)
    return {"id": report["id"], "directory": str(directory.resolve()), "period": report["actual_period"],
            "data_kind": report["dataset"]["kind_label"]}


def main():
    args = configure().parse_args()
    try:
        result = run(args, Settings.load())
    except (ValueError, FileNotFoundError) as exc:
        print(str(exc), file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2, ensure_ascii=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
