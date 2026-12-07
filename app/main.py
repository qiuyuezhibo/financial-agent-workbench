"""Local FastAPI application for forecasting, hedging, replay, and evaluation."""

import logging
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from functools import lru_cache
from threading import Lock
from typing import Annotated
from uuid import uuid4

import pandas as pd
from fastapi import FastAPI, File, Form, HTTPException, Path, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from plotly.offline import get_plotlyjs
from pydantic import Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

from .agent_defs import candidates_for, historical_evidence, public_agents, review_decision
from .audit import Audit
from .backtesting import enrich_curve
from .data import DEFAULT_SYMBOLS, EXECUTION, MAX_UPLOAD, DataStore, datestr
from .evaluation import load_report, report_overview, run_experiment, save_report
from .forecasting import Forecaster, choose_plan
from .hedging import action_grid, validate_ratio
from .ollama import ModelSession
from .portfolio import Account, ENTRY_LAG, LABEL_LAG, mark_block
from .schemas import FORECAST_MODELS, STRATEGIES, Apply, Config, Costs, Experiment, Review, Snapshot
from .settings import ROOT, TITLE, VERSION, Settings, WorkbenchError, fingerprint

logger = logging.getLogger(__name__)
RunId = Annotated[str, Path(pattern=r"^[a-f0-9]{32}$")]


class YahooRequest(Config):
    label: str = Field(min_length=1, max_length=100)
    benchmark: str = Field(default="SPY", max_length=30)
    symbols: list[str] = Field(default_factory=lambda: list(DEFAULT_SYMBOLS), min_length=1, max_length=25)
    start: date
    end: date


def uploaded(file):
    raw = file.file.read(MAX_UPLOAD + 1)
    if not raw or len(raw) > MAX_UPLOAD:
        raise WorkbenchError("Each upload must contain between 1 byte and 32 MiB.")
    return file.filename or "upload.csv", raw


@lru_cache(maxsize=1)
def chart_library():
    return get_plotlyjs().encode("utf-8")


def _scope_key(market, scope, day):
    settings = scope.model_dump(mode="json", include={"split", "seed", "costs", "grid_step", "forecast_model", "current_ratio"})
    return fingerprint({
        **settings, "dataset": market.manifest["id"], "benchmark": market.benchmark,
        "symbols": list(market.symbols), "as_of": datestr(day),
    })


class Jobs:
    def __init__(self, settings, root, transport):
        self.settings = settings
        self.root = root
        self.transport = transport
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="experiment")
        self.tasks = {}
        self.lock = Lock()

    def _update(self, ident, **changes):
        with self.lock:
            self.tasks.setdefault(ident, {"id": ident}).update(changes)

    def start(self, config):
        ident = uuid4().hex
        self._update(ident, status="queued", stage="Queued")
        self.executor.submit(self._run, ident, config)
        return ident

    def _run(self, ident, config):
        def progress(stage, done, total):
            self._update(ident, status="running", stage=stage, done=done, total=total)

        progress("Reading the selected dataset", 0, 1)
        try:
            report = run_experiment(self.settings, config, run_id=ident, progress=progress, transport=self.transport)
            progress("Writing the experiment exports", 0, 1)
            save_report(self.root, report)
        except (WorkbenchError, FileNotFoundError) as exc:
            self._update(ident, status="failed", detail=str(exc))
        except Exception:
            logger.exception("Experiment %s failed", ident)
            self._update(ident, status="failed", detail="The local experiment failed. See the server log for details.")
        else:
            self._update(ident, status="complete", stage="Complete", done=1, total=1)

    def get(self, ident):
        with self.lock:
            if ident in self.tasks:
                return self.tasks[ident].copy()
        if (self.root / ident / "report.json").is_file():
            return {"id": ident, "status": "complete", "stage": "Complete", "done": 1, "total": 1}
        raise FileNotFoundError("Experiment not found.")


def create_app(settings=None, *, model_transport=None):
    settings = settings or Settings.load()
    store = DataStore(settings.home)
    forecaster = Forecaster(settings.home)
    audit = Audit(settings.home)
    results = settings.home / "experiments" / "results"
    jobs = Jobs(settings, results, model_transport)
    service = FastAPI(title=TITLE, version=VERSION)
    service.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost", "[::1]", "testserver"])
    service.mount("/static", StaticFiles(directory=ROOT / "app" / "static"), name="static")
    templates = Jinja2Templates(directory=ROOT / "app" / "templates")

    @service.exception_handler(WorkbenchError)
    def invalid(_request, exc):
        return JSONResponse({"detail": str(exc)}, status_code=422)

    @service.exception_handler(FileNotFoundError)
    def missing(_request, exc):
        return JSONResponse({"detail": str(exc)}, status_code=404)

    @service.get("/", response_class=HTMLResponse)
    def index(request: Request):
        return templates.TemplateResponse(request=request, name="index.html", context={"title": TITLE})

    @service.get("/assets/plotly.js", include_in_schema=False)
    def plotly():
        return Response(chart_library(), media_type="text/javascript", headers={"Cache-Control": "max-age=86400"})

    @service.get("/api/meta")
    def metadata():
        return {
            "agents": public_agents(), "models": FORECAST_MODELS, "strategies": STRATEGIES,
            "backends": {"rules": "Local rules", "ollama": f"Ollama · {settings.ollama_model}",
                         "api": "Configured API" if settings.api_configured else "API · unconfigured"},
            "costs": Costs().model_dump(), "yahoo_enabled": settings.enable_yahoo, "symbols": DEFAULT_SYMBOLS,
        }

    @service.get("/api/datasets")
    def datasets():
        return {"datasets": store.list()}

    @service.post("/api/data/csv", status_code=201)
    def import_csv(
        file: Annotated[UploadFile, File()], label: Annotated[str, Form()], source: Annotated[str, Form()],
        benchmark: Annotated[str, Form()] = "SPY", symbol: Annotated[str, Form()] = "",
        download_date: Annotated[str, Form()] = "", adjusted: Annotated[bool, Form()] = False,
    ):
        filename, raw = uploaded(file)
        return store.import_prices([(filename, raw, symbol or None)], label, source, download_date, benchmark, adjusted)

    @service.post("/api/data/french", status_code=201)
    def import_french(
        industries: Annotated[UploadFile, File()], factors: Annotated[UploadFile, File()],
        label: Annotated[str, Form()] = "Kenneth French daily industry portfolios",
        download_date: Annotated[str, Form()] = "",
    ):
        return store.import_french(uploaded(industries), uploaded(factors), label, download_date)

    @service.post("/api/data/yahoo", status_code=201)
    def download_yahoo(body: YahooRequest):
        return store.download_yahoo(settings, body.symbols, body.start, body.end, body.benchmark, body.label)

    @service.post("/api/data/fixture", status_code=201)
    def synthetic_fixture():
        return store.fixture()

    def prepare(body):
        market = store.market(body)
        forecast_note = None
        try:
            plan = choose_plan(market.index, body.split)
        except WorkbenchError as exc:
            if body.split:
                raise
            plan = None
            forecast_note = str(exc)
        default_day = None
        if plan:
            last = market.index.searchsorted(pd.Timestamp(plan.split.test_end), side="right") - 1
            default_day = market.index[max(0, last - LABEL_LAG)]
        day = market.through(body.as_of or default_day)
        if plan and pd.Timestamp(plan.split.test_start) <= day <= pd.Timestamp(plan.split.test_end):
            artifact = forecaster.train(market, plan, body.forecast_model, body.seed)
            forecast = forecaster.predict(market, plan, artifact, day)
        else:
            forecast = None
            forecast_note = forecast_note or f"Out-of-sample forecasts are available from {plan.split.test_start} through {plan.split.test_end}."
        return market, day, plan, forecast, forecast_note

    @service.post("/api/snapshot")
    def snapshot(body: Snapshot):
        market, day, plan, forecast, forecast_note = prepare(body)
        evidence = historical_evidence(market, day, body.costs.risk_free_bps)
        return {
            "dataset": market.manifest, "as_of": datestr(day), "benchmark": market.benchmark,
            "common_coverage": {"start": datestr(market.index[0]), "end": datestr(market.index[-1])},
            "execution": EXECUTION[market.manifest["execution"]], "split": plan.describe() if plan else None,
            "history": market.history(day, body.chart_start, body.focus), "forecast": forecast, "forecast_note": forecast_note,
            "positions": evidence.positions, "beta": evidence.beta, "current_ratio": body.current_ratio,
            "historical_metrics": evidence.metrics, "asset_correlation": evidence.portfolio_stats["asset_correlation"],
            "candidates": candidates_for(evidence, forecast, body, body.current_ratio),
            "action_space": action_grid(body.grid_step, body.costs),
        }

    @service.post("/api/review")
    def review(body: Review):
        market, day, _, forecast, forecast_note = prepare(body)
        evidence = historical_evidence(market, day, body.costs.risk_free_bps)
        session = ModelSession(settings, body.backend, body.seed, body.cache_only, model_transport)
        strategy = "forecast_rules" if body.backend == "rules" else "forecast_agent" if forecast else "llm_only"
        result, calls = review_decision(evidence, forecast, body, session, role=body.agent, strategy=strategy,
                                        current=body.current_ratio, question=body.question, mask=body.mask)
        audit.write("review", {"scope_key": _scope_key(market, body, day), "review": result, "tool_calls": calls,
                               "dataset_id": body.dataset, "question": body.question}, event_id=result["id"])
        return {"review": result, "tool_calls": calls, "forecast_note": forecast_note}

    @service.post("/api/portfolio/apply")
    def apply(body: Apply):
        market, day, _, _, _ = prepare(body)
        grid = action_grid(body.grid_step, body.costs)
        if body.proposal:
            row = audit.get(body.proposal)
            if not row or row["event"] != "review" or row["scope_key"] != _scope_key(market, body, day):
                raise WorkbenchError("Generate a new proposal for the current portfolio, date, and costs.")
            ratio = validate_ratio(row["review"]["decision"]["proposed_hedge_ratio"], grid)
        else:
            ratio = validate_ratio(body.ratio, grid)
        position = int(market.index.get_loc(day))
        series, period = {}, None
        if position + LABEL_LAG < len(market.index):
            for ident, value in [("none", 0.0), ("applied", ratio)]:
                rows = mark_block(market, position, Account.endowed(market.weights), value, body.costs)
                enrich_curve(rows)
                series[ident] = rows
            period = {"execution_date": datestr(market.index[position + ENTRY_LAG]),
                      "label_end": datestr(market.index[position + LABEL_LAG])}
        record = audit.write("manual_hedge", {"dataset_id": body.dataset, "as_of": datestr(day), "ratio": ratio,
                                             "proposal": body.proposal, "period": period})
        return {"id": record["id"], "ratio": ratio, "period": period, "realized": series}

    @service.post("/api/experiments", status_code=202)
    def start_experiment(body: Experiment):
        store.get(body.dataset)
        return {"id": jobs.start(body)}

    @service.get("/api/experiments/{ident}")
    def experiment_status(ident: RunId):
        return jobs.get(ident)

    @service.get("/api/experiments/{ident}/report")
    def experiment_report(ident: RunId):
        return report_overview(load_report(results, ident))

    @service.get("/api/experiments/{ident}/export/{kind}")
    def download_report(ident: RunId, kind: str):
        if kind not in {"json", "csv"}:
            raise HTTPException(404, "Select JSON or CSV.")
        if not (results / ident / "report.json").is_file():
            raise FileNotFoundError("Experiment export is not available.")
        fname = "report.json" if kind == "json" else "csv.zip"
        content = "application/json" if kind == "json" else "application/zip"
        return FileResponse(results / ident / fname, filename=f"experiment-{ident[:12]}-{fname}", media_type=content)

    @lru_cache(maxsize=2)
    def replay_market(ident):
        return store.market(Experiment.model_validate(load_report(results, ident)["configuration"]))

    @service.get("/api/experiments/{ident}/replay")
    def replay(ident: RunId, strategy: str, as_of: date | None = None):
        report = load_report(results, ident)
        if strategy not in report["daily"]:
            raise WorkbenchError("Select a strategy from this experiment.")
        market = replay_market(ident)
        period = report["actual_period"]
        index = market.index[(market.index >= pd.Timestamp(period["first_decision"])) &
                             (market.index <= pd.Timestamp(period["last_mark"]))]
        day = market.through(as_of or index[0])
        if day < index[0] or day > index[-1]:
            raise WorkbenchError("Select a date within the replay timeline.")
        current = datestr(day)
        entries = [row for row in report["decisions"] if row["strategy"] == strategy and row["as_of"] <= current]
        latest = entries[-1] if entries else None
        return {
            "dataset_label": report["dataset"]["kind_label"], "strategy": strategy,
            "as_of": current, "timeline": [datestr(d) for d in index],
            "history": market.history(day, index[0]), "rows": [row for row in report["daily"][strategy] if row["date"] <= current],
            "hedges": [{"date": row["execution_date"], "ratio": row["decision"]["proposed_hedge_ratio"]}
                       for row in entries if row["execution_date"] <= current],
            "decisions": entries[-20:], "tool_calls": [
                row for row in report["tool_calls"] if latest and row["decision_id"] == latest["id"]
            ],
        }

    return service


app = create_app()
