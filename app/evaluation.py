"""Shared research pipeline, paired metrics and auditable local exports."""

import csv
import io
import re
from functools import lru_cache
from statistics import mean
from uuid import uuid4
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pandas as pd

from .audit import atomic_bytes, read_json, timestamp, write_json
from .backtesting import decision_schedule, simulate
from .data import EXECUTION, DataStore, datestr
from .forecasting import Forecaster, actual_target, choose_plan
from .ollama import ModelSession
from .portfolio import ENTRY_LAG, LABEL_LAG
from .risk_metrics import calculate_metrics
from .settings import HOLD_SESSIONS, SESSIONS_PER_YEAR, WorkbenchError, canonical_json, software_manifest

CONDITIONS = ("COVID-19 market crisis", "2022 market downturn", "Other high volatility", "Other market conditions")


def _progress(_stage, _done, _total):
    pass


def _metrics(rows, control, risk_free):
    result = calculate_metrics([row["return"] for row in rows], risk_free, [row["return"] for row in control])
    sum_fields = ("turnover", "hedge_turnover", "long_turnover", "transaction_cost", "borrow_cost",
                  "financing_cost", "dividend_cost")
    result.update({field: sum(row[field] for row in rows) for field in sum_fields})
    result["total_cost"] = sum(result[field] for field in sum_fields[-4:])
    return result


def _conditions(market):
    volatility = market.observed[market.benchmark].rolling(20).std() * np.sqrt(SESSIONS_PER_YEAR)
    if market.manifest["kind"] == "synthetic":
        names = ("Synthetic high volatility", "Synthetic other sessions")
        return {datestr(day): names[0] if value >= 0.25 else names[1] for day, value in volatility.items()}, names
    labels = {}
    for day, value in volatility.items():
        key = datestr(day)
        if "2020-02-19" <= key <= "2020-05-29":
            labels[key] = CONDITIONS[0]
        elif "2022-01-01" <= key <= "2022-12-31":
            labels[key] = CONDITIONS[1]
        else:
            labels[key] = CONDITIONS[2] if value >= 0.25 else CONDITIONS[3]
    return labels, CONDITIONS


def _forecast_metrics(rows):
    output = {}
    for name in ("return", "volatility"):
        actual = np.array([row[f"actual_{name}"] for row in rows])
        predicted = np.array([row[f"predicted_{name}"] for row in rows])
        error = predicted - actual
        output[f"{name}_mae"] = float(np.abs(error).mean())
        output[f"{name}_rmse"] = float(np.sqrt((error ** 2).mean()))
        output[f"{name}_directional_accuracy"] = float(np.mean(np.sign(predicted) == np.sign(actual))) if name == "return" else None
        output[f"{name}_interval_coverage"] = sum(
            row[f"{name}_lower"] <= row[f"actual_{name}"] <= row[f"{name}_upper"] for row in rows
        ) / len(rows)
    return {"count": len(rows), **output}


def _agent_metrics(rows):
    responses = [row["evidence_consistent"] for row in rows if row["evidence_consistent"] is not None]
    live = [row["inference_ms"] for row in rows if row["inference_ms"] is not None]
    original = [row["original_inference_ms"] for row in rows if row["original_inference_ms"] is not None]
    return {
        "count": len(rows), "valid_decision_rate": sum(row["decision_valid"] for row in rows) / len(rows),
        "evidence_consistency": mean(responses) if responses else None, "evidence_checks": len(responses),
        "fallback_frequency": sum(row["fallback"] is not None for row in rows) / len(rows),
        "mean_inference_ms": mean(live) if live else None, "live_calls": len(live),
        "mean_original_inference_ms": mean(original) if original else None,
        "cache_hits": sum(row["cached"] for row in rows),
    }


def run_experiment(settings, config, *, run_id=None, progress=_progress, transport=None):
    market = DataStore(settings.home).market(config)
    plan = choose_plan(market.index, config.split)
    positions = decision_schedule(market.index, plan, config.start, config.end)
    forecaster = Forecaster(settings.home)
    models, predictions = {}, {}
    for index, model in enumerate(config.forecast_models, 1):
        progress(f"Preparing {model}", index - 1, len(config.forecast_models))
        artifact = forecaster.train(market, plan, model, config.seed)
        models[model] = artifact["metadata"]
        predictions[model] = {
            market.index[position]: forecaster.predict(market, plan, artifact, market.index[position])
            for position in positions
        }
    session = ModelSession(settings, config.backend, config.seed, config.cache_only, transport)
    curves, control, decisions, calls = simulate(market, positions, predictions, config, session, progress)
    labels, ordered_conditions = _conditions(market)
    forecast_rows, scores = [], []
    # Test outcomes are joined after inference and simulation. No policy sees these values.
    for model, series in predictions.items():
        rows = []
        for position in positions:
            day = market.index[position]
            end = datestr(market.index[position + LABEL_LAG])
            observed_return, observed_volatility = actual_target(market, position)
            prediction = series[day]
            rows.append({
                "model": model, "model_id": prediction["model_id"], "as_of": datestr(day),
                "execution_date": datestr(market.index[position + ENTRY_LAG]), "label_end": end,
                "condition": labels[end], "actual_return": observed_return,
                "predicted_return": prediction["return"], "actual_volatility": observed_volatility,
                "predicted_volatility": prediction["volatility"],
                "return_lower": prediction["return_interval"][0], "return_upper": prediction["return_interval"][1],
                "volatility_lower": prediction["volatility_interval"][0], "volatility_upper": prediction["volatility_interval"][1],
            })
        forecast_rows.extend(rows)
        scores.append({"model": model, **_forecast_metrics(rows)})
    performance, conditions, agents = [], [], []
    for strategy, rows in curves.items():
        for row in rows:
            row["condition"] = labels[row["date"]]
        performance.append({"strategy": strategy, **_metrics(rows, control, config.costs.risk_free_bps)})
        for condition in ordered_conditions:
            indexes = [i for i, row in enumerate(rows) if row["condition"] == condition]
            conditions.append({
                "strategy": strategy, "condition": condition,
                **_metrics([rows[i] for i in indexes], [control[i] for i in indexes], config.costs.risk_free_bps),
            })
        agents.append({"strategy": strategy, **_agent_metrics([row for row in decisions if row["strategy"] == strategy])})
    return {
        "id": run_id or uuid4().hex, "completed_at": timestamp(), "configuration": config.model_dump(mode="json"),
        "dataset": market.manifest, "portfolio": {"symbols": list(market.symbols), "benchmark": market.benchmark,
                                                  "weights": list(map(float, market.weights))},
        "actual_period": {"first_decision": datestr(market.index[positions[0]]),
                          "first_execution": datestr(market.index[positions[0] + ENTRY_LAG]),
                          "last_mark": datestr(market.index[positions[-1] + LABEL_LAG]),
                          "holding_periods": len(positions), "holding_sessions": HOLD_SESSIONS},
        "execution": EXECUTION[market.manifest["execution"]], "split": plan.describe(), "software": software_manifest(),
        "model_settings": models, "llm_settings": session.metadata(), "metrics": performance,
        "market_conditions": conditions, "forecast_metrics": scores, "agent_metrics": agents, "forecasts": forecast_rows,
        "daily": curves, "decisions": decisions, "tool_calls": calls,
    }


def _csv(rows, fields=None):
    names = fields or list(dict.fromkeys(key for row in rows for key in row))
    if not names:
        return b""
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=names, lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({key: canonical_json(value) if isinstance(value, (list, dict)) else value for key, value in row.items()})
    return stream.getvalue().encode("utf-8")


def export_tables(report):
    decisions = []
    for row in report["decisions"]:
        record = {key: value for key, value in row.items() if key != "decision"}
        decisions.append({**record, **row["decision"]})
    daily = [{"strategy": strategy, **row} for strategy, rows in report["daily"].items() for row in rows]
    config = [
        {"section": section, "parameter": key, "value": value}
        for section in ("configuration", "split", "portfolio", "actual_period", "software", "model_settings", "llm_settings")
        for key, value in report[section].items()
    ]
    return {
        "configuration.csv": _csv(config),
        "data_provenance.csv": _csv([report["dataset"]]),
        "performance.csv": _csv(report["metrics"]),
        "market_conditions.csv": _csv(report["market_conditions"]),
        "forecast_metrics.csv": _csv(report["forecast_metrics"]),
        "agent_metrics.csv": _csv(report["agent_metrics"]),
        "forecasts.csv": _csv(report["forecasts"]),
        "daily.csv": _csv(daily),
        "decisions.csv": _csv(decisions),
        "tool_calls.csv": _csv(report["tool_calls"]),
    }


def save_report(root, report):
    directory = root / report["id"]
    tables = export_tables(report)
    archive = io.BytesIO()
    with ZipFile(archive, "w", ZIP_DEFLATED) as bundle:
        for name, raw in tables.items():
            bundle.writestr(name, raw)
            atomic_bytes(directory / name, raw)
    atomic_bytes(directory / "csv.zip", archive.getvalue())
    write_json(directory / "report.json", report)
    return directory


@lru_cache(maxsize=2)
def load_report(root, ident):
    if not re.fullmatch(r"[a-f0-9]{32}", ident):
        raise WorkbenchError("Invalid experiment identifier.")
    source = root / ident / "report.json"
    if not source.exists():
        raise FileNotFoundError("Experiment report is not available.")
    return read_json(source)


def report_overview(report):
    result = {key: value for key, value in report.items() if key not in {"daily", "decisions", "tool_calls"}}
    result["daily"] = {
        strategy: [{key: row[key] for key in ("date", "cumulative_return", "drawdown", "rolling_volatility", "nav")}
                   for row in rows] for strategy, rows in report["daily"].items()
    }
    result["hedges"] = {
        strategy: [{"date": row["execution_date"], "ratio": row["decision"]["proposed_hedge_ratio"]}
                   for row in report["decisions"] if row["strategy"] == strategy]
        for strategy in report["daily"]
    }
    return result
