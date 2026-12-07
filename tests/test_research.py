from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from app.agent_defs import historical_evidence
from app.backtesting import decision_schedule
from app.evaluation import run_experiment
from app.features import market_features
from app.forecasting import Forecaster, actual_target, choose_plan
from app.portfolio import LABEL_LAG
from app.schemas import Experiment, Scope, Split
from app.settings import WorkbenchError


def test_purges_train_validation_and_calibration_targets(study):
    settings, store, manifest = study
    market = store.market(Scope(dataset=manifest["id"]))
    plan = choose_plan(market.index)
    assert plan.mode == "calendar defaults"
    trained = Forecaster(settings.home).train(market, plan, "random_forest", 42)
    split = plan.describe()
    dates = trained["metadata"]["partitions"]
    assert dates["train"]["last_label"] < split["validation_start"]
    assert dates["validation_selection"]["last_label"] < dates["validation_calibration"]["first_decision"]
    assert dates["validation_calibration"]["last_label"] < split["test_start"]
    assert len(trained["metadata"]["validation_scores"]) == 2
    assert trained["metadata"]["calibration_radius"]["volatility"] >= 0


def test_automatic_split_and_bad_custom_split(study):
    _, store, manifest = study
    series = store.market(Scope(dataset=manifest["id"])).index[-260:]
    plan = choose_plan(series)
    assert plan.mode.startswith("chronological")
    assert plan.split.train_end < plan.split.validation_start < plan.split.test_start
    with pytest.raises(WorkbenchError, match="too few"):
        choose_plan(series, Split())
    with pytest.raises(ValidationError, match="disjoint"):
        Split(train_end="2016-01-01")


@pytest.mark.parametrize("model", ["mean", "ewma", "random_forest", "xgboost"])
def test_future_prices_cannot_change_test_forecast_or_evidence(study, tmp_path, model):
    _, store, manifest = study
    market = store.market(Scope(dataset=manifest["id"]))
    day = market.through("2020-03-10")
    plan = choose_plan(market.index)
    altered = replace(market, observed=market.observed.copy(), execution=market.execution.copy())
    altered.observed.loc[altered.index > day] *= -.5
    altered.execution.loc[altered.index > day] += .20
    pd.testing.assert_frame_equal(market_features(market, day), market_features(altered, day))
    engine, isolated = Forecaster(tmp_path / "original"), Forecaster(tmp_path / "later-revision")
    original = engine.train(market, plan, model, 42)
    changed = isolated.train(altered, plan, model, 42)
    pred = engine.predict(market, plan, original, day)
    assert pred == isolated.predict(altered, plan, changed, day)
    assert pred == engine.predict(market, plan, original, day)
    assert engine.predict(market, plan, original, market.through("2018-11-30")) is None
    before = historical_evidence(market, day, 0)
    after = historical_evidence(altered, day, 0)
    assert before.window["through"] == after.window["through"] == "2020-03-10"
    assert before.window["observations"] == after.window["observations"]
    assert before.beta == pytest.approx(after.beta, abs=1e-14)
    for original_row, altered_row in zip(before.window["recent_sessions"], after.window["recent_sessions"]):
        assert original_row["date"] == altered_row["date"]
        assert original_row["market_return"] == altered_row["market_return"]
        assert original_row["portfolio_return"] == pytest.approx(altered_row["portfolio_return"], abs=1e-14)
    assert actual_target(market, market.index.get_loc(day)) != actual_target(altered, altered.index.get_loc(day))


def test_offline_paired_experiment_and_horizon_alignment(study):
    settings, store, manifest = study
    config = Experiment(dataset=manifest["id"], start="2020-02-19", end="2020-04-06",
                        forecast_models=["mean", "ewma"], policy_model="ewma")
    report = run_experiment(settings, config)
    market = store.market(config)
    index = market.index
    plan = choose_plan(index)
    positions = decision_schedule(index, plan, config.start, config.end)
    assert (np.diff(positions) == 5).all()
    assert len(report["daily"]) == 6
    expected_dates = [row["date"] for row in report["daily"]["none"]]
    assert len(expected_dates) == len(positions) * 5
    for rows in report["daily"].values():
        assert [row["date"] for row in rows] == expected_dates
        assert rows[0]["entry_mark"] == report["actual_period"]["first_execution"]
    assert all(row["condition"].startswith("Synthetic") for row in report["market_conditions"])
    assert len(report["forecasts"]) == len(positions) * 2
    selected = next(row for row in report["forecasts"] if row["model"] == "ewma")
    assert pd.Timestamp(selected["label_end"]) == index[positions[0] + LABEL_LAG]
    assert selected["actual_return"] == pytest.approx(actual_target(market, positions[0])[0])
    forecasts = {row["forecast_model_id"] for row in report["decisions"] if row["strategy"] in {"forecast_rules", "forecast_agent"}}
    assert forecasts == {selected["model_id"]}
    assert all(row["forecast_model_id"] is None for row in report["decisions"] if row["strategy"] == "llm_only")
    assert all(row["fallback"] for row in report["decisions"] if row["llm_required"])
    assert all(row["as_of"] <= row["execution_date"] < row["label_end"] for row in report["decisions"])
