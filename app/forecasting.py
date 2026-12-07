"""Purged chronological model selection, held-out calibration and test forecasts."""

import pickle
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .audit import FILE_LOCK, atomic_bytes, read_json, write_json
from .data import datestr
from .features import FEATURE_WARMUP, market_features
from .portfolio import ENTRY_LAG, LABEL_LAG
from .risk_metrics import compound
from .schemas import Split
from .settings import HOLD_SESSIONS, WorkbenchError, fingerprint, software_manifest

MIN_TRAIN = 60
MIN_SELECTION = 10
MIN_CALIBRATION = 8
OUTPUTS = ("return", "volatility")


@dataclass(frozen=True)
class Plan:
    split: Split
    mode: str
    selection_end: pd.Timestamp
    calibration_start: pd.Timestamp

    def describe(self):
        return {
            "mode": self.mode, **self.split.model_dump(mode="json"),
            "selection_end": datestr(self.selection_end), "calibration_start": datestr(self.calibration_start),
        }


def eligible_positions(index, start, end):
    first = max(FEATURE_WARMUP, int(index.searchsorted(pd.Timestamp(start))))
    last_label = int(index.searchsorted(pd.Timestamp(end), side="right") - 1)
    return np.arange(first, max(first, last_label - LABEL_LAG + 1), dtype=int)


def _candidate_plan(index, split, mode):
    train = eligible_positions(index, split.train_start, split.train_end)
    validation = eligible_positions(index, split.validation_start, split.validation_end)
    testing = eligible_positions(index, split.test_start, split.test_end)
    if len(train) < MIN_TRAIN or len(validation) < MIN_SELECTION + MIN_CALIBRATION + LABEL_LAG or len(testing) < 1:
        return None
    boundary = validation[int(0.60 * len(validation))]
    selection = validation[validation + LABEL_LAG < boundary]
    calibration = validation[validation >= boundary]
    if len(selection) < MIN_SELECTION or len(calibration) < MIN_CALIBRATION:
        return None
    return Plan(split, mode, index[boundary - 1], index[boundary])


def choose_plan(index, explicit=None):
    chosen = _candidate_plan(index, explicit or Split(), "explicit" if explicit else "calendar defaults")
    if chosen:
        return chosen
    if explicit is not None:
        raise WorkbenchError("The requested split has too few complete training, validation or test observations.")
    if len(index) < 240:
        raise WorkbenchError("Forecasting needs at least 240 common sessions for the automatic chronological split.")
    train_end = int(len(index) * 0.6)
    validation_end = int(len(index) * 0.8)
    split = Split(
        train_start=index[0].date(), train_end=index[train_end - 1].date(),
        validation_start=index[train_end].date(), validation_end=index[validation_end - 1].date(),
        test_start=index[validation_end].date(), test_end=index[-1].date(),
    )
    plan = _candidate_plan(index, split, "chronological 60/20/20 by coverage")
    if plan is None:
        raise WorkbenchError("The data do not support an eligible split with purged targets.")
    return plan


def _targets(execution):
    increments = pd.concat([execution.shift(-i) for i in range(ENTRY_LAG + 1, LABEL_LAG + 1)], axis=1)
    return pd.DataFrame({
        "return": (1 + increments).prod(axis=1, skipna=False) - 1,
        "volatility": np.sqrt(increments.pow(2).sum(axis=1, skipna=False)),
        "label_end": pd.Series(execution.index, index=execution.index).shift(-LABEL_LAG),
    })


def actual_target(market, position):
    returns = market.execution[market.benchmark].iloc[position + ENTRY_LAG + 1:position + LABEL_LAG + 1].to_numpy()
    if len(returns) != HOLD_SESSIONS:
        raise WorkbenchError("A realised target needs five completed holding intervals.")
    return compound(returns), float(np.sqrt(np.square(returns).sum()))


def _ewma(execution):
    decay = 1 - 2 / 21  # span 20, truncated at 60 known execution intervals
    weights = decay ** np.arange(59, -1, -1, dtype=float)
    weights /= weights.sum()
    mean = execution.rolling(60).apply(lambda values: float(values @ weights), raw=True)
    mean_square = execution.pow(2).rolling(60).apply(lambda values: float(values @ weights), raw=True)
    return pd.DataFrame({"return": (1 + mean) ** HOLD_SESSIONS - 1,
                         "volatility": np.sqrt(HOLD_SESSIONS * mean_square)})


def _fit_tree_models(model, seed, fit_x, fit_y, val_x, val_y):
    if model == "random_forest":
        from sklearn.ensemble import RandomForestRegressor

        estimator = RandomForestRegressor
        shared = {"n_jobs": 1, "random_state": seed}
        candidates = [
            {"n_estimators": 64, "max_depth": 4, "min_samples_leaf": 8},
            {"n_estimators": 96, "max_depth": 8, "min_samples_leaf": 8},
        ]
    else:
        from xgboost import XGBRegressor

        estimator = XGBRegressor
        shared = {"n_jobs": 1, "random_state": seed, "tree_method": "hist", "objective": "reg:squarederror"}
        candidates = [
            {"n_estimators": 80, "max_depth": 2, "learning_rate": 0.05},
            {"n_estimators": 120, "max_depth": 3, "learning_rate": 0.04},
        ]
    scale = np.maximum(fit_y.std(axis=0), 1e-6)
    best = None
    scores = []
    for params in candidates:
        pair = tuple(estimator(**shared, **params).fit(fit_x, fit_y[:, i]) for i in range(len(OUTPUTS)))
        predicted = np.column_stack([member.predict(val_x) for member in pair])
        score = float(np.mean(np.abs(predicted - val_y) / scale))
        scores.append({"parameters": params, "scaled_mae": score})
        if best is None or score < best[0]:
            best = (score, pair, params)
    return best[1], {**shared, **best[2]}, scores


class Forecaster:
    def __init__(self, home):
        self.root = home / "models"

    def train(self, market, plan, model, seed):
        software = software_manifest()
        identity = {
            "dataset": market.manifest["id"], "benchmark": market.benchmark, "symbols": list(market.symbols),
            "plan": plan.describe(), "model": model, "seed": seed, "software": software,
        }
        model_id = f"{model}-{fingerprint(identity)[:24]}"
        path = self.root / f"{model_id}.pkl"
        with FILE_LOCK:
            if path.exists():
                with path.open("rb") as stream:
                    return pickle.load(stream)
        artifact = self._fit(market, plan, model, seed, model_id)
        with FILE_LOCK:
            atomic_bytes(path, pickle.dumps(artifact, protocol=5))
        return artifact

    @staticmethod
    def _fit(market, plan, model, seed, model_id):
        split = plan.split
        execution = market.execution[market.benchmark].loc[:pd.Timestamp(split.validation_end)]
        target = _targets(execution)
        features = market_features(market, execution.index[-1])
        samples = features.join(target).dropna()
        train = samples.loc[pd.Timestamp(split.train_start):pd.Timestamp(split.train_end)]
        train = train[train.label_end <= pd.Timestamp(split.train_end)]
        select = samples.loc[pd.Timestamp(split.validation_start):plan.selection_end]
        select = select[select.label_end <= plan.selection_end]
        calibrate = samples.loc[plan.calibration_start:pd.Timestamp(split.validation_end)]
        calibrate = calibrate[calibrate.label_end <= pd.Timestamp(split.validation_end)]
        if len(train) < MIN_TRAIN or len(select) < MIN_SELECTION or len(calibrate) < MIN_CALIBRATION:
            raise WorkbenchError("Too few finite features and complete label windows in a pre-test partition.")
        columns = list(features.columns)
        y_train = train[list(OUTPUTS)].to_numpy()
        y_cal = calibrate[list(OUTPUTS)].to_numpy()
        pair, average, scores = None, None, []
        if model == "mean":
            average = y_train.mean(axis=0)
            predicted = np.broadcast_to(average, y_cal.shape)
            params = {"historical_mean": "train labels only"}
        elif model == "ewma":
            predicted = _ewma(execution).loc[calibrate.index].to_numpy()
            params = {"span": 20, "lookback_sessions": 60}
        else:
            pair, params, scores = _fit_tree_models(
                model, seed, train[columns].to_numpy(), y_train,
                select[columns].to_numpy(), select[list(OUTPUTS)].to_numpy(),
            )
            predicted = np.column_stack([member.predict(calibrate[columns].to_numpy()) for member in pair])
        radii = np.quantile(np.abs(predicted - y_cal), 0.90, axis=0, method="higher")

        def bounds(rows):
            return {
                "decisions": int(len(rows)), "first_decision": datestr(rows.index[0]),
                "last_decision": datestr(rows.index[-1]), "last_label": datestr(rows.label_end.max()),
            }

        return {
            "id": model_id, "model": model, "pair": pair, "mean": average, "radii": radii,
            "metadata": {
                "model_id": model_id, "model": model, "parameters": params, "seed": seed,
                "partitions": {"train": bounds(train), "validation_selection": bounds(select),
                               "validation_calibration": bounds(calibrate)},
                "validation_scores": scores, "calibration_level": 0.90,
                "calibration_radius": dict(zip(OUTPUTS, map(float, radii))),
                "features": columns if pair else [],
            },
        }

    def predict(self, market, plan, artifact, as_of):
        as_of = pd.Timestamp(as_of)
        if not (pd.Timestamp(plan.split.test_start) <= as_of <= pd.Timestamp(plan.split.test_end)):
            return None
        if as_of not in market.index:
            raise WorkbenchError("Forecasts require an observed decision session.")
        model_id = artifact["id"]
        path = self.root / "predictions" / model_id / f"{datestr(as_of)}.json"
        if path.exists():
            return read_json(path)
        if artifact["model"] == "mean":
            point = artifact["mean"]
        elif artifact["model"] == "ewma":
            known = market.execution[market.benchmark].loc[:as_of].tail(60)
            point = _ewma(known).iloc[-1].to_numpy()
        else:
            row = market_features(market, as_of, tail=80).iloc[-1:].to_numpy()
            point = np.array([member.predict(row)[0] for member in artifact["pair"]])
        if not np.isfinite(point).all():
            raise WorkbenchError("Insufficient prior observations for this out-of-sample forecast.")
        estimate, volatility = float(point[0]), max(0.0, float(point[1]))
        return_radius, volatility_radius = map(float, artifact["radii"])
        prediction = {
            "model": artifact["model"], "model_id": model_id, "as_of": datestr(as_of),
            "horizon": HOLD_SESSIONS, "return": estimate, "volatility": volatility,
            "return_interval": [max(-1.0, estimate - return_radius), estimate + return_radius],
            "volatility_interval": [max(0.0, volatility - volatility_radius), volatility + volatility_radius],
            "interval_level": 0.90,
        }
        write_json(path, prediction)
        return prediction


def predict_returns(prediction):
    return None if prediction is None else {
        "point": prediction["return"], "interval": prediction["return_interval"], "horizon": prediction["horizon"],
    }


def predict_volatility(prediction):
    return None if prediction is None else {
        "point": prediction["volatility"], "interval": prediction["volatility_interval"], "horizon": prediction["horizon"],
    }
