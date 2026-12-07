"""Agent registry, deterministic financial tools and structured decisions."""

import json
from dataclasses import asdict, dataclass
from time import perf_counter
from typing import Annotated, Literal
from uuid import uuid4

import numpy as np
from pydantic import Field, StringConstraints, ValidationError

from .audit import timestamp
from .data import datestr
from .features import market_features
from .forecasting import predict_returns, predict_volatility
from .hedging import action_grid, calculate_beta, evaluate_candidates, propose_ratio, validate_ratio
from .ollama import ModelError
from .portfolio import calculate_returns, get_positions
from .risk_metrics import calculate_cvar, calculate_metrics, calculate_var, compound
from .schemas import Config
from .settings import BETA_SESSIONS, HOLD_SESSIONS, WorkbenchError, fingerprint


@dataclass(frozen=True)
class Agent:
    id: str
    name: str
    description: str
    focus: str


AGENTS = {
    "forecasting": Agent("forecasting", "Financial Forecasting Agent", "Market trends, forecasts and uncertainty",
                         "Describe market momentum, both forecasts, and uncertainty in the historical evidence."),
    "portfolio": Agent("portfolio", "Portfolio Management Agent", "Allocation, correlation and market exposure",
                       "Describe portfolio weights, asset correlations, recent performance, and exposure."),
    "hedging": Agent("hedging", "Risk and Hedging Agent", "Downside risk and candidate hedges",
                     "Describe how the selected hedge changes expected return, downside risk and costs."),
}

Line = Annotated[str, StringConstraints(strip_whitespace=True, min_length=12, max_length=450)]


class Decision(Config):
    proposed_hedge_ratio: float = Field(strict=True, ge=0, le=1)
    predicted_market_condition: Literal["up", "down", "sideways", "uncertain"]
    risk_level: Literal["low", "moderate", "high", "unknown"]
    decision_rationale: Annotated[str, StringConstraints(strip_whitespace=True, min_length=20, max_length=1200)]
    evidence_ids: list[str] = Field(min_length=1, max_length=12)
    expected_limitations: list[Line] = Field(min_length=1, max_length=5)


class Trace:
    def __init__(self, as_of, prediction, decision_id):
        self.as_of = as_of
        self.model_id = prediction["model_id"] if prediction else None
        self.decision_id = decision_id
        self.calls = []

    def add(self, tool, inputs, output):
        alias = f"E{len(self.calls) + 1:02d}"
        self.calls.append({
            "decision_id": self.decision_id, "tool": tool, "as_of": self.as_of,
            "decision_timing": "after_close", "recorded_at": timestamp(), "alias": alias,
            "evidence_id": f"{self.decision_id}:{alias}", "model_id": self.model_id,
            "inputs": inputs, "output": output,
        })
        return alias


@dataclass
class Evidence:
    as_of: str
    benchmark: str
    kind: str
    window: dict
    features: dict
    positions: list
    portfolio_stats: dict
    metrics: dict
    beta: float | None
    portfolio_history: np.ndarray
    market_history: np.ndarray
    past_long_turnover: float


def get_window(observed, portfolio, benchmark, as_of):
    paired = observed.assign(portfolio=portfolio).dropna()
    recent = [
        {"date": datestr(day), "market_return": float(row[benchmark]), "portfolio_return": float(row["portfolio"])}
        for day, row in paired.tail(5).iterrows()
    ]
    return {"through": datestr(as_of), "observations": len(paired), "recent_sessions": recent}


def historical_evidence(market, through, risk_free_bps):
    observed = market.observed.loc[:through].tail(BETA_SESSIONS + 1)
    executed = market.execution.loc[:through].tail(BETA_SESSIONS).dropna()
    assets = observed.loc[:, list(market.symbols)]
    portfolio = calculate_returns(assets, market.weights)
    port_exec = calculate_returns(executed.iloc[:, :-1], market.weights)
    market_exec = executed[market.benchmark]
    drifted = (1 + executed.iloc[:, :-1].to_numpy()) * market.weights
    dispersion = np.abs(drifted / drifted.sum(axis=1)[:, None] - market.weights).sum(axis=1)
    turnover = float(np.mean(dispersion)) if len(dispersion) else 0.0
    feature_values = market_features(market, through, tail=80).iloc[-1]
    features = {key: float(value) if np.isfinite(value) else None for key, value in feature_values.items()}
    correlation = assets.corr().to_numpy()
    pairwise = correlation[np.tril_indices_from(correlation, k=-1)]
    pairwise = pairwise[np.isfinite(pairwise)]
    portfolio_stats = {
        "cumulative_return": compound(portfolio.dropna()), "sessions": int(portfolio.count()),
        "asset_correlation": [[float(value) if np.isfinite(value) else None for value in row] for row in correlation],
        "pairwise_correlation": {
            "pairs": len(pairwise), "minimum": float(pairwise.min()) if len(pairwise) else None,
            "maximum": float(pairwise.max()) if len(pairwise) else None,
            "mean": float(pairwise.mean()) if len(pairwise) else None,
        },
    }
    return Evidence(
        datestr(through), market.benchmark, market.manifest["kind"], get_window(observed, portfolio, market.benchmark, through),
        features, get_positions(market.symbols, market.weights), portfolio_stats,
        calculate_metrics(portfolio.dropna(), risk_free_bps),
        calculate_beta(port_exec, market_exec), port_exec.to_numpy(), market_exec.to_numpy(), turnover,
    )


def candidates_for(evidence, forecast, scope, current_ratio):
    return evaluate_candidates(
        evidence.portfolio_history, evidence.market_history, action_grid(scope.grid_step, scope.costs),
        current_ratio, scope.costs, forecast, evidence.past_long_turnover,
    )


def _round_evidence(value):
    if isinstance(value, float):
        return round(value, 6)
    if isinstance(value, list):
        return [_round_evidence(item) for item in value]
    if isinstance(value, dict):
        return {key: _round_evidence(item) for key, item in value.items()}
    return value


def _model_evidence(trace, evidence, mask, question, current, grid):
    tools = {}
    for call in trace.calls:
        tool, output = call["tool"], call["output"]
        if mask and tool == "market.get_window":
            output = {
                "observations": output["observations"],
                "recent_sessions": [{key: value for key, value in row.items() if key != "date"}
                                    for row in output["recent_sessions"]],
            }
        elif mask and tool == "portfolio.get_positions":
            output = [{"instrument": f"Asset {index + 1}", "weight": row["weight"]} for index, row in enumerate(output)]
        elif tool == "hedging.evaluate_candidates":
            fields = ("ratio", "estimated_return", "estimated_volatility", "cvar_95", "estimated_transaction_cost",
                      "estimated_carry", "score")
            output = [{name: row[name] for name in fields} for row in output]
        tools[call["alias"]] = {"tool": tool, "result": output}
    frame = {"tools": tools, "allowed_ratios": grid, "previous_target_ratio": current, "holding_sessions": HOLD_SESSIONS}
    if not mask:
        frame.update(decision_date=evidence.as_of, benchmark=evidence.benchmark, dataset_kind=evidence.kind)
        if question:
            frame["research_question"] = question
    return _round_evidence(frame)


def _citations_consistent(ids, known, required):
    return (isinstance(ids, list) and bool(ids) and all(isinstance(alias, str) for alias in ids)
            and len(ids) == len(set(ids)) and set(ids) <= known and set(required) <= set(ids))


def _raw_evidence_consistency(raw, known, required):
    try:
        value = json.loads(raw)
    except ValueError:
        return False
    return isinstance(value, dict) and _citations_consistent(value.get("evidence_ids"), known, required)


def validate_decision(raw, ratios, known, required):
    try:
        decision = Decision.model_validate_json(raw)
        ratio = validate_ratio(decision.proposed_hedge_ratio, ratios)
    except (ValidationError, WorkbenchError) as exc:
        raise ModelError("The response failed the structured decision or hedge-grid checks.") from exc
    if not _citations_consistent(decision.evidence_ids, known, required):
        raise ModelError("The response cited missing, repeated, or insufficient evidence IDs.")
    texts = [decision.decision_rationale, *decision.expected_limitations]
    placeholders = ("short string", "array of", "insert here", "decision rationale", "expected limitation", "lorem ipsum")
    if any(len(text.split()) < 4 or any(phrase in text.lower() for phrase in placeholders) for text in texts):
        raise ModelError("The response did not provide a substantive rationale and limitation.")
    return decision.model_copy(update={"proposed_hedge_ratio": ratio}).model_dump()


def _rules_decision(strategy, role, evidence, prediction, candidates, asset_alias, candidate_alias, forecast_ids,
                    beta_alias, grid, current, fixed, question):
    if strategy == "none":
        ratio, basis = 0.0, "The control holds the unhedged long portfolio."
    elif strategy == "fixed":
        ratio, basis = fixed, "The experiment uses the configured fixed short notional."
    elif strategy == "min_variance":
        ratio = min(grid, key=lambda value: (abs(value - (evidence.beta or 0)), value))
        basis = "The selected grid point is closest to the trailing 60-session portfolio beta."
    else:
        ratio = propose_ratio(candidates, current)
        basis = "The policy maximises mean net return less forecast or historical volatility and a tail-loss penalty."
        if not candidates:
            basis = "The 60-session risk window is incomplete. The policy retains zero short exposure."
    prospect = next((row for row in candidates if abs(row["ratio"] - ratio) < 1e-9), None)
    zero = next(iter(candidates), None)
    limits = ["Trailing exposures may change during the holding period."]
    market_move = prediction["return"] if prediction else evidence.features["market_momentum_20"]
    market_risk = prediction["volatility"] if prediction else evidence.features["market_vol_20"]
    if prediction:
        lo, hi = prediction["return_interval"]
        limits.append("The empirical validation interval is sensitive to shifts in market conditions.")
    else:
        limits.append("This decision uses historical scenarios. Forecast evidence is unavailable or disabled.")
    condition = "uncertain" if market_move is None else "up" if market_move > 0.005 else "down" if market_move < -0.005 else "sideways"
    scale = market_risk if prediction or market_risk is None else market_risk * np.sqrt(HOLD_SESSIONS / 252)
    risk = "unknown" if scale is None else "high" if scale >= 0.04 else "moderate" if scale >= 0.02 else "low"
    detail = ""
    if prediction and (role == "forecasting" or any(term in question.lower() for term in ("forecast", "uncertain", "predict", "interval"))):
        detail = (f"The benchmark forecast is {prediction['return']:.2%} with {prediction['volatility']:.2%} five-session volatility. "
                  f"The empirical {prediction['interval_level']:.0%} return interval is {lo:.2%} to {hi:.2%}.")
    elif role == "portfolio" or any(term in question.lower() for term in ("corr", "allocation", "position", "weight")):
        assets = evidence.positions
        correlations = evidence.portfolio_stats["pairwise_correlation"]
        detail = f"The long sleeve has {len(assets)} equal positions of {assets[0]['weight']:.1%}."
        if evidence.beta is not None:
            detail += f" The trailing benchmark beta is {evidence.beta:.2f}."
        if correlations["pairs"]:
            detail += f" Pairwise daily correlations range from {correlations['minimum']:.2f} to {correlations['maximum']:.2f}."
    elif prospect and zero:
        detail = (f"Estimated five-session volatility moves from {zero['estimated_volatility']:.2%} "
                  f"to {prospect['estimated_volatility']:.2%}. "
                  f"Estimated transaction cost is {prospect['estimated_transaction_cost']:.3%} of starting NAV.")
    return Decision(
        proposed_hedge_ratio=ratio, predicted_market_condition=condition, risk_level=risk,
        decision_rationale=" ".join(filter(None, (basis, detail))),
        evidence_ids=[asset_alias, beta_alias, *forecast_ids, candidate_alias], expected_limitations=limits,
    ).model_dump()


def review_decision(evidence, prediction, scope, session, *, role, strategy, current, question="",
                    mask=False, fixed=0.5):
    start = perf_counter()
    ident = uuid4().hex
    trace = Trace(evidence.as_of, prediction, ident)
    grid = action_grid(scope.grid_step, scope.costs)
    trace.add("market.get_window", {"benchmark": evidence.benchmark, "recent_sessions": 5}, evidence.window)
    trace.add("market.compute_features", {"end": evidence.as_of, "maximum_window": BETA_SESSIONS}, evidence.features)
    asset_alias = trace.add("portfolio.get_positions", {"scheme": "equal weight"}, evidence.positions)
    portfolio_stats = {key: value for key, value in evidence.portfolio_stats.items() if key != "asset_correlation"}
    trace.add("portfolio.calculate_returns", {"weight_evidence": asset_alias, "window": BETA_SESSIONS}, portfolio_stats)
    trace.add("risk.calculate_metrics", {"window": BETA_SESSIONS, "risk_free_bps": scope.costs.risk_free_bps}, evidence.metrics)
    trace.add("risk.calculate_var", {"window": BETA_SESSIONS, "confidence": 0.95}, calculate_var(evidence.portfolio_history))
    trace.add("risk.calculate_cvar", {"window": BETA_SESSIONS, "confidence": 0.95}, calculate_cvar(evidence.portfolio_history))
    beta_alias = trace.add("hedging.calculate_beta", {"window": BETA_SESSIONS}, evidence.beta)
    forecast_ids = []
    if prediction is not None:
        forecast_ids.append(trace.add("forecast.predict_returns", {"horizon": HOLD_SESSIONS}, predict_returns(prediction)))
        forecast_ids.append(trace.add("forecast.predict_volatility", {"horizon": HOLD_SESSIONS}, predict_volatility(prediction)))
    candidates = candidates_for(evidence, prediction, scope, current)
    candidate_alias = trace.add("hedging.evaluate_candidates", {
        "action_space": grid, "current_ratio": current, "forecast_evidence": forecast_ids,
        "costs": scope.costs.model_dump(mode="json"), "scenario_source": "forecast-conditioned" if prediction else "historical",
    }, candidates)
    decision = _rules_decision(strategy, role, evidence, prediction, candidates, asset_alias, candidate_alias,
                               forecast_ids, beta_alias, grid, current, fixed, question)
    llm_required = strategy in {"llm_only", "forecast_agent"}
    fallback, result, used, input_hash, consistent = None, None, "rules", None, None
    if llm_required:
        eligible = grid if candidates else [0.0]
        required = [candidate_alias, *forecast_ids]
        description = (
            f"Act as a historical financial research agent. {AGENTS[role].focus} "
            "Choose an allowed hedge ratio for the next five intervals. Use the precomputed estimates "
            "and cite the required evidence IDs. The tools use decimal returns or fractions unless labelled otherwise. "
            "Explain the chosen ratio by linking it to an observed risk, return, or cost in the supplied tools. "
            "Describe one concrete source of forecast or historical scenario uncertainty. "
            "Return one JSON object. Use the fields proposed_hedge_ratio, predicted_market_condition, risk_level, "
            "decision_rationale, evidence_ids, and expected_limitations. Market conditions are up, down, sideways, "
            "or uncertain. Risk levels are low, moderate, high, or unknown. Copy the required IDs exactly. "
            "Base the review on the supplied evidence and question."
        )
        frame = _model_evidence(trace, evidence, mask, question, current, eligible)
        frame["required_evidence_ids"] = required
        known = set(frame["tools"])
        schema = Decision.model_json_schema()
        schema["properties"]["proposed_hedge_ratio"]["enum"] = eligible
        schema["properties"]["evidence_ids"] = {"const": required}
        input_hash = fingerprint({"instructions": description, "evidence": frame, "schema": schema})
        try:
            result = session.complete(description, frame, schema)
            consistent = _raw_evidence_consistency(result["content"], known, required)
            decision = validate_decision(result["content"], eligible, known, required)
            used = session.backend
        except ModelError as exc:
            fallback = str(exc)
    trace.add("hedging.propose_ratio", {
        "strategy": strategy, "backend_requested": session.backend if llm_required else "rules",
        "backend_used": used, "llm_model_id": session.model_id if llm_required else None,
        "prompt_sha256": input_hash, "fallback": fallback,
    }, decision)
    selected_candidate = next(
        (row for row in candidates if abs(row["ratio"] - decision["proposed_hedge_ratio"]) < 1e-9), None,
    )
    review = {
        "id": ident, "as_of": evidence.as_of, "agent": role, "strategy": strategy,
        "decision": decision, "selected_candidate": selected_candidate,
        "current_ratio": current, "forecast_model_id": trace.model_id,
        "backend_requested": session.backend if llm_required else "rules", "backend_used": used,
        "llm_required": llm_required, "decision_valid": fallback is None,
        "evidence_consistent": consistent if llm_required else True,
        "llm_model_id": session.model_id if llm_required else None, "fallback": fallback,
        "cached": result["cached"] if result else False, "cache_key": result["cache_key"] if result else None,
        "inference_ms": result["latency_ms"] if result else None,
        "original_inference_ms": result["origin_latency_ms"] if result else None,
        "observed_model": result["observed_model"] if result else None,
        "ollama_version": result["runtime_version"] if result else None, "prompt_sha256": input_hash,
        "recorded_at": timestamp(), "elapsed_ms": (perf_counter() - start) * 1000,
    }
    return review, trace.calls


def public_agents():
    return [asdict(agent) for agent in AGENTS.values()]
