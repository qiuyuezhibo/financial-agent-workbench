"""Historical and forecast-conditioned candidate risk estimates."""

import numpy as np

from .portfolio import daily_carry, trade_cost
from .risk_metrics import calculate_cvar, calculate_var
from .settings import BETA_SESSIONS, HOLD_SESSIONS, WorkbenchError


def action_grid(step, costs):
    maximum = round(costs.max_gross_exposure - 1, 10)
    grid = {round(i * step, 10) for i in range(round(1 / step) + 1) if i * step <= maximum + 1e-9}
    return sorted(grid | {maximum})


def validate_ratio(value, action_space):
    if not action_space or isinstance(value, bool) or not np.isfinite(value):
        raise WorkbenchError("The hedge ratio must be a finite number on the allowed grid.")
    candidate = min(action_space, key=lambda ratio: abs(value - ratio))
    if abs(candidate - value) > 1e-9:
        raise WorkbenchError("The hedge ratio must be on the allowed grid.")
    return candidate


def calculate_beta(portfolio, benchmark):
    portfolio = np.asarray(portfolio, dtype=float)[-BETA_SESSIONS:]
    benchmark = np.asarray(benchmark, dtype=float)[-BETA_SESSIONS:]
    if len(portfolio) < BETA_SESSIONS or len(benchmark) < BETA_SESSIONS:
        return None
    variance = float(np.var(benchmark))
    return float(np.mean((portfolio - portfolio.mean()) * (benchmark - benchmark.mean())) / variance) if variance > 1e-15 else 0.0


def evaluate_candidates(portfolio, benchmark, grid, current_ratio, costs, forecast=None, long_turnover=0):
    portfolio = np.asarray(portfolio, dtype=float)[-BETA_SESSIONS:]
    benchmark = np.asarray(benchmark, dtype=float)[-BETA_SESSIONS:]
    beta = calculate_beta(portfolio, benchmark)
    if beta is None:
        return []
    port_scen = np.prod(1 + np.lib.stride_tricks.sliding_window_view(portfolio, HOLD_SESSIONS), axis=1) - 1
    bench_scen = np.prod(1 + np.lib.stride_tricks.sliding_window_view(benchmark, HOLD_SESSIONS), axis=1) - 1
    if forecast is not None:
        residual = port_scen - beta * bench_scen
        sigma = bench_scen.std(ddof=1)
        standardized = (bench_scen - bench_scen.mean()) / sigma if sigma > 1e-12 else np.zeros_like(bench_scen)
        bench_scen = forecast["return"] + forecast["volatility"] * standardized
        port_scen = residual + beta * bench_scen
    rows = []
    for ratio in grid:
        transaction = trade_cost(ratio - current_ratio, costs.hedge_trade_bps)
        transaction += HOLD_SESSIONS * trade_cost(long_turnover, costs.long_trade_bps)
        carry = HOLD_SESSIONS * daily_carry(ratio, costs.short_carry_bps)
        net = port_scen - ratio * bench_scen - transaction - carry
        expectation = float(net.mean())
        volatility = float(net.std(ddof=1))
        cvar = calculate_cvar(net)
        rows.append({
            "ratio": ratio, "estimated_return": expectation, "estimated_volatility": volatility,
            "var_95": calculate_var(net), "cvar_95": cvar, "estimated_transaction_cost": transaction,
            "estimated_carry": carry, "gross_exposure": 1 + ratio,
            "score": expectation - volatility - 0.25 * max(0, cvar),
        })
    return rows


def propose_ratio(candidates, current_ratio):
    if not candidates:
        return 0.0
    selected = max(candidates, key=lambda row: (row["score"], -abs(row["ratio"] - current_ratio), -row["ratio"]))
    return selected["ratio"]
