"""Execute each policy on the same five-session holding schedule."""

import numpy as np
import pandas as pd

from .agent_defs import historical_evidence, review_decision
from .data import datestr
from .forecasting import eligible_positions
from .portfolio import Account, ENTRY_LAG, LABEL_LAG, mark_block
from .risk_metrics import drawdowns
from .settings import HOLD_SESSIONS, SESSIONS_PER_YEAR, WorkbenchError

FORECAST_STRATEGIES = {"forecast_rules", "forecast_agent"}


def decision_schedule(index, plan, start=None, end=None):
    split = plan.split
    earliest = max(start or split.test_start, split.test_start)
    latest = min(end or split.test_end, split.test_end)
    anchored = eligible_positions(index, split.test_start, split.test_end)[::HOLD_SESSIONS]
    result = [int(pos) for pos in anchored if index[pos].date() >= earliest and index[pos + LABEL_LAG].date() <= latest]
    if not result:
        raise WorkbenchError("Select a test period containing at least one complete, scheduled five-session hold.")
    return result


def enrich_curve(rows):
    nav = [row["nav"] for row in rows]
    drawdown = drawdowns(nav)
    returns = pd.Series([row["return"] for row in rows], dtype=float)
    volatility = returns.rolling(20).std() * np.sqrt(SESSIONS_PER_YEAR)
    for row, dd, vol in zip(rows, drawdown, volatility):
        row.update(cumulative_return=row["nav"] - 1, drawdown=float(dd),
                   rolling_volatility=float(vol) if np.isfinite(vol) else None)


def simulate(market, positions, forecasts, config, session, progress):
    strategies = config.strategies
    accounts = {strategy: Account.endowed(market.weights) for strategy in strategies}
    curves = {strategy: [] for strategy in strategies}
    control = accounts.get("none") or Account.endowed(market.weights)
    control_rows = curves.get("none", [])
    decisions, tool_calls = [], []
    for step, position in enumerate(positions, 1):
        day = market.index[position]
        evidence = historical_evidence(market, day, config.costs.risk_free_bps)
        if "none" not in strategies:
            control_rows.extend(mark_block(market, position, control, 0.0, config.costs))
        for strategy in strategies:
            forecast = forecasts[config.policy_model][day] if strategy in FORECAST_STRATEGIES else None
            account = accounts[strategy]
            review, calls = review_decision(
                evidence, forecast, config, session, role=config.agent, strategy=strategy,
                current=account.target, mask=config.mask, fixed=config.fixed_ratio,
            )
            # This branch reads forward execution prices only after the policy has returned.
            ratio = review["decision"]["proposed_hedge_ratio"]
            rows = mark_block(market, position, account, ratio, config.costs)
            for row in rows:
                row["decision_id"] = review["id"]
            decisions.append({
                **review, "execution_date": datestr(market.index[position + ENTRY_LAG]),
                "label_end": datestr(market.index[position + LABEL_LAG]),
            })
            tool_calls.extend(calls)
            curves[strategy].extend(rows)
        progress("Backtesting holding periods", step, len(positions))
    for rows in curves.values():
        enrich_curve(rows)
    return curves, control_rows, decisions, tool_calls
