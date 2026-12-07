"""Equal-weight long sleeve and a fixed-share short overlay between rebalances."""

from dataclasses import dataclass

import numpy as np

from .data import datestr
from .settings import HOLD_SESSIONS, SESSIONS_PER_YEAR, WorkbenchError

ENTRY_LAG = 1
LABEL_LAG = ENTRY_LAG + HOLD_SESSIONS


def get_positions(symbols, weights):
    return [{"symbol": symbol, "weight": float(weight)} for symbol, weight in zip(symbols, weights)]


def calculate_returns(asset_returns, weights):
    """Unfunded-cost, daily rebalanced weighted simple returns."""
    return asset_returns @ np.asarray(weights, dtype=float)


def trade_cost(notional, bps):
    return abs(notional) * bps / 10_000


def daily_carry(notional, annual_bps):
    return notional * annual_bps / (10_000 * SESSIONS_PER_YEAR)


@dataclass
class Account:
    nav: float
    long_marks: np.ndarray
    short_mark: float = 0.0
    target: float = 0.0

    @classmethod
    def endowed(cls, weights):
        return cls(1.0, weights.copy())


def mark_block(market, position, account, ratio, costs):
    """Execute at position+1 and mark the next five open/open or close/close intervals."""
    stop = position + LABEL_LAG
    if stop >= len(market.index):
        raise WorkbenchError("The archive does not contain a complete five-session holding period.")
    desired = ratio * account.nav
    weights = market.weights
    records = []
    for step in range(position + ENTRY_LAG + 1, stop + 1):
        first = not records
        opening_nav = account.nav
        long_dollars = weights * (opening_nav if first else account.long_marks.sum())
        long_turn = float(np.abs(long_dollars - account.long_marks).sum())
        hedge_turn = abs(desired - account.short_mark) if first else 0.0
        beginning_short = desired if first else account.short_mark
        trade = trade_cost(long_turn, costs.long_trade_bps) + trade_cost(hedge_turn, costs.hedge_trade_bps)
        borrow = daily_carry(beginning_short, costs.borrow_bps)
        financing = daily_carry(beginning_short * costs.collateral_fraction, costs.financing_bps)
        dividend = daily_carry(beginning_short, costs.additional_dividend_bps)
        daily_returns = market.execution.iloc[step].to_numpy()
        long_profit = long_dollars * daily_returns[:-1]
        short_loss = beginning_short * daily_returns[-1]
        account.nav = opening_nav + float(long_profit.sum()) - short_loss - trade - borrow - financing - dividend
        if not np.isfinite(account.nav) or account.nav <= 0:
            raise WorkbenchError(f"The simulated portfolio reached nonpositive NAV on {datestr(market.index[step])}.")
        account.long_marks = long_dollars + long_profit
        account.short_mark = beginning_short + short_loss
        account.target = ratio
        records.append({
            "date": datestr(market.index[step]),
            "entry_mark": datestr(market.index[step - 1]),
            "nav": float(account.nav), "return": float(account.nav / opening_nav - 1),
            "unhedged_return": float(calculate_returns(daily_returns[:-1], weights)),
            "benchmark_return": float(daily_returns[-1]), "hedge_ratio": ratio,
            "gross_exposure": float((account.long_marks.sum() + account.short_mark) / account.nav),
            "rebalance": first, "turnover": float((long_turn + hedge_turn) / opening_nav),
            "long_turnover": float(long_turn / opening_nav), "hedge_turnover": float(hedge_turn / opening_nav),
            "transaction_cost": float(trade), "borrow_cost": float(borrow),
            "financing_cost": float(financing), "dividend_cost": float(dividend),
        })
    return records
