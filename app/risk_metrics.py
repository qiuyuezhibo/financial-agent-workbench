"""Finite-sample risk and performance formulas for daily simple returns."""

import numpy as np

from .settings import SESSIONS_PER_YEAR


def compound(returns):
    return float(np.prod(1.0 + np.asarray(returns, dtype=float)) - 1.0)


def calculate_var(returns, confidence=0.95):
    losses = -np.asarray(returns, dtype=float)
    return float(np.quantile(losses, confidence)) if losses.size else None


def calculate_cvar(returns, confidence=0.95):
    losses = -np.asarray(returns, dtype=float)
    threshold = calculate_var(returns, confidence)
    return float(losses[losses >= threshold].mean()) if threshold is not None else None


def drawdowns(nav):
    nav = np.asarray(nav, dtype=float)
    peak = np.maximum.accumulate(np.r_[1.0, nav])[1:]
    return nav / peak - 1


def calculate_metrics(returns, risk_free_bps=0.0, reference=None):
    returns = np.asarray(returns, dtype=float)
    n = returns.size
    if not n:
        return {"sessions": 0}
    nav = np.cumprod(1 + returns)
    sd = float(returns.std(ddof=1)) if n > 1 else 0.0
    daily_rf = (1 + risk_free_bps / 10_000) ** (1 / SESSIONS_PER_YEAR) - 1
    excess = returns - daily_rf
    downside = float(np.sqrt(np.mean(np.minimum(excess, 0) ** 2)))
    rf_scale = np.sqrt(SESSIONS_PER_YEAR) * float(excess.mean())
    reference_sd = float(np.std(reference, ddof=1)) if reference is not None and n > 1 else 0.0
    return {
        "sessions": int(n),
        "cumulative_return": float(nav[-1] - 1),
        "annualized_return": float(nav[-1] ** (SESSIONS_PER_YEAR / n) - 1),
        "annualized_volatility": float(sd * np.sqrt(SESSIONS_PER_YEAR)),
        "sharpe": float(rf_scale / sd) if sd > 1e-12 else None,
        "sortino": float(rf_scale / downside) if downside > 1e-12 else None,
        "max_drawdown": float(drawdowns(nav).min()),
        "var_95": calculate_var(returns),
        "cvar_95": calculate_cvar(returns),
        "hedging_effectiveness": 1 - (sd / reference_sd) ** 2 if reference_sd > 1e-12 else None,
    }
