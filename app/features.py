"""Causal predictors computed from observations known at the decision close."""

import numpy as np
import pandas as pd

from .portfolio import calculate_returns
from .settings import BETA_SESSIONS, SESSIONS_PER_YEAR

FEATURE_WARMUP = BETA_SESSIONS + 1


def compute_features(portfolio_return, market_return):
    """Each row depends only on that row and earlier rows."""
    log_growth = np.log1p(portfolio_return)
    level = np.exp(log_growth.cumsum())
    gains = portfolio_return.clip(lower=0).rolling(14).mean()
    losses = (-portfolio_return).clip(lower=0).rolling(14).mean()
    movement = gains + losses
    rsi = (100 * gains / movement).mask(movement == 0, 50.0)
    variance = market_return.rolling(BETA_SESSIONS).var()
    covariance = portfolio_return.rolling(BETA_SESSIONS).cov(market_return)
    vol = portfolio_return.rolling(BETA_SESSIONS).std()
    correlation = portfolio_return.rolling(BETA_SESSIONS).corr(market_return)
    return pd.DataFrame({
        "portfolio_daily": portfolio_return,
        "portfolio_return_5": np.expm1(log_growth.rolling(5).sum()),
        "portfolio_momentum_20": np.expm1(log_growth.rolling(20).sum()),
        "portfolio_ma5_gap": level / level.rolling(5).mean() - 1,
        "portfolio_ma20_gap": level / level.rolling(20).mean() - 1,
        "portfolio_vol_20": portfolio_return.rolling(20).std() * np.sqrt(SESSIONS_PER_YEAR),
        "portfolio_rsi_14": rsi,
        "portfolio_market_correlation_60": correlation.mask((variance <= 1e-15) | (vol <= 1e-12), 0).clip(-1, 1),
        "portfolio_market_beta_60": (covariance / variance).mask(variance <= 1e-15, 0),
        "market_daily": market_return,
        "market_momentum_20": np.expm1(np.log1p(market_return).rolling(20).sum()),
        "market_vol_20": market_return.rolling(20).std() * np.sqrt(SESSIONS_PER_YEAR),
    }).replace([np.inf, -np.inf], np.nan)


def market_features(market, through, *, tail=None):
    observed = market.observed.loc[:through]
    if tail is not None:
        observed = observed.tail(tail)
    port = calculate_returns(observed.loc[:, list(market.symbols)], market.weights)
    return compute_features(port, observed[market.benchmark])
