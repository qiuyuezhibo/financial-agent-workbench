import hashlib
import sys
from datetime import date
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from app.data import DataStore, Market
from app.hedging import action_grid, calculate_beta, evaluate_candidates, propose_ratio
from app.portfolio import Account, calculate_returns, mark_block
from app.risk_metrics import calculate_cvar, calculate_metrics, calculate_var, compound
from app.schemas import Costs, Scope
from app.settings import Settings, WorkbenchError


def miniature(long, index):
    rows = pd.DataFrame({"A": long, "SPY": index}, index=pd.bdate_range("2022-01-03", periods=len(long)))
    return Market({"kind": "synthetic"}, pd.DataFrame(), "SPY", ("A",), rows, rows)


def test_weighted_returns_and_compounding():
    returns = np.array([[.10, -.02], [-.04, .02]])
    result = calculate_returns(returns, np.array([.5, .5]))
    assert result == pytest.approx([.04, -.01])
    assert compound(result) == pytest.approx(1.04 * .99 - 1)


def test_five_interval_hedge_waits_for_the_next_mark():
    market = miniature([0, .30, .03, -.01, .02, 0, .005], [0, .6, .02, .03, -.01, .01, -.02])
    ratio = .5
    account = Account.endowed(market.weights)
    rows = mark_block(market, 0, account, ratio, Costs(hedge_trade_bps=0, borrow_bps=0))
    assert rows[0]["entry_mark"] == "2022-01-04"
    assert rows[0]["date"] == "2022-01-05"
    assert len(rows) == 5
    assert rows[-1]["nav"] - 1 == pytest.approx(
        compound(market.execution.A.iloc[2:]) - ratio * compound(market.execution.SPY.iloc[2:])
    )
    assert rows[0]["gross_exposure"] == pytest.approx((1.03 + .5 * 1.02) / rows[0]["nav"])


def test_transaction_borrow_financing_and_dividend_costs():
    market = miniature(np.zeros(7), np.zeros(7))
    costs = Costs(hedge_trade_bps=10, borrow_bps=100, financing_bps=80, additional_dividend_bps=20, collateral_fraction=.5)
    rows = mark_block(market, 0, Account.endowed(market.weights), .4, costs)
    assert rows[0]["hedge_turnover"] == .4
    assert rows[0]["transaction_cost"] == pytest.approx(.4 * .001)
    assert rows[0]["borrow_cost"] == pytest.approx(.4 * .01 / 252)
    assert rows[0]["financing_cost"] == pytest.approx(.4 * .5 * .008 / 252)
    assert rows[0]["dividend_cost"] == pytest.approx(.4 * .002 / 252)
    assert [row["transaction_cost"] for row in rows[1:]] == [0] * 4
    assert rows[-1]["nav"] == pytest.approx(1 - .4 * .001 - 5 * .4 * .016 / 252)


def test_long_turnover_charged_on_drift_rebalance():
    market = miniature(np.zeros(7), np.zeros(7))
    data = market.execution.assign(A2=0.0)[["A", "A2", "SPY"]]
    data.loc[data.index[2], "A"] = .10
    both = Market(market.manifest, market.source, "SPY", ("A", "A2"), data, data)
    rows = mark_block(both, 0, Account.endowed(both.weights), 0, Costs(long_trade_bps=20))
    assert rows[0]["transaction_cost"] == 0
    assert rows[1]["transaction_cost"] == pytest.approx(.05 * .002)
    assert rows[1]["long_turnover"] == pytest.approx(.05 / 1.05)


def test_var_cvar_and_risk_performance_metrics():
    returns = [-.05, -.03, 0, .02, .04]
    assert calculate_var(returns) == pytest.approx(.046)
    assert calculate_cvar(returns) == pytest.approx(.05)
    assert calculate_var([]) is None
    metrics = calculate_metrics(returns, reference=np.array(returns) * 2)
    assert metrics["max_drawdown"] == pytest.approx(.95 * .97 - 1)
    assert metrics["cumulative_return"] == pytest.approx(compound(returns))
    assert metrics["hedging_effectiveness"] == pytest.approx(.75)
    assert metrics["annualized_volatility"] == pytest.approx(np.std(returns, ddof=1) * np.sqrt(252))


def test_beta_and_candidate_scenarios():
    market = np.linspace(-.017, .019, 60)
    long = .7 * market
    assert calculate_beta(long, market) == pytest.approx(.7)
    assert calculate_beta(long[:59], market[:59]) is None
    costs = Costs(hedge_trade_bps=0, borrow_bps=0, max_gross_exposure=1.75)
    grid = action_grid(.1, costs)
    assert grid[-1] == .75
    historical = evaluate_candidates(long, market, grid, .2, costs)
    expected = evaluate_candidates(long, market, grid, .2, costs, {"return": -.02, "volatility": .04})
    assert propose_ratio(historical, .2) == .7
    assert expected[0]["estimated_return"] < historical[0]["estimated_return"]
    assert expected[-1]["gross_exposure"] == 1.75


def test_price_import_derives_adjusted_open_and_preserves_source(tmp_path):
    raw = (
        b"Date,Symbol,Open,Close,Adj Close\n"
        b"2022-01-03,SPY,100,110,55\n2022-01-04,SPY,55,60,60\n"
        b"2022-01-03,QQQ,100,110,110\n2022-01-04,QQQ,110,120,120\n"
    )
    store = DataStore(tmp_path)
    manifest = store.import_prices([("vendor.csv", raw, None)], "Prices", "Vendor snapshot", "2023-01-01")
    market = store.market(Scope(dataset=manifest["id"]))
    assert market.observed.SPY.iloc[1] == pytest.approx(60 / 55 - 1)
    assert market.execution.SPY.iloc[1] == pytest.approx(55 / 50 - 1)
    assert manifest["download_date"] == "2023-01-01"
    assert manifest["files"][0]["sha256"] == hashlib.sha256(raw).hexdigest()
    path = store.raw / manifest["id"] / manifest["files"][0]["stored_file"]
    assert path.read_bytes() == raw
    assert store.import_prices([("vendor.csv", raw, None)], "Prices", "Vendor snapshot", "2023-01-01") == manifest


def test_equity_import_rejects_uncertified_prices_and_internal_gaps(tmp_path):
    store = DataStore(tmp_path)
    raw = (
        b"date,symbol,open,close\n"
        b"2022-01-03,SPY,100,101\n2022-01-04,SPY,101,103\n2022-01-05,SPY,103,104\n"
        b"2022-01-03,QQQ,100,101\n2022-01-05,QQQ,103,104\n"
    )
    with pytest.raises(WorkbenchError, match="Certify adjustment"):
        store.import_prices([("data.csv", raw, None)], "Prices", "Test")
    assert store.list() == []
    manifest = store.import_prices([("data.csv", raw, None)], "Prices", "Test", adjusted=True)
    with pytest.raises(WorkbenchError, match="complete common sessions"):
        store.market(Scope(dataset=manifest["id"]))


def test_preserves_symbols_that_match_csv_missing_value_tokens(tmp_path):
    raw = (
        b"date,symbol,adj_open,adj_close\n"
        b"2022-01-03,SPY,100,101\n2022-01-04,SPY,101,103\n"
        b"2022-01-03,NA,100,101\n2022-01-04,NA,103,104\n"
    )
    store = DataStore(tmp_path)
    manifest = store.import_prices([("prices.csv", raw, None)], "Prices", "Test")
    assert store.market(Scope(dataset=manifest["id"])).symbols == ("NA",)


def test_french_uses_value_weighted_returns_and_lagged_close(tmp_path):
    file = (
        b"Provenance\n\nAverage Value Weighted Returns -- Daily\n,TECH,SHOPS\n"
        b"20220103,1,2\n20220104,3,4\n20220105,5,6\n\n"
        b"Average Equal Weighted Returns -- Daily\n,TECH,SHOPS\n20220103,60,70\n"
    )
    factor = b"Source\n,Mkt-RF,SMB,HML,RF\n20220103,1,2,3,.01\n20220104,2,0,1,.02\n20220105,3,0,2,.03\n"
    store = DataStore(tmp_path)
    manifest = store.import_french(("i.csv", file), ("f.csv", factor))
    market = store.market(Scope(dataset=manifest["id"]))
    assert manifest["kind"] == "french"
    assert manifest["execution"] == "lagged_close"
    assert market.observed.TECH.iloc[0] == pytest.approx(.01)
    assert market.execution.MARKET.iloc[1] == pytest.approx(.0202)
    assert "RF" not in manifest["symbols"]
    assert "RF" in manifest["factor_columns"]


def test_yahoo_import_is_opt_in_and_uses_adjusted_daily_open(tmp_path, monkeypatch):
    calls = []

    class Ticker:
        def __init__(self, name):
            self.name = name

        def history(self, **kwargs):
            calls.append((self.name, kwargs))
            return pd.DataFrame({"Open": [100, 105], "Close": [102, 106]}, index=pd.bdate_range("2022-01-03", periods=2))

    monkeypatch.setitem(sys.modules, "yfinance", SimpleNamespace(Ticker=Ticker, __version__="test-fixture"))
    store = DataStore(tmp_path)
    args = (["QQQ"], date(2022, 1, 3), date(2022, 1, 4), "SPY", "Yahoo research sample")
    with pytest.raises(WorkbenchError, match="disabled"):
        store.download_yahoo(Settings(home=tmp_path), *args)
    manifest = store.download_yahoo(Settings(home=tmp_path, enable_yahoo=True), *args)
    assert set(name for name, _ in calls) == {"SPY", "QQQ"}
    assert all(kwargs["auto_adjust"] and kwargs["interval"] == "1d" and kwargs["end"] == "2022-01-05" for _, kwargs in calls)
    assert "yfinance test-fixture" in manifest["source"] and len(manifest["files"]) == 2
    assert store.market(Scope(dataset=manifest["id"])).execution.SPY.iloc[1] == pytest.approx(.05)
