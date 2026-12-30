"""Open fills on a slow clock, exits that must be complete, and a drawdown stop that sells what it closes."""

import numpy as np
import pandas as pd
import pytest

from quantdsl_backtest.dsl.backtest_config import DrawdownPolicy, RiskChecks
from quantdsl_backtest.dsl.factors import FieldFactor
from quantdsl_backtest.dsl.portfolio import (
    Book,
    EqualWeight,
    LongShortPortfolio,
    SectorNeutral,
    TargetWeights,
    TopN,
)
from quantdsl_backtest.dsl.signals import Identity

from .test_day_book import CLOSE, IDX, OPEN, _all_in, _run, _strategy

HOLD = dict(fill_on="open", exit_on="hold", at="market_close")


@pytest.mark.parametrize(
    "frequency, start", [("1w", "2024-01-04"), ("1m", "2024-01-30")]
)
def test_a_target_queued_on_a_slow_clock_is_filled_at_the_next_open(
    monkeypatch, frequency, start
):
    idx = pd.bdate_range(start, periods=8)
    px = pd.DataFrame({"A": np.linspace(100.0, 107.0, 8), "B": 50.0}, index=idx)
    w = pd.DataFrame({"A": 0.0, "B": 0.0}, index=idx)
    turn = idx[2]  # the first bar of the new week, or month
    w.loc[turn:, "A"] = 1.0
    res = _run(
        monkeypatch, _strategy(w, frequency=frequency, **HOLD), open_=px, close=px
    )
    assert list(res.trades["datetime"]) == [idx[3]]  # not a week or a month later
    assert (res.positions["A"].loc[idx[3] :] > 0).all()


def test_the_daily_clock_with_open_fills_is_as_it_was(monkeypatch):
    w = pd.DataFrame(
        {"A": [1.0, 0.0, 1.0, 0.5, 0.0], "B": [0.0, 1.0, 0.0, 0.5, 1.0]}, index=IDX
    )
    res = _run(monkeypatch, _strategy(w, **HOLD))
    filled = w.shift(1).fillna(0.0)
    equity, prev = [10_000.0], filled.iloc[0]
    for i in range(1, 5):
        night = float((prev * (OPEN.iloc[i] / CLOSE.iloc[i - 1] - 1.0)).sum())
        day = float((filled.iloc[i] * (CLOSE.iloc[i] / OPEN.iloc[i] - 1.0)).sum())
        equity.append(equity[-1] * (1.0 + night) * (1.0 + day))
        gross = filled.iloc[i] * CLOSE.iloc[i] / OPEN.iloc[i]
        prev = gross / (1.0 + day)
    np.testing.assert_allclose(res.equity.to_numpy(), equity, rtol=1e-12)


def test_holding_what_is_decided_and_filled_at_the_same_open(monkeypatch):
    """A target decided before the open and filled there is last bar's target of the next-open mode."""
    rng = np.random.default_rng(3)
    w = pd.DataFrame(rng.dirichlet([1.0, 1.0], 5), index=IDX, columns=["A", "B"])
    own = _run(
        monkeypatch, _strategy(w, fill_on="open", exit_on="hold", at="market_open")
    )
    nxt = _run(monkeypatch, _strategy(w.shift(-1).fillna(0.0), **HOLD))
    assert (
        own.weights.iloc[0].sum() == pytest.approx(1.0)
        and nxt.weights.iloc[0].sum() == 0.0
    )  # in a bar earlier
    np.testing.assert_allclose(
        own.weights.iloc[1:].to_numpy(), nxt.weights.iloc[1:].to_numpy(), rtol=1e-9
    )
    np.testing.assert_allclose(
        own.returns.iloc[2:].to_numpy(), nxt.returns.iloc[2:].to_numpy(), rtol=1e-9
    )


def test_an_order_queued_for_the_open_does_not_wait_for_what_the_close_will_say(
    monkeypatch,
):
    """hold_when_no_targets keeps the book when a target is empty; it cannot hold back yesterday's order."""
    w = pd.DataFrame({"A": [1.0, 0.0, 0.0, 0.0, 0.0], "B": 0.0}, index=IDX)
    strategy = _strategy(w, **HOLD)
    strategy.backtest.extra = {"hold_when_no_targets": True}
    res = _run(monkeypatch, strategy)
    assert (
        list(res.trades["datetime"]) == [IDX[1]]
        and res.trades["price"].iloc[0] == OPEN["A"].iloc[1]
    )
    assert (
        res.positions["A"].tolist()[1:] == [res.positions["A"].iloc[1]] * 4
        and res.positions["A"].iloc[1] > 0
    )


def test_a_volume_cap_limits_an_entry_and_never_the_exit_of_an_overnight_book(
    monkeypatch,
):
    volume = pd.DataFrame(
        {"A": [1_000.0, 100.0, 1_000.0, 100.0, 1_000.0], "B": 1e12}, index=IDX
    )
    res = _run(
        monkeypatch,
        _strategy(
            _all_in(),
            fill_on="close",
            exit_on="next_open",
            at="market_close",
            participation=0.05,
        ),
        volume=volume,
    )
    tr = res.trades
    buys, sells = tr[tr["fill_at"] == "close"], tr[tr["fill_at"] == "open"]
    assert buys["quantity"].iloc[0] == pytest.approx(50.0)  # 5% of 1,000 shares
    # The next open trades 100 shares in all: the 50 are sold there and none stays in the book.
    np.testing.assert_allclose(
        -sells["quantity"].to_numpy(), buys["quantity"].to_numpy()[:-1], rtol=1e-12
    )


@pytest.mark.parametrize("frequency", ["1d", "1w", "1m"])
@pytest.mark.parametrize("fill_on", ["close", "open"])
def test_a_drawdown_stop_sells_what_it_closes(monkeypatch, frequency, fill_on):
    idx = pd.bdate_range("2024-01-02", periods=8)
    px = pd.DataFrame({"A": [100.0] * 3 + [70.0] * 5, "B": 50.0}, index=idx)
    w = pd.DataFrame({"A": 1.0, "B": 0.0}, index=idx)
    risk = RiskChecks(drawdown=DrawdownPolicy(mode="hard_kill", threshold=0.2))
    res = _run(
        monkeypatch,
        _strategy(w, frequency=frequency, fill_on=fill_on, exit_on="hold", at="market_close", risk=risk, commission_bps=10.0),
        open_=px, close=px,
    )  # fmt: skip
    tr = res.trades
    assert (
        tr["quantity"].sum() == pytest.approx(0.0, abs=1e-9)
        and tr["side"].iloc[-1] == "SELL"
    )
    # Down 30 a share, less what every order cost: the rest of the money is still there.
    lost = 30.0 * res.positions["A"].iloc[2] + tr["commission"].sum()
    assert (
        res.equity.iloc[-1] == pytest.approx(10_000.0 - lost, rel=1e-12)
        and lost < 3_100.0
    )
    assert (res.positions.iloc[-4:].abs().sum(axis=1) == 0).all()


def test_sector_neutral_is_named_as_not_enforced(monkeypatch, caplog):
    portfolio = LongShortPortfolio(
        long_book=Book("long", TopN("score", 1), EqualWeight()),
        rebalance_frequency="1d",
        target_gross_leverage=1.0,
        target_net_exposure=1.0,
        max_abs_weight_per_name=1.0,
        sector_neutral=SectorNeutral(),
    )
    strategy = _strategy(
        portfolio=portfolio, fill_on="close", exit_on="hold",
        signals={"score": Identity("x")}, factors={"x": FieldFactor(name="x", field="x")},
    )  # fmt: skip
    _run(monkeypatch, strategy, x=CLOSE)
    assert sum("NOT sector neutral" in r.getMessage() for r in caplog.records) == 1
    caplog.clear()
    portfolio.sector_neutral = None
    _run(monkeypatch, strategy, x=CLOSE)
    assert not any("sector neutral" in r.getMessage() for r in caplog.records)


def test_target_weights_stay_the_default(monkeypatch):
    p = TargetWeights(weights=_all_in())
    assert (
        p.target_net_exposure,
        p.exposure_signal,
        p.notional_limits,
        p.rebalance_at,
    ) == (
        None,
        None,
        None,
        "market_close",
    )
