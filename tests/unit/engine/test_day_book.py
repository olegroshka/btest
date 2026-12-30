"""OrderPolicy(fill_on="open", exit_on="close"): buy at a bar's open, sell at the same bar's close, flat at night."""

import numpy as np
import pandas as pd
import pytest

import quantdsl_backtest.engine.backtest_runner as br
from quantdsl_backtest.data.schema import MarketData
from quantdsl_backtest.dsl.backtest_config import (
    BacktestConfig,
    DrawdownPolicy,
    RiskChecks,
)
from quantdsl_backtest.dsl.costs import (
    BorrowCost,
    Commission,
    Costs,
    FinancingCost,
    StaticFees,
)
from quantdsl_backtest.dsl.data_config import DataConfig
from quantdsl_backtest.dsl.execution import (
    Execution,
    LatencyModel,
    OrderPolicy,
    PowerLawSlippageModel,
    VolumeParticipation,
)
from quantdsl_backtest.dsl.factors import FieldFactor, ReturnFactor
from quantdsl_backtest.dsl.portfolio import NotionalLimits, TargetWeights
from quantdsl_backtest.dsl.signals import Add, Identity, Lag, RollingMean
from quantdsl_backtest.dsl.strategy import Strategy
from quantdsl_backtest.dsl.universe import Universe
from quantdsl_backtest.engine.analytics.types import SignalAnalyticsConfig
from quantdsl_backtest.engine.backtest_runner import run_backtest
from quantdsl_backtest.engine.vectorized_engine import run_backtest_vectorized

IDX = pd.bdate_range("2024-01-02", periods=5)
#        day:      0      1      2      3      4
OPEN = pd.DataFrame(
    {"A": [100.0, 102.0, 99.0, 101.0, 100.0], "B": [50.0, 49.0, 50.0, 52.0, 51.0]},
    index=IDX,
)
CLOSE = pd.DataFrame(
    {"A": [101.0, 110.0, 100.0, 90.0, 100.0], "B": [50.0, 50.0, 40.0, 50.0, 50.0]},
    index=IDX,
)
ZERO = PowerLawSlippageModel(base_bps=0.0, k=0.0)


def _strategy(
    weights=None,
    *,
    fill_on="open",
    exit_on="close",
    at="market_open",
    delay=0,
    frequency="1d",
    commission_bps=0.0,
    floor=0.0,
    cash=10_000.0,
    slippage=ZERO,
    exit_slippage=None,
    participation=1.0,
    engine="event_driven",
    factors=None,
    signals=None,
    portfolio=None,
    risk=None,
    borrow=0.0,
    analytics=None,
    **policy,
):
    portfolio = portfolio or TargetWeights(
        weights=weights,
        rebalance_frequency=frequency,
        rebalance_at=at,
        signal_delay_bars=delay,
    )
    strategy = Strategy(
        name="day",
        data=DataConfig(
            source="dummy://",
            calendar="XNYS",
            frequency="1d",
            start="2024-01-01",
            end="2024-12-31",
        ),
        universe=Universe(name="u"),
        factors=factors or {},
        signals=signals or {},
        portfolio=portfolio,
        execution=Execution(
            order_policy=OrderPolicy(fill_on=fill_on, exit_on=exit_on, **policy),
            latency=LatencyModel(),
            slippage=slippage,
            volume_limits=VolumeParticipation(max_participation=participation),
            exit_slippage=exit_slippage,
        ),
        costs=Costs(
            commission=Commission(
                type="bps_notional", amount=commission_bps, min_per_order=floor
            ),
            borrow=BorrowCost(default_annual_rate=borrow),
            financing=FinancingCost(),
            fees=StaticFees(),
        ),
        backtest=BacktestConfig(
            cash_initial=cash, engine=engine, risk_checks=risk or RiskChecks()
        ),
    )
    strategy.backtest.reporting.output_dir = None
    strategy.backtest.reporting.signal_analytics = analytics
    return strategy


def _run(monkeypatch, strategy, open_=OPEN, close=CLOSE, volume=1e12, **fields):
    names = list(close.columns)
    volumes = pd.DataFrame(volume, index=close.index, columns=names)
    bars = {
        n: pd.DataFrame(
            {
                "open": open_[n],
                "close": close[n],
                "volume": volumes[n],
                **{f: v[n] for f, v in fields.items()},
            }
        )
        for n in names
    }
    market = MarketData(
        bars=bars,
        instruments=names,
        fields=["open", "close", "volume", *fields],
        frequency="1d",
        calendar="XNYS",
    )
    monkeypatch.setattr(
        br, "load_data_for_strategy", lambda _s: (market, close.copy(), volumes.copy())
    )
    monkeypatch.setattr(
        br, "load_income_for_strategy", lambda _s, instruments, dates: None
    )
    return run_backtest(strategy)


def _all_in(name="A"):
    w = pd.DataFrame(0.0, index=IDX, columns=["A", "B"])
    w[name] = 1.0
    return w


def test_the_exit_needs_an_open_fill():
    with pytest.raises(ValueError, match="fill_on='open'"):
        OrderPolicy(fill_on="close", exit_on="close")
    with pytest.raises(ValueError, match="exit_on"):
        OrderPolicy(exit_on="noon")
    assert OrderPolicy(fill_on="open", exit_on="close").exit_on == "close"


def test_only_the_daytime_move_of_the_same_bar_is_earned(monkeypatch):
    res = _run(monkeypatch, _strategy(_all_in()))
    day = (CLOSE["A"] / OPEN["A"]).to_numpy()
    np.testing.assert_allclose(
        res.equity.to_numpy(), 10_000.0 * np.cumprod(day), rtol=1e-12
    )
    np.testing.assert_allclose(
        res.returns.to_numpy(), day - 1.0, rtol=1e-9
    )  # the first bar earns too
    assert res.metrics["total_return"] == pytest.approx(np.prod(day) - 1.0, rel=1e-12)


def test_a_short_earns_the_fall(monkeypatch):
    res = _run(monkeypatch, _strategy(-_all_in(), borrow=0.5))
    day = (CLOSE["A"] / OPEN["A"]).to_numpy()
    # A short closed the same day owes no borrow for the night, whatever the rate.
    np.testing.assert_allclose(
        res.equity.to_numpy(), 10_000.0 * np.cumprod(2.0 - day), rtol=1e-12
    )


def test_the_target_formed_at_the_close_is_filled_a_bar_later(monkeypatch):
    w = pd.DataFrame(0.0, index=IDX, columns=["A", "B"])
    w.iloc[1] = [1.0, 0.0]
    own = _run(monkeypatch, _strategy(w, at="market_open")).trades
    later = _run(monkeypatch, _strategy(w, at="market_close")).trades
    lagged = _run(monkeypatch, _strategy(w, at="market_open", delay=1)).trades
    assert set(own["datetime"]) == {IDX[1]}
    assert set(later["datetime"]) == set(lagged["datetime"]) == {IDX[2]}


def test_trades_are_tagged_and_the_book_is_flat_every_night(monkeypatch):
    res = _run(monkeypatch, _strategy(_all_in()))
    tr = res.trades
    buys, sells = tr[tr["fill_at"] == "open"], tr[tr["fill_at"] == "close"]
    assert (
        (buys["side"] == "BUY").all()
        and (sells["side"] == "SELL").all()
        and len(buys) == len(sells) == 5
    )
    np.testing.assert_allclose(buys["raw_price"].to_numpy(), OPEN["A"].to_numpy())
    np.testing.assert_allclose(sells["raw_price"].to_numpy(), CLOSE["A"].to_numpy())
    np.testing.assert_allclose(
        -sells["quantity"].to_numpy(), buys["quantity"].to_numpy(), rtol=1e-12
    )
    np.testing.assert_allclose(
        res.cash.to_numpy(), res.equity.to_numpy(), rtol=1e-12
    )  # all cash at the close


def test_the_report_shows_what_was_held_during_the_day(monkeypatch):
    w = pd.DataFrame({"A": 0.6, "B": -0.4}, index=IDX)
    res = _run(monkeypatch, _strategy(w))
    np.testing.assert_allclose(res.weights.to_numpy(), w.to_numpy(), rtol=1e-12)
    np.testing.assert_allclose(res.leverage.to_numpy(), 1.0, rtol=1e-12)
    np.testing.assert_allclose(
        (res.net_exposure / res.gross_exposure).to_numpy(), 0.2, rtol=1e-9
    )
    assert (res.positions["A"] > 0).all() and (res.positions["B"] < 0).all()
    # Everything is bought and sold every day: 100% of the account one way, not the change of the weights.
    assert res.metrics["turnover_daily"] == pytest.approx(1.0)


def test_matches_a_two_bars_per_session_run(monkeypatch):
    """The native mode equals the long-hand version: an 'am' bar closing at the open with the target and a
    'pm' bar closing at the close with a zero target, both filled at their own close."""
    rng = np.random.default_rng(7)
    idx = pd.bdate_range("2023-01-02", periods=60)
    names = ["A", "B", "C", "D"]
    path = 50.0 * np.exp(rng.normal(0.0, 0.01, (120, 4)).cumsum(axis=0))
    open_ = pd.DataFrame(path[0::2], index=idx, columns=names)
    close = pd.DataFrame(path[1::2], index=idx, columns=names)
    w = pd.DataFrame(rng.normal(0.0, 1.0, (60, 4)), index=idx, columns=names)
    w = w.sub(w.mean(axis=1), axis=0)
    w = w.div(w.abs().sum(axis=1), axis=0)

    kw = dict(
        commission_bps=2.0,
        floor=0.5,
        cash=25_000.0,
        slippage=PowerLawSlippageModel(base_bps=1.0, k=0.0),
    )
    native = _run(monkeypatch, _strategy(w, **kw), open_=open_, close=close)

    am, pm = idx + pd.Timedelta("09:30:00"), idx + pd.Timedelta("16:00:00")
    two = pd.concat([open_.set_axis(am), close.set_axis(pm)]).sort_index()
    w2 = pd.concat(
        [w.set_axis(am), pd.DataFrame(0.0, index=pm, columns=names)]
    ).sort_index()
    longhand = _run(
        monkeypatch,
        _strategy(w2, fill_on="close", exit_on="hold", at="market_close", **kw),
        open_=two,
        close=two,
    )
    np.testing.assert_allclose(
        native.equity.to_numpy(), longhand.equity.loc[pm].to_numpy(), rtol=1e-12
    )
    assert len(native.trades) == len(longhand.trades) == 60 * 4 * 2
    for column in ("commission", "slippage_usd"):
        assert native.trades[column].sum() == pytest.approx(
            longhand.trades[column].sum(), rel=1e-12
        )


def test_a_weekly_book_is_held_for_one_day_only(monkeypatch):
    idx = pd.bdate_range("2024-01-02", periods=8)  # Tue .. Thu of the following week
    open_ = pd.DataFrame({"A": 100.0}, index=idx)
    close = pd.DataFrame({"A": np.linspace(101.0, 108.0, 8)}, index=idx)
    w = pd.DataFrame({"A": 1.0}, index=idx)
    res = _run(monkeypatch, _strategy(w, frequency="1w"), open_=open_, close=close)
    assert sorted(set(res.trades["datetime"])) == [
        idx[0],
        idx[4],
    ]  # the first bar, then the next week's first
    assert res.equity.iloc[-1] == pytest.approx(10_000.0 * 1.01 * 1.05, rel=1e-12)


@pytest.mark.parametrize(
    "gate",
    [
        dict(no_trade_band=2.0),
        dict(min_trade_notional=20_000.0),
        dict(min_trade_units=1e6),
    ],
)
def test_the_gates_stop_an_entry_and_never_an_exit(monkeypatch, gate):
    assert _run(monkeypatch, _strategy(_all_in(), **gate)).trades.empty
    # Bought at 100 and worth less than the smallest order at the close: sold all the same.
    close = CLOSE.copy()
    close["A"] = 40.0
    res = _run(
        monkeypatch, _strategy(_all_in(), min_trade_notional=5_000.0), close=close
    )
    first = res.trades[res.trades["datetime"] == IDX[0]]
    assert first["quantity"].sum() == pytest.approx(0.0, abs=1e-9)


def test_no_opening_print_is_no_entry_and_no_closing_print_is_out_at_the_entry_price(
    monkeypatch,
):
    open_, close = OPEN.copy(), CLOSE.copy()
    open_.loc[IDX[1], "A"] = np.nan
    close.loc[IDX[3], "A"] = np.nan
    res = _run(monkeypatch, _strategy(_all_in()), open_=open_, close=close)
    assert IDX[1] not in set(res.trades["datetime"])
    assert res.returns.loc[IDX[1]] == 0.0 and res.returns.loc[IDX[3]] == pytest.approx(
        0.0, abs=1e-12
    )
    assert res.returns.loc[IDX[2]] == pytest.approx(100 / 99 - 1)


def test_a_drawdown_stop_ends_the_entries(monkeypatch):
    close = OPEN.copy()
    close.iloc[1] = OPEN.iloc[1] * 0.7  # -30% on the second day
    risk = RiskChecks(drawdown=DrawdownPolicy(mode="hard_kill", threshold=0.2))
    res = _run(monkeypatch, _strategy(_all_in(), risk=risk), close=close)
    assert set(res.trades["datetime"]) == {IDX[0], IDX[1]}
    np.testing.assert_allclose(res.equity.to_numpy()[1:], 7_000.0, rtol=1e-12)


def test_days_off_after_a_daily_loss(monkeypatch):
    idx = pd.bdate_range("2024-01-02", periods=9)
    open_ = pd.DataFrame({"A": 100.0}, index=idx)
    close = open_ * 1.01
    close.iloc[1] = 90.0
    w = pd.DataFrame({"A": 1.0}, index=idx)
    res = _run(
        monkeypatch,
        _strategy(w, risk=RiskChecks(max_daily_loss=0.05)),
        open_=open_,
        close=close,
    )
    # The loss is on day 1; the rule counts that day and stays out the four after it.
    assert sorted(set(res.trades["datetime"])) == [
        idx[0],
        idx[1],
        idx[6],
        idx[7],
        idx[8],
    ]


def test_each_leg_pays_its_own_slippage_from_data_columns(monkeypatch):
    k_in = pd.DataFrame({"A": 1000.0, "B": np.nan}, index=IDX)
    k_out = pd.DataFrame({"A": 500.0, "B": 0.0}, index=IDX)
    usual_in = pd.DataFrame(1_000.0, index=IDX, columns=["A", "B"])
    usual_out = pd.DataFrame(2_000.0, index=IDX, columns=["A", "B"])
    w = pd.DataFrame({"A": 0.5, "B": 0.5}, index=IDX)
    res = _run(
        monkeypatch,
        _strategy(
            w,
            slippage=PowerLawSlippageModel(base_bps=0.0, k=7.0, exponent=1.0, k_field="k_in", volume_field="usual_in"),
            exit_slippage=PowerLawSlippageModel(base_bps=2.0, k=9.0, exponent=1.0, k_field="k_out", volume_field="usual_out"),
        ),
        k_in=k_in, k_out=k_out, usual_in=usual_in, usual_out=usual_out,
    )  # fmt: skip
    first = res.trades[res.trades["datetime"] == IDX[0]].set_index(
        ["instrument", "fill_at"]
    )["slippage_bps"]
    qa, qb = 5_000.0 / 100.0, 5_000.0 / 50.0
    assert first["A", "open"] == pytest.approx(1000.0 * qa / 1_000.0)
    assert first["B", "open"] == pytest.approx(
        7.0 * qb / 1_000.0
    )  # no value in the column: the number k
    assert first["A", "close"] == pytest.approx(2.0 + 500.0 * qa / 2_000.0)
    assert first["B", "close"] == pytest.approx(2.0)


def test_a_slippage_field_that_is_not_in_the_data_is_refused(monkeypatch):
    with pytest.raises(ValueError, match="nowhere"):
        _run(
            monkeypatch,
            _strategy(_all_in(), slippage=PowerLawSlippageModel(k_field="nowhere")),
        )


def test_limits_on_the_money_per_name_follow_the_account(monkeypatch):
    signals = {"w": Identity("score"), "room": Identity("cap")}
    portfolio = TargetWeights(
        weights_signal="w",
        rebalance_at="market_open",
        signal_delay_bars=0,
        target_gross_leverage=1.0,
        notional_limits=NotionalLimits(max_signal="room"),
    )
    res = _run(
        monkeypatch,
        _strategy(
            portfolio=portfolio,
            signals=signals,
            factors={
                "score": FieldFactor(name="score", field="score"),
                "cap": FieldFactor(name="cap", field="cap"),
            },
        ),
        score=pd.DataFrame({"A": 0.8, "B": 0.2}, index=IDX),
        cap=pd.DataFrame({"A": 3_000.0, "B": 1e9}, index=IDX),
    )
    bought = res.trades[res.trades["fill_at"] == "open"].pivot(
        index="datetime", columns="instrument", values="notional"
    )
    np.testing.assert_allclose(bought["A"].to_numpy(), 3_000.0, rtol=1e-9)
    opened_with = np.r_[10_000.0, res.equity.to_numpy()[:-1]]
    np.testing.assert_allclose(
        bought["B"].to_numpy(), opened_with - 3_000.0, rtol=1e-3
    )  # filled up in steps


# --- the guard against looking ahead ---------------------------------------


def _reading(signal, factors, **kw):
    portfolio = TargetWeights(
        weights_signal="w",
        rebalance_at=kw.pop("at", "market_open"),
        signal_delay_bars=kw.pop("delay", 0),
    )
    return _strategy(portfolio=portfolio, factors=factors, signals={"w": signal}, **kw)


@pytest.mark.parametrize("field", ["open", "high", "low", "close", "volume"])
def test_a_signal_that_reads_the_bar_it_is_filled_in_is_refused(monkeypatch, field):
    factors = {
        "x": FieldFactor(name="x", field=field),
        "note": FieldFactor(name="note", field="note"),
    }
    with pytest.raises(ValueError, match="x of the same bar"):
        _run(
            monkeypatch, _reading(RollingMean(base=Add("note", "x"), window=3), factors)
        )


def test_what_was_known_before_the_open_is_accepted(monkeypatch):
    note = pd.DataFrame(0.5, index=IDX, columns=["A", "B"])
    factors = {
        "r": ReturnFactor(name="r", field="close", lookback=1),
        "note": FieldFactor(name="note", field="note"),
    }
    with pytest.raises(ValueError, match="r of the same bar"):
        _run(monkeypatch, _reading(Identity("r"), factors), note=note)
    for signal, kw in (
        (Identity("note"), {}),  # a data column is the author's word
        (Lag("r", periods=1), {}),
        (Identity("r"), dict(delay=1)),
        (Identity("r"), dict(at="market_close")),
    ):
        assert (
            len(_run(monkeypatch, _reading(signal, factors, **kw), note=note).equity)
            == 5
        )


def test_a_cap_on_the_volume_of_the_whole_day_is_refused(monkeypatch):
    with pytest.raises(ValueError, match="NotionalLimits"):
        _run(monkeypatch, _strategy(_all_in(), participation=0.1))


def test_the_vectorized_engine_refuses():
    for kw in (dict(), dict(exit_on="hold", at="market_close")):
        with pytest.raises(NotImplementedError):
            run_backtest_vectorized(_strategy(_all_in(), engine="vectorized", **kw))
    for kw in (
        dict(slippage=PowerLawSlippageModel(k_field="k")),
        dict(exit_slippage=PowerLawSlippageModel(volume_field="v")),
    ):
        with pytest.raises(NotImplementedError, match="k_field"):
            run_backtest_vectorized(
                _strategy(
                    _all_in(),
                    engine="vectorized",
                    fill_on="close",
                    exit_on="hold",
                    at="market_close",
                    **kw,
                )
            )
    limited = TargetWeights(
        weights=_all_in(), notional_limits=NotionalLimits(max_signal="room")
    )
    with pytest.raises(NotImplementedError, match="notional_limits"):
        run_backtest_vectorized(
            _strategy(
                portfolio=limited, engine="vectorized", fill_on="close", exit_on="hold"
            )
        )


# --- signal pages -----------------------------------------------------------


def test_the_signal_pages_measure_the_day_and_the_attribution_adds_up(monkeypatch):
    w = pd.DataFrame({"A": 0.7, "B": -0.3}, index=IDX)
    cfg = SignalAnalyticsConfig(
        signals=["w"],
        horizons=[1, 2],
        quantiles=2,
        signal_delay_bars=0,
        forward_return="open_to_close",
    )
    portfolio = TargetWeights(
        weights_signal="w", rebalance_at="market_open", signal_delay_bars=0
    )
    res = _run(
        monkeypatch,
        _strategy(
            portfolio=portfolio,
            signals={"w": Identity("score")},
            factors={"score": FieldFactor(name="score", field="score")},
            analytics=cfg,
        ),
        score=w,
    )
    day, two = CLOSE / OPEN - 1.0, CLOSE.shift(-1) / OPEN - 1.0
    report = res.signal_reports["w"]
    np.testing.assert_allclose(
        report.ls_fwd_ret[1].to_numpy(), (day["A"] - day["B"]).to_numpy(), rtol=1e-9
    )
    np.testing.assert_allclose(
        report.ls_fwd_ret[2].to_numpy()[:-1],
        (two["A"] - two["B"]).to_numpy()[:-1],
        rtol=1e-9,
    )
    by_bucket = res.signal_attribution["w"].contrib_ret_by_q
    np.testing.assert_allclose(
        by_bucket.sum(axis=1).to_numpy(), res.returns.to_numpy(), atol=1e-12
    )
