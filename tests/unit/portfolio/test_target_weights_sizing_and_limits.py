"""TargetWeights: each side scaled on its own, a row sized by a signal, money limits per name. SignalWeight by any signal."""

import numpy as np
import pandas as pd
import pytest

from quantdsl_backtest.dsl.portfolio import (
    Book,
    BottomN,
    EqualWeight,
    LongShortPortfolio,
    NotionalLimits,
    SignalWeight,
    TargetWeights,
    TopN,
)
from quantdsl_backtest.engine.portfolio_engine import compute_target_weights_for_date

DAY = pd.DatetimeIndex(["2024-01-02"])
NAMES = ["A", "B", "C", "D", "E", "F"]
FLAT = pd.Series(0.0, index=NAMES)


def _row(*values):
    return pd.DataFrame([values], index=DAY, columns=NAMES, dtype="float64")


def _target(portfolio, equity=None, **signals):
    return compute_target_weights_for_date(
        DAY[0], portfolio, signals, FLAT, equity=equity
    )


def _weights(**kw):
    return TargetWeights(weights_signal="w", signal_delay_bars=0, **kw)


W = _row(3.0, 1.0, 0.0, -1.0, -0.5, -0.5)


def test_with_a_net_exposure_each_side_is_scaled_on_its_own():
    out = _target(_weights(target_gross_leverage=1.0, target_net_exposure=0.0), w=W)
    assert out.tolist() == pytest.approx([0.375, 0.125, 0.0, -0.25, -0.125, -0.125])
    tilted = _target(_weights(target_gross_leverage=1.0, target_net_exposure=0.5), w=W)
    assert tilted[tilted > 0].sum() == pytest.approx(0.75) and tilted[
        tilted < 0
    ].sum() == pytest.approx(-0.25)
    whole = _target(
        _weights(target_gross_leverage=1.0), w=W
    )  # without it the row keeps its own net, as before
    assert whole.tolist() == pytest.approx((W.iloc[0] / 6.0).tolist())


def test_a_side_with_no_names_stays_empty():
    out = _target(
        _weights(target_gross_leverage=1.0, target_net_exposure=0.0),
        w=_row(1, 1, 0, 0, 0, 0),
    )
    assert out.tolist() == [0.25, 0.25, 0.0, 0.0, 0.0, 0.0]


def test_bad_settings_are_refused():
    for kw in (
        dict(target_net_exposure=0.0),
        dict(target_gross_leverage=1.0, target_net_exposure=1.5),
        dict(exposure_bounds=(1.0, 0.5)),
    ):
        with pytest.raises(ValueError):
            _weights(**kw)
    for kw in (dict(min_notional=-1.0), dict(steps=0)):
        with pytest.raises(ValueError):
            NotionalLimits(max_signal="room", **kw)


def test_the_row_is_sized_by_a_signal_within_its_bounds():
    p = _weights(
        target_gross_leverage=1.0,
        target_net_exposure=0.0,
        exposure_signal="dial",
        exposure_bounds=(0.25, 2.0),
    )
    for value, gross in ((1.5, 1.5), (9.0, 2.0), (0.0, 0.25)):
        assert _target(p, w=W, dial=_row(*[value] * 6)).abs().sum() == pytest.approx(
            gross
        )
    missing = _target(p, w=W, dial=_row(1.0, np.nan, 1.0, 1.0, 1.0, 1.0))
    assert missing["B"] == 0.0 and missing["A"] == pytest.approx(0.375)
    with pytest.raises(KeyError):
        _target(p, w=W)


def _limited(room, equity=1_000.0, w=W, **kw):
    p = _weights(
        target_gross_leverage=1.0,
        target_net_exposure=0.0,
        notional_limits=NotionalLimits("room", **kw),
    )
    return _target(p, equity=equity, w=w, room=room) * equity


def test_what_a_limit_cuts_goes_to_the_others_of_the_same_side():
    out = _limited(_row(200, 1e9, 1e9, 100, 1e9, 1e9))
    assert out["A"] == pytest.approx(200.0) and out["B"] == pytest.approx(
        300.0, rel=1e-3
    )
    assert out["D"] == pytest.approx(-100.0) and out["E"] == out["F"] == pytest.approx(
        -200.0, rel=1e-3
    )
    left = _limited(_row(200, 1e9, 1e9, 100, 1e9, 1e9), redistribute=False)
    assert left.tolist() == pytest.approx([200.0, 125.0, 0.0, -100.0, -125.0, -125.0])


def test_a_side_with_every_name_full_holds_less():
    out = _limited(_row(100, 50, 0, 1e9, 1e9, 1e9))
    assert out[out > 0].sum() == pytest.approx(150.0) and out[
        out < 0
    ].sum() == pytest.approx(-500.0)


def test_no_position_under_the_smallest_order_and_none_without_room():
    out = _limited(_row(1e9, 1e9, 1e9, 1e9, 1e9, np.nan), min_notional=150.0)
    assert out["B"] == 0.0 and out["A"] == pytest.approx(
        500.0
    )  # 125 is too small, its money goes to A
    assert (
        out["F"] == 0.0
        and out["D"] == pytest.approx(-1000 / 3)
        and out["E"] == pytest.approx(-500 / 3)
    )
    room_too_small = _limited(_row(1e9, 129, 1e9, 1e9, 1e9, 1e9), min_notional=130.0)
    assert room_too_small["B"] == 0.0


def test_random_books_keep_every_limit():
    rng = np.random.default_rng(5)
    for _ in range(200):
        w, room = _row(*rng.normal(size=6)), rng.uniform(0, 400, 6)
        out = _limited(_row(*room), w=w, min_notional=50.0)
        size = out.abs()
        assert (size <= room + 1e-9).all()
        assert ((size == 0) | (size >= 50.0 - 1e-9)).all()
        assert (out * w.iloc[0] >= 0).all()  # nobody changes side
        assert (
            out[out > 0].sum() <= 500.0 + 1e-6 and -out[out < 0].sum() <= 500.0 + 1e-6
        )


def test_the_limits_need_the_account_and_a_known_signal():
    with pytest.raises(ValueError, match="event_driven"):
        _limited(_row(*[1.0] * 6), equity=None or float("nan"))
    p = _weights(notional_limits=NotionalLimits("nowhere"))
    with pytest.raises(KeyError, match="nowhere"):
        _target(p, equity=1_000.0, w=W)
    assert _limited(_row(*[1e9] * 6), equity=-5.0).abs().sum() == 0.0


def _books(weighting_long, weighting_short, **kw):
    return LongShortPortfolio(
        long_book=Book("long", TopN("rank", 2), weighting_long),
        short_book=Book("short", BottomN("rank", 2), weighting_short),
        rebalance_frequency="1d",
        target_gross_leverage=2.0,
        max_abs_weight_per_name=1.0,
        **kw,
    )


RANK = _row(0.9, 0.8, 0.5, 0.4, 0.2, 0.1)


def test_signal_weight_uses_the_signal_it_names():
    size = _row(1.0, 9.0, 0.0, 0.0, 1.0, 3.0)
    out = _target(
        _books(SignalWeight("size"), SignalWeight("size")), rank=RANK, size=size
    )
    assert out.tolist() == pytest.approx([0.1, 0.9, 0.0, 0.0, -0.25, -0.75])
    same = _target(
        _books(SignalWeight("rank"), SignalWeight("rank")), rank=RANK, size=size
    )
    assert same.tolist() == pytest.approx([9 / 17, 8 / 17, 0.0, 0.0, -2 / 3, -1 / 3])


def test_signal_weight_with_an_unknown_signal_is_refused():
    with pytest.raises(KeyError, match="nowhere"):
        _target(_books(SignalWeight("nowhere"), EqualWeight()), rank=RANK)


def test_limits_work_on_a_long_short_book_too():
    p = _books(EqualWeight(), EqualWeight(), notional_limits=NotionalLimits("room"))
    out = (
        _target(p, equity=1_000.0, rank=RANK, room=_row(300, 1e9, 1e9, 1e9, 1e9, 1e9))
        * 1_000.0
    )
    assert out["A"] == pytest.approx(300.0) and out["B"] == pytest.approx(
        700.0, rel=1e-2
    )
    assert out["E"] == out["F"] == pytest.approx(-500.0)
