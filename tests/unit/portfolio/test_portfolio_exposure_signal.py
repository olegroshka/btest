"""Sizing a formed long/short book by a signal (``LongShortPortfolio.exposure_signal``)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quantdsl_backtest.dsl.portfolio import (
    Book,
    BottomN,
    EqualWeight,
    LongShortPortfolio,
    TopN,
)
from quantdsl_backtest.engine.portfolio_engine import compute_target_weights_for_date

NAMES = ["A", "B", "C", "D", "E", "F"]
DAYS = pd.date_range("2020-01-01", periods=3, freq="D")


def _signals(exposure: list[list[float]]) -> dict[str, pd.DataFrame]:
    rank = pd.DataFrame(
        [[0.9, 0.8, 0.5, 0.4, 0.2, 0.1]] * len(DAYS), index=DAYS, columns=NAMES
    )
    return {
        "rank": rank,
        "size": pd.DataFrame(exposure, index=DAYS, columns=NAMES, dtype="float64"),
    }


def _portfolio(**kwargs: object) -> LongShortPortfolio:
    return LongShortPortfolio(
        long_book=Book(
            name="long", selector=TopN(factor_name="rank", n=2), weighting=EqualWeight()
        ),
        short_book=Book(
            name="short",
            selector=BottomN(factor_name="rank", n=2),
            weighting=EqualWeight(),
        ),
        rebalance_frequency="1d",
        target_gross_leverage=1.5,
        target_net_exposure=0.5,
        max_abs_weight_per_name=1.0,
        min_names_per_book=2,
        **kwargs,
    )


def test_a_market_wide_value_scales_both_sides_and_keeps_their_ratio() -> None:
    sigs = _signals([[1.0] * 6, [0.4] * 6, [0.0] * 6])
    prev = pd.Series(0.0, index=NAMES)
    plain = compute_target_weights_for_date(DAYS[1], _portfolio(), sigs, prev)
    assert plain[plain > 0].sum() == pytest.approx(1.0)
    assert plain[plain < 0].sum() == pytest.approx(-0.5)
    sized = _portfolio(exposure_signal="size")
    full = compute_target_weights_for_date(DAYS[0], sized, sigs, prev)
    pd.testing.assert_series_equal(full, plain)
    part = compute_target_weights_for_date(DAYS[1], sized, sigs, prev)
    pd.testing.assert_series_equal(part, plain * 0.4)
    assert part["A"] == pytest.approx(0.2) and part["F"] == pytest.approx(-0.1)
    flat = compute_target_weights_for_date(DAYS[2], sized, sigs, prev)
    assert float(flat.abs().sum()) == 0.0


def test_the_value_is_kept_within_its_bounds() -> None:
    sigs = _signals([[2.0] * 6, [-1.0] * 6, [0.1] * 6])
    prev = pd.Series(0.0, index=NAMES)
    sized = _portfolio(exposure_signal="size")
    above = compute_target_weights_for_date(DAYS[0], sized, sigs, prev)
    assert above[above > 0].sum() == pytest.approx(1.0)  # 2.0 is read as 1.0
    below = compute_target_weights_for_date(DAYS[1], sized, sigs, prev)
    assert float(below.abs().sum()) == 0.0  # no side is ever flipped
    levered = _portfolio(exposure_signal="size", exposure_bounds=(0.5, 2.0))
    twice = compute_target_weights_for_date(DAYS[0], levered, sigs, prev)
    assert twice[twice > 0].sum() == pytest.approx(2.0)
    floor = compute_target_weights_for_date(DAYS[2], levered, sigs, prev)
    assert floor[floor > 0].sum() == pytest.approx(0.5)  # 0.1 is read as 0.5


def test_a_per_name_panel_sizes_names_one_by_one_and_a_missing_value_is_no_position() -> (
    None
):
    sigs = _signals(
        [[1.0, 0.5, 1.0, 1.0, np.nan, 0.2], [np.nan] * 6, [1.0] * 6]
    )
    prev = pd.Series(0.0, index=NAMES)
    sized = _portfolio(exposure_signal="size")
    tw = compute_target_weights_for_date(DAYS[0], sized, sigs, prev)
    assert tw["A"] == pytest.approx(0.5) and tw["B"] == pytest.approx(0.25)
    assert tw["E"] == 0.0 and tw["F"] == pytest.approx(-0.05)
    nothing = compute_target_weights_for_date(DAYS[1], sized, sigs, prev)
    assert float(nothing.abs().sum()) == 0.0


def test_the_signal_is_read_on_the_signal_date() -> None:
    sigs = _signals([[0.3] * 6, [1.0] * 6, [1.0] * 6])
    prev = pd.Series(0.0, index=NAMES)
    delayed = _portfolio(exposure_signal="size", signal_delay_bars=1)
    tw = compute_target_weights_for_date(DAYS[1], delayed, sigs, prev)
    assert tw[tw > 0].sum() == pytest.approx(0.3)  # the value of the day before


def test_a_signal_that_does_not_exist_and_bad_bounds_are_refused() -> None:
    sigs = _signals([[1.0] * 6] * 3)
    prev = pd.Series(0.0, index=NAMES)
    with pytest.raises(KeyError, match="exposure_signal"):
        compute_target_weights_for_date(
            DAYS[0], _portfolio(exposure_signal="absent"), sigs, prev
        )
    with pytest.raises(ValueError, match="exposure_bounds"):
        _portfolio(exposure_signal="size", exposure_bounds=(1.0, 0.5))
    with pytest.raises(ValueError, match="exposure_bounds"):
        _portfolio(exposure_signal="size", exposure_bounds=(-0.5, 1.0))


def test_the_short_side_alone_is_sized_and_the_long_side_is_left() -> None:
    sigs = _signals([[1.0] * 6, [0.4] * 6, [0.0] * 6])
    sigs["all"] = pd.DataFrame(0.5, index=DAYS, columns=NAMES)
    prev = pd.Series(0.0, index=NAMES)
    plain = compute_target_weights_for_date(DAYS[1], _portfolio(), sigs, prev)
    short_sized = _portfolio(short_exposure_signal="size")
    full = compute_target_weights_for_date(DAYS[0], short_sized, sigs, prev)
    pd.testing.assert_series_equal(full, plain)
    part = compute_target_weights_for_date(DAYS[1], short_sized, sigs, prev)
    assert part[part > 0].sum() == pytest.approx(1.0)  # the long side is untouched
    assert part[part < 0].sum() == pytest.approx(-0.2)  # 0.5 short, at 0.4 of its size
    none = compute_target_weights_for_date(DAYS[2], short_sized, sigs, prev)
    assert none[none > 0].sum() == pytest.approx(1.0) and float(none[none < 0].sum()) == 0.0
    both = _portfolio(exposure_signal="all", short_exposure_signal="size")
    tw = compute_target_weights_for_date(DAYS[1], both, sigs, prev)
    assert tw[tw > 0].sum() == pytest.approx(0.5)  # the whole book at 0.5
    assert tw[tw < 0].sum() == pytest.approx(-0.1)  # then the short side at 0.4


def test_the_short_sides_signal_is_checked_like_the_books() -> None:
    sigs = _signals([[3.0] * 6] * 3)
    prev = pd.Series(0.0, index=NAMES)
    capped = compute_target_weights_for_date(
        DAYS[0], _portfolio(short_exposure_signal="size"), sigs, prev
    )
    assert capped[capped < 0].sum() == pytest.approx(-0.5)  # 3.0 is read as 1.0
    with pytest.raises(KeyError, match="short_exposure_signal"):
        compute_target_weights_for_date(
            DAYS[0], _portfolio(short_exposure_signal="absent"), sigs, prev
        )
    with pytest.raises(ValueError, match="short_exposure_bounds"):
        _portfolio(short_exposure_signal="size", short_exposure_bounds=(1.0, 0.5))
