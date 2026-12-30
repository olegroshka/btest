"""Add, Subtract, Multiply, Divide, FillNull, CrossSectionDemean and the "std" aggregate."""

import numpy as np
import pandas as pd
import pytest

from quantdsl_backtest.dsl.signals import (
    Add,
    CrossSectionAggregate,
    CrossSectionDemean,
    Divide,
    FillNull,
    Greater,
    Lag,
    MaskFromBoolean,
    Multiply,
    RollingMean,
    Subtract,
)
from quantdsl_backtest.engine.signal_engine import SignalEngine

IDX = pd.date_range("2024-01-01", periods=3)
COLS = ["A", "B", "C", "D", "E"]
X = pd.DataFrame(
    [[1.0, 2.0, 3.0, 4.0, np.nan], [5.0, 5.0, 5.0, 5.0, 5.0], [np.nan] * 5],
    index=IDX,
    columns=COLS,
)
Y = pd.DataFrame([[2.0, 0.0, 4.0, np.nan, 1.0]] * 3, index=IDX, columns=COLS)
G = pd.DataFrame(
    [[1.0, 1.0, 2.0, 2.0, 2.0], [7.0, 7.0, 7.0, 3.0, np.nan], [1.0] * 5],
    index=IDX,
    columns=COLS,
)


def _eval(**nodes):
    return SignalEngine({"x": X, "y": Y, "g": G}, nodes).compute_all()


def test_cell_by_cell_and_missing_where_either_side_is():
    out = _eval(
        a=Add("x", "y"), s=Subtract("x", 1), m=Multiply(2.0, "x"), d=Divide("x", "y")
    )
    assert (
        out["a"].iloc[0].tolist()[:3] == [3.0, 2.0, 7.0]
        and out["a"].iloc[0, 3:].isna().all()
    )
    assert out["s"].iloc[1].tolist() == [4.0] * 5
    assert out["m"].iloc[0].tolist()[:4] == [2.0, 4.0, 6.0, 8.0]
    assert out["d"].iloc[0, 0] == 0.5 and np.isnan(
        out["d"].iloc[0, 1]
    )  # by zero there is no value, not infinity


def test_they_nest_and_take_masks_as_numbers():
    out = _eval(
        big=MaskFromBoolean(Greater("x", 2.5)),
        n=Multiply("big", Subtract(Lag("x", 1), 1.0)),
    )
    assert out["n"].iloc[1].tolist()[:4] == [0.0, 1.0, 2.0, 3.0]


def test_fill_null():
    assert _eval(f=FillNull("x", 1.5))["f"].iloc[2].tolist() == [1.5] * 5
    assert _eval(f=FillNull("x", 1.5))["f"].iloc[0].tolist() == [
        1.0,
        2.0,
        3.0,
        4.0,
        1.5,
    ]


def test_demean_over_the_day():
    out = _eval(d=CrossSectionDemean("x"))["d"]
    assert out.iloc[0].tolist()[:4] == [-1.5, -0.5, 0.5, 1.5] and np.isnan(
        out.iloc[0, 4]
    )
    assert out.iloc[1].tolist() == [0.0] * 5 and out.iloc[2].isna().all()


def test_demean_within_groups():
    out = _eval(d=CrossSectionDemean("x", group="g"))["d"]
    assert out.iloc[0].tolist()[:4] == [-0.5, 0.5, -0.5, 0.5]
    assert out.iloc[1].tolist()[:4] == [0.0] * 4  # D is alone in its group: zero
    assert np.isnan(out.iloc[1, 4])  # no group code, no value


def test_demean_leaves_the_masked_names_out_of_the_mean_too():
    out = _eval(
        m=MaskFromBoolean(Greater("x", 1.5)), d=CrossSectionDemean("x", mask_name="m")
    )["d"]
    assert np.isnan(out.iloc[0, 0]) and out.iloc[0].tolist()[1:4] == [-1.0, 0.0, 1.0]


def test_demean_matches_a_plain_group_by_on_random_data():
    rng = np.random.default_rng(1)
    x = pd.DataFrame(rng.normal(size=(40, 30))).where(
        lambda f: rng.random(f.shape) > 0.2
    )
    g = pd.DataFrame(rng.integers(0, 6, (40, 30)).astype(float)).where(
        lambda f: rng.random(f.shape) > 0.1
    )
    out = SignalEngine(
        {"x": x, "g": g}, {"d": CrossSectionDemean("x", group="g")}
    ).compute_all()["d"]
    for t in range(40):
        want = x.loc[t] - x.loc[t].where(g.loc[t].notna()).groupby(g.loc[t]).transform(
            "mean"
        )
        np.testing.assert_allclose(out.loc[t].to_numpy(), want.to_numpy(), atol=1e-12)


def test_std_is_the_sample_one_and_makes_a_dial_with_the_others():
    out = _eval(
        s=CrossSectionAggregate(source="x", op="std"),
        dial=FillNull(
            Divide("s", Lag(RollingMean("s", window=60, min_periods=1), 1)), 1.0
        ),
    )
    assert out["s"].iloc[0].tolist() == pytest.approx(
        [np.std([1, 2, 3, 4], ddof=1)] * 5
    )
    assert (
        out["dial"].iloc[0].tolist() == [1.0] * 5
        and out["dial"].iloc[1].tolist() == [0.0] * 5
    )
    with pytest.raises(ValueError):
        _eval(s=CrossSectionAggregate(source="x", op="variance"))
