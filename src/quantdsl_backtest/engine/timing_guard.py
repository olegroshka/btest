# src/quantdsl_backtest/engine/timing_guard.py

"""Checks that a book filled at a bar's own open is decided on nothing of that bar."""

from __future__ import annotations

import dataclasses
from typing import Any, Iterator, Mapping, Set

from ..dsl.factors import (
    ExternalFactor,
    FactorNode,
    FieldFactor,
    RatioFactor,
    WinsorizedFactor,
)
from ..dsl.portfolio import LongShortPortfolio, OptimizedWeight, SignalWeight
from ..dsl.signals import Lag, SignalNode, TimeSeries
from ..dsl.strategy import Strategy

#: Fields of a bar that are known only when it trades. Any other data column is the author's: it is taken
#: as known before the open.
BAR_FIELDS = frozenset({"open", "high", "low", "close", "adj_close", "vwap", "volume"})


def fills_at_own_open(strategy: Strategy) -> bool:
    """True when the target formed for a bar is filled at the open of that same bar."""
    policy = getattr(strategy.execution, "order_policy", None)
    return (
        getattr(policy, "fill_on", "close") == "open"
        and getattr(strategy.portfolio, "rebalance_at", "market_close") == "market_open"
    )


def refuse_lookahead_at_open(strategy: Strategy) -> None:
    """Raise when a book filled at a bar's own open is decided on that bar's prices or volume.

    Raises:
        ValueError: a signal the portfolio uses reads the bar it is filled in, without a ``Lag``, or the
            volume limit counts the volume of the whole bar.
    """
    if not fills_at_own_open(strategy):
        return
    limits = getattr(strategy.execution, "volume_limits", None)
    if float(getattr(limits, "max_participation", 1.0)) < 1.0:
        raise ValueError(
            "VolumeParticipation(max_participation < 1) counts the volume of the whole bar, which is not known at "
            "its open. Use NotionalLimits with a signal known by then, and max_participation=1.0."
        )
    if int(strategy.portfolio.signal_delay_bars) >= 1:
        return
    seen: Set[str] = set()
    for expr in _portfolio_reads(strategy.portfolio):
        seen |= _bar_reads(expr, strategy.factors, strategy.signals)
    if seen:
        raise ValueError(
            f"rebalance_at='market_open' with fill_on='open' fills a bar's target at that bar's own open, but the "
            f"portfolio reads {', '.join(sorted(seen))} of the same bar, known only later. Wrap it in Lag(periods=1), "
            f"or set signal_delay_bars=1."
        )


def _portfolio_reads(portfolio: Any) -> Iterator[Any]:
    """Every signal a portfolio takes its targets from."""
    for field_name in ("weights_signal", "exposure_signal", "short_exposure_signal"):
        name = getattr(portfolio, field_name, None)
        if name is not None:
            yield name
    limits = getattr(portfolio, "notional_limits", None)
    if limits is not None:
        yield limits.max_signal
    if not isinstance(portfolio, LongShortPortfolio):
        return
    for book, mask in (
        (portfolio.long_book, "long_candidates"),
        (portfolio.short_book, "short_candidates"),
    ):
        if book is None:
            continue
        for field_name in ("factor_name", "mask_name", "signal_name"):
            name = getattr(book.selector, field_name, None)
            if name is not None:
                yield name
        yield from (
            "rank",
            mask,
        )  # what the engine falls back to when a selector's name is not a signal
        if isinstance(book.weighting, SignalWeight):
            yield book.weighting.signal_name
        if isinstance(book.weighting, OptimizedWeight):
            yield book.weighting.returns_signal or FieldFactor(
                name="the close (OptimizedWeight)", field="close"
            )


def _bar_reads(
    expr: Any, factors: Mapping[str, FactorNode], signals: Mapping[str, SignalNode]
) -> Set[str]:
    """The factors and series of the signal date itself that an expression depends on."""
    if isinstance(expr, str):
        node = factors.get(expr, signals.get(expr))
        return set() if node is None else _bar_reads(node, factors, signals)
    if isinstance(expr, (list, tuple)):
        return set().union(*(_bar_reads(e, factors, signals) for e in expr))
    if isinstance(expr, (WinsorizedFactor, RatioFactor)):
        parts = [
            getattr(expr, f.name) for f in dataclasses.fields(expr) if f.name != "name"
        ]
        return set().union(*(_bar_reads(p, factors, signals) for p in parts))
    if isinstance(expr, ExternalFactor):
        return set()
    if isinstance(expr, FieldFactor):
        return {expr.name} if expr.field.lower() in BAR_FIELDS else set()
    if isinstance(
        expr, FactorNode
    ):  # returns, volatility, ranges: all read the bar's prices
        return {expr.name}
    if isinstance(expr, Lag) and int(expr.periods) >= 1:
        return set()
    if isinstance(expr, TimeSeries):
        return {expr.name or f"the series {expr.source}"}
    if isinstance(expr, SignalNode):
        parts = [
            getattr(expr, f.name)
            for f in dataclasses.fields(expr)
            if f.name not in ("name", "op", "method")
        ]
        return set().union(*(_bar_reads(p, factors, signals) for p in parts))
    return set()
