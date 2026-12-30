# src/quantdsl_backtest/dsl/execution.py

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Optional


# --- Order policy & latency -------------------------------------------------


@dataclass(slots=True)
class OrderPolicy:
    """
    High-level order defaults for the strategy.

    fill_on controls execution timing:
      "close"  — fill at today's close (same bar as signal, default)
      "open"   — fill at next bar's open (signal T close → fill T+1 open)

      Which bar's target is filled there is LongShortPortfolio/TargetWeights.rebalance_at: with
      "market_close" (default) the target formed on bar T is filled at the open of T+1; with
      "market_open" the target formed for bar T is filled at the open of T itself, and signals that read
      bar T's own prices or volume are refused (they are known only later).

    exit_on controls how long a position is held:
      "hold"       — until a later rebalance changes it (default)
      "close"      — everything is closed at the close of the bar it was bought in, so the book is held
                     during the day only: in at the opening auction (MOO), out at the closing auction (MOC).
                     Needs fill_on="open". Event-driven engine only.
      "next_open"  — everything is sold at the NEXT bar's open, so the book is held overnight only and is
                     flat during the day: buy in the closing auction (MOC), sell in the next opening auction
                     (MOO). Needs fill_on="close". Event-driven engine only.
    """

    default_order_type: Literal["MKT", "MOC", "LIMIT"] = "MOC"
    time_in_force: Literal["DAY", "GTC"] = "DAY"
    fill_on: Literal["close", "open"] = "close"
    exit_on: Literal["hold", "next_open", "close"] = "hold"
    # --- Rebalance gates (vectorized, per instrument, checked every rebalance; all default off) ---
    no_trade_band: float = 0.0            # relative: skip unless |target_w - current_w| >= this
    min_trade_notional: float = 0.0       # absolute $: skip orders smaller than this (scalar)
    min_trade_units: Optional[dict] = None  # absolute units: {symbol: min_units} or a scalar; kills crumbs
    # A cash account that cannot borrow (an ISA): sells execute first and buys are shrunk pro rata so cash,
    # after every cost, never goes below zero. Event-driven engine only. Long-only books.
    cash_only: bool = False

    def __post_init__(self) -> None:
        if self.exit_on not in ("hold", "next_open", "close"):
            raise ValueError(f"exit_on must be 'hold', 'next_open' or 'close', got {self.exit_on!r}.")
        if self.exit_on == "next_open" and self.fill_on != "close":
            raise ValueError(
                "exit_on='next_open' sells at the open what was bought at the close: it needs fill_on='close'."
            )
        if self.exit_on == "close" and self.fill_on != "open":
            raise ValueError("exit_on='close' sells at the close what was bought at the open: it needs fill_on='open'.")


@dataclass(slots=True)
class LatencyModel:
    """
    Simple latency model in bars/milliseconds.
    """

    signal_to_order_delay_bars: int = 0
    market_latency_ms: int = 0


# --- Slippage & volume limits ----------------------------------------------


@dataclass(slots=True)
class PowerLawSlippageModel:
    """
    Slippage model: slippage_bps = base_bps + k * (participation ** exponent)

    participation is the order's size over the volume of the bar. ``volume_field`` names a data column to
    use in place of the bar's volume (the usual volume of the auction the order goes to), ``k_field`` a data
    column to use in place of ``k`` (a value per instrument and date: by exchange, by size). Where ``k_field``
    has no value the number ``k`` is used. Event-driven engine only.
    """

    base_bps: float = 1.0
    k: float = 20.0
    exponent: float = 0.5
    use_intraday_vol: bool = False
    k_field: Optional[str] = None
    volume_field: Optional[str] = None


@dataclass(slots=True)
class VolumeParticipation:
    """
    Volume-based participation limits. The engine will ensure that
    order sizes do not exceed a fraction of ADV or volume in the bar.
    """

    max_participation: float = 0.1      # e.g. <= 10% ADV
    mode: Literal["proportional", "clip"] = "proportional"
    min_fill_notional: float = 0.0


@dataclass(slots=True)
class LimitOrderBookModel:
    """
    Placeholder for a more detailed LOB simulation model.
    """

    levels: int = 1
    queue_priority: Literal["fifo", "pro_rata"] = "fifo"
    use_spread: bool = True


# --- Execution wrapper ------------------------------------------------------


@dataclass(slots=True)
class Execution:
    """
    Aggregate execution configuration: order policy, latency,
    slippage, volume limits, and optional LOB model.

    ``exit_slippage`` is the slippage of a forced exit (``OrderPolicy.exit_on``), whose fill is at another
    hour than the entry's; None = the same as ``slippage``.
    """

    order_policy: OrderPolicy
    latency: LatencyModel
    slippage: PowerLawSlippageModel
    volume_limits: VolumeParticipation
    book_model: Optional[LimitOrderBookModel] = None
    exit_slippage: Optional[PowerLawSlippageModel] = None
