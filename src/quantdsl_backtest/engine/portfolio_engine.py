# src/quantdsl_backtest/engine/portfolio_engine.py

from __future__ import annotations

from typing import Any, Dict, Optional, cast

import numpy as np
import pandas as pd

from ..dsl.portfolio import (
    Book,
    BottomN,
    EqualWeight,
    LongShortPortfolio,
    MaskSelector,
    NotionalLimits,
    OptimizedWeight,
    SignalWeight,
    TargetWeights,
    TopN,
)
from ..utils.logging import get_logger
from .portfolio_optimizer import optimize_weights

# Key under which the runners expose the loaded close-price panel to the
# portfolio engine, so risk-based weightings can estimate covariance without
# the strategy author having to declare a returns signal.
PRICES_PANEL_KEY = "__prices__"

log = get_logger(__name__)


def compute_target_weights_for_date(
    date: pd.Timestamp,
    portfolio: LongShortPortfolio,
    signals: Dict[str, pd.DataFrame],
    prev_weights: pd.Series,
    collector: Optional[object] = None,
    equity: Optional[float] = None,
) -> pd.Series:
    """
    Compute target weights on a rebalance date, based on the DSL portfolio spec.

    - `signals` should contain at least:
        "rank", "long_candidates", "short_candidates"
      matching our sample strategy.

    - `prev_weights` is a Series indexed by instrument.

    - `equity` is the account's value when the target is formed, in account
      currency. Needed by a portfolio with `notional_limits` only.

    Returns: Series of target weights indexed by instrument.
    """
    # Generic target-weights portfolio: route to its own (much simpler) path.
    # The execution engine calling us is portfolio-agnostic, so this plugs in
    # without any runner changes.
    if isinstance(portfolio, TargetWeights):
        return _compute_target_weights_generic(
            date=date,
            portfolio=portfolio,
            signals=signals,
            prev_weights=prev_weights,
            equity=equity,
        )

    # Use delayed signals. Make this generic by resolving factor/mask names
    # from the portfolio books rather than hardcoding specific keys.
    delay = portfolio.signal_delay_bars

    long_sel = portfolio.long_book.selector
    short_sel = portfolio.short_book.selector if portfolio.short_book is not None else None

    def _get_df_opt(name: Optional[str]) -> Optional[pd.DataFrame]:
        if name is None:
            return None
        return signals.get(name)

    # Resolve rank/score DataFrames per book
    # MaskSelector: the named boolean signal IS both the rank and the mask.
    if isinstance(long_sel, MaskSelector):
        _long_signal_df = _get_df_opt(long_sel.signal_name)
        long_rank_df = _long_signal_df  # 0.0/1.0 or True/False per instrument
        long_mask_df = _long_signal_df  # same DataFrame used as mask
    else:
        _long_rank_try = _get_df_opt(getattr(long_sel, "factor_name", None))
        long_rank_df = (
            _long_rank_try if _long_rank_try is not None else signals.get("rank")
        )
        _long_mask_try = _get_df_opt(getattr(long_sel, "mask_name", None))
        long_mask_df = (
            _long_mask_try
            if _long_mask_try is not None
            else signals.get("long_candidates")
        )

    if short_sel is None:
        short_rank_df = None
        short_mask_df = None
    elif isinstance(short_sel, MaskSelector):
        _short_signal_df = _get_df_opt(short_sel.signal_name)
        short_rank_df = _short_signal_df
        short_mask_df = _short_signal_df
    else:
        _short_rank_try = _get_df_opt(getattr(short_sel, "factor_name", None))
        short_rank_df = (
            _short_rank_try if _short_rank_try is not None else signals.get("rank")
        )
        _short_mask_try = _get_df_opt(getattr(short_sel, "mask_name", None))
        short_mask_df = (
            _short_mask_try
            if _short_mask_try is not None
            else signals.get("short_candidates")
        )

    # Choose a reference index that contains the requested date
    ref_df: Optional[pd.DataFrame] = None
    for df in (long_rank_df, short_rank_df):
        if df is not None and date in df.index:
            ref_df = df
            break
    if ref_df is None:
        # Fallback: try any signal frame containing the date
        for df in signals.values():
            if isinstance(df, pd.DataFrame) and date in df.index:
                ref_df = df
                break

    if ref_df is None:
        # No signal aligned to this date; keep previous weights
        log.debug("No signals available for %s; keeping previous weights.", date)
        return prev_weights.copy()

    all_dates = ref_df.index
    date_pos = all_dates.get_loc(date)
    if isinstance(date_pos, slice):
        date_pos = date_pos.start  # should not happen for unique index

    sig_pos = date_pos - delay
    if sig_pos < 0:
        # Not enough history to generate signals yet; keep previous weights
        return prev_weights.copy()

    sig_date = all_dates[sig_pos]

    # Pull rows for the signal date, with graceful fallbacks
    def _safe_row(
        df_opt: Optional[pd.DataFrame], like: Optional[pd.DataFrame]
    ) -> pd.Series:
        if df_opt is None:
            # Create an all-NaN row matching the 'like' columns if available
            cols = (
                like.columns
                if like is not None
                else (prev_weights.index if prev_weights is not None else [])
            )
            return pd.Series(index=cols, dtype="float64")
        # If date missing in df, return NaNs over its columns
        if sig_date not in df_opt.index:
            return pd.Series(index=df_opt.columns, dtype="float64")
        row = df_opt.loc[sig_date]
        # Ensure Series
        if isinstance(row, pd.DataFrame):
            # Unexpected multi-index/slice; take first row
            row = row.iloc[0]
        return row

    long_rank_row = _safe_row(long_rank_df, short_rank_df)
    short_rank_row = _safe_row(short_rank_df, long_rank_df)

    def _safe_mask_row(
        mask_df_opt: Optional[pd.DataFrame], idx_like: pd.Index
    ) -> pd.Series:
        if mask_df_opt is None:
            return pd.Series(True, index=idx_like, dtype="bool")
        if sig_date not in mask_df_opt.index:
            return pd.Series(True, index=idx_like, dtype="bool")
        m = mask_df_opt.loc[sig_date].astype(bool)
        # Align to idx_like; any missing defaults to False (conservative)
        return m.reindex(idx_like).fillna(False).astype(bool)

    long_mask = _safe_mask_row(long_mask_df, long_rank_row.index)
    short_mask = _safe_mask_row(short_mask_df, short_rank_row.index)

    # Instruments universe comes from any available rank df; fallback to prev_weights index
    instruments: pd.Index
    if long_rank_df is not None:
        instruments = long_rank_df.columns
    elif short_rank_df is not None:
        instruments = short_rank_df.columns
    else:
        instruments = prev_weights.index

    target = pd.Series(0.0, index=instruments, dtype="float64")

    # Optional gating: if there aren't enough valid ranks to populate both books,
    # keep target at zeros (baseline reference behavior in integration tests).
    # With min_names_per_book set, each present book needs that many valid
    # ranks instead of the books' sizes adding up.
    try:
        long_n_req = getattr(portfolio.long_book.selector, "n", 0)
        short_n_req = getattr(portfolio.short_book.selector, "n", 0) if portfolio.short_book is not None else 0
        n_required = int(long_n_req) + int(short_n_req)
    except Exception:
        n_required = 0

    min_per_book = getattr(portfolio, "min_names_per_book", None)
    if min_per_book is not None or n_required > 0:
        valid_long = (
            long_rank_row[long_rank_row.notna()].index
            if long_rank_row is not None
            else pd.Index([])
        )
        valid_short = (
            short_rank_row[short_rank_row.notna()].index
            if short_rank_row is not None
            else pd.Index([])
        )
        # union of symbols with a valid rank in either book
        valid_union = valid_long.union(valid_short)
        if min_per_book is not None:
            thin = int(valid_long.size) < int(min_per_book) or (
                portfolio.short_book is not None and int(valid_short.size) < int(min_per_book)
            )
        else:
            thin = int(valid_union.size) < n_required
        if thin:
            # Not enough valid names to form both books: return zeros after turnover cap
            if portfolio.turnover_limit is not None:
                target = _apply_turnover_limit(
                    prev_weights=prev_weights,
                    target_weights=target,
                    max_fraction=portfolio.turnover_limit.max_fraction,
                )
            return target

    # Select instruments for long and short books using selectors
    long_names = _select_book_names(
        date=sig_date,
        book=portfolio.long_book,
        rank_row=long_rank_row,
        mask=long_mask,
        debugging=portfolio.debugging,
    )
    short_names = (
        _select_book_names(
            date=sig_date,
            book=portfolio.short_book,
            rank_row=short_rank_row,
            mask=short_mask,
            debugging=portfolio.debugging,
        )
        if portfolio.short_book is not None
        else []
    )

    # Diagnostics: mask sparsity and selection sizes (debug level)
    try:
        if portfolio.debugging:
            long_mask_true = (
                int(long_mask.sum()) if isinstance(long_mask, pd.Series) else 0
            )
            short_mask_true = (
                int(short_mask.sum()) if isinstance(short_mask, pd.Series) else 0
            )
            log.debug(
                "[%s] masks: long_true=%d short_true=%d | selected: long=%d short=%d",
                sig_date,
                long_mask_true,
                short_mask_true,
                len(long_names),
                len(short_names),
            )
    except Exception:
        # Best-effort diagnostics; never fail targeting because of logging
        pass

    n_long = len(long_names)
    n_short = len(short_names)

    # Compute long/short gross exposures from leverage + net target
    L = portfolio.target_gross_leverage
    N = portfolio.target_net_exposure
    long_gross = max(0.0, (L + N) / 2.0)
    short_gross = max(0.0, (L - N) / 2.0)

    # Apply weighting scheme for long book
    if n_long > 0 and long_gross > 0.0:
        long_weighting = portfolio.long_book.weighting
        if isinstance(long_weighting, OptimizedWeight):
            w_opt = _optimized_book_weights(
                weighting=long_weighting,
                names=list(long_names),
                sig_date=sig_date,
                signals=signals,
            )
            for name in long_names:
                target[name] = long_gross * float(w_opt.get(name, 0.0))
        elif isinstance(long_weighting, SignalWeight):
            # Signal-proportional weighting
            signal_values = _weighting_values(long_weighting, list(long_names), sig_date, signals)
            signal_sum = signal_values.sum()
            if signal_sum > 0:
                for name in long_names:
                    target[name] = long_gross * (signal_values[name] / signal_sum)
            else:
                # Fallback to equal weight if signal sum is zero
                w_long = long_gross / n_long
                for name in long_names:
                    target[name] = w_long
        else:
            # Equal weight (default)
            w_long = long_gross / n_long
            for name in long_names:
                target[name] = w_long

    # Apply weighting scheme for short book
    if n_short > 0 and short_gross > 0.0 and portfolio.short_book is not None:
        short_weighting = portfolio.short_book.weighting
        if isinstance(short_weighting, OptimizedWeight):
            w_opt = _optimized_book_weights(
                weighting=short_weighting,
                names=list(short_names),
                sig_date=sig_date,
                signals=signals,
            )
            for name in short_names:
                target[name] = -short_gross * float(w_opt.get(name, 0.0))
        elif isinstance(short_weighting, SignalWeight):
            # Signal-proportional weighting
            signal_values = _weighting_values(short_weighting, list(short_names), sig_date, signals)
            signal_sum = signal_values.sum()
            if signal_sum > 0:
                for name in short_names:
                    target[name] = -short_gross * (signal_values[name] / signal_sum)
            else:
                # Fallback to equal weight if signal sum is zero
                w_short = -short_gross / n_short
                for name in short_names:
                    target[name] = w_short
        else:
            # Equal weight (default)
            w_short = -short_gross / n_short
            for name in short_names:
                target[name] = w_short

    # Enforce max abs weight per name
    max_w = portfolio.max_abs_weight_per_name
    if max_w is not None and max_w > 0:
        target = target.clip(lower=-max_w, upper=max_w)

    # Size the formed book by a signal, if the portfolio names one
    if getattr(portfolio, "exposure_signal", None) is not None:
        target = target * _exposure_scale(
            field="exposure_signal",
            name=str(portfolio.exposure_signal),
            bounds=portfolio.exposure_bounds,
            signals=signals,
            sig_date=sig_date,
            instruments=target.index,
        )

    # Size the short side alone by a signal, if the portfolio names one
    if getattr(portfolio, "short_exposure_signal", None) is not None:
        short_scale = _exposure_scale(
            field="short_exposure_signal",
            name=str(portfolio.short_exposure_signal),
            bounds=portfolio.short_exposure_bounds,
            signals=signals,
            sig_date=sig_date,
            instruments=target.index,
        )
        target = target.where(target >= 0.0, target * short_scale)

    # portfolio.sector_neutral is not enforced: the runners log a warning once per run.

    # The largest and smallest position per name in account currency
    if getattr(portfolio, "notional_limits", None) is not None:
        target = _apply_notional_limits(target, cast(NotionalLimits, portfolio.notional_limits), signals, sig_date, equity)

    # Turnover limit: scale towards target if necessary
    if portfolio.turnover_limit is not None:
        target = _apply_turnover_limit(
            prev_weights=prev_weights,
            target_weights=target,
            max_fraction=portfolio.turnover_limit.max_fraction,
        )

    # Record selection trace (opt-in)
    try:
        if collector is not None and hasattr(collector, "record_selection"):
            collector.record_selection(
                dt=date,
                sig_date=sig_date,
                long_names=long_names,
                short_names=short_names,
                long_rank_row=long_rank_row,
                short_rank_row=short_rank_row,
                long_mask=long_mask,
                short_mask=short_mask,
            )
    except Exception:
        # Never fail targeting due to diagnostics
        pass

    return target


def _compute_target_weights_generic(
    date: pd.Timestamp,
    portfolio: TargetWeights,
    signals: Dict[str, pd.DataFrame],
    prev_weights: pd.Series,
    equity: Optional[float] = None,
) -> pd.Series:
    """
    Resolve target weights for a :class:`TargetWeights` portfolio on ``date``.

    The weights come from one of:
      * ``portfolio.weights`` — a precomputed ``[date x instrument]`` DataFrame, or
      * ``portfolio.weights_signal`` — a signal panel of the same shape.

    The delayed row (``date`` shifted back ``signal_delay_bars`` along the source
    matrix's own index) is read, then optional post-processing is applied:
    gross-leverage rescale (of the row, or of each side), exposure signal,
    per-name clip, notional limits, turnover limit. Everything else
    (P&L, costs, financing, execution timing) is handled generically by the
    execution engine, exactly as for the other portfolio types.

    Returns a Series of target weights indexed by instrument. On any miss
    (date not in the matrix, not enough history for the delay, all-NaN row) the
    previous weights are carried forward, matching the L/S engine's behavior.
    """
    delay = int(portfolio.signal_delay_bars)

    wmat: Optional[pd.DataFrame]
    if portfolio.weights is not None:
        wmat = portfolio.weights
    else:
        # __post_init__ guarantees weights_signal is set when weights is None.
        wmat = signals.get(str(portfolio.weights_signal))

    if not isinstance(wmat, pd.DataFrame):
        log.debug(
            "TargetWeights: weights source (%r) unavailable for %s; keeping previous weights.",
            portfolio.weights_signal,
            date,
        )
        return prev_weights.copy()

    all_dates = wmat.index
    if date not in all_dates:
        # No weights aligned to this date; keep previous weights.
        return prev_weights.copy()

    date_pos = all_dates.get_loc(date)
    if isinstance(date_pos, slice):
        date_pos = date_pos.start

    sig_pos = int(date_pos) - delay
    if sig_pos < 0:
        # Not enough history to satisfy the signal delay yet.
        return prev_weights.copy()

    sig_date = all_dates[sig_pos]
    row = wmat.loc[sig_date]
    if isinstance(row, pd.DataFrame):
        row = row.iloc[0]

    # NaNs mean "no target / flat" for that name, not "carry forward".
    target: pd.Series = cast(pd.Series, row).astype("float64").fillna(0.0)

    # Align to the engine's instrument universe (positions/prev_weights index).
    # Names in the matrix that aren't in the universe are dropped; universe names
    # absent from the matrix get a 0.0 (flat) target.
    if prev_weights is not None and len(prev_weights.index) > 0:
        target = target.reindex(prev_weights.index).fillna(0.0)

    # Optional: rescale each row to a fixed gross leverage (abs-sum).
    if portfolio.target_gross_leverage is not None and portfolio.target_net_exposure is None:
        gross = float(target.abs().sum())
        if gross > 0.0:
            target = target * (portfolio.target_gross_leverage / gross)

    # Optional: with a net exposure too, each side is rescaled on its own.
    if portfolio.target_gross_leverage is not None and portfolio.target_net_exposure is not None:
        for sign in (1.0, -1.0):
            held = target * sign > 0.0
            side = float(target[held].abs().sum())
            if side > 0.0:
                want = (portfolio.target_gross_leverage + sign * portfolio.target_net_exposure) / 2.0
                target = target.where(~held, target * (want / side))

    # Optional: size the row by a signal.
    if portfolio.exposure_signal is not None:
        target = target * _exposure_scale(
            field="exposure_signal",
            name=portfolio.exposure_signal,
            bounds=portfolio.exposure_bounds,
            signals=signals,
            sig_date=sig_date,
            instruments=target.index,
        )

    # Optional: clip any single name's absolute weight.
    max_w = portfolio.max_abs_weight_per_name
    if max_w is not None and max_w > 0:
        target = target.clip(lower=-max_w, upper=max_w)

    # Optional: the largest and smallest position per name in account currency.
    if portfolio.notional_limits is not None:
        target = _apply_notional_limits(target, portfolio.notional_limits, signals, sig_date, equity)

    # Optional: turnover limit (reuses the shared helper).
    if portfolio.turnover_limit is not None:
        target = _apply_turnover_limit(
            prev_weights=prev_weights,
            target_weights=target,
            max_fraction=portfolio.turnover_limit.max_fraction,
        )

    if portfolio.debugging:
        log.debug(
            "[%s] TargetWeights: sig_date=%s gross=%.4f net=%.4f nonzero=%d",
            date,
            sig_date,
            float(target.abs().sum()),
            float(target.sum()),
            int((target.abs() > 1e-12).sum()),
        )

    return target


def _exposure_scale(
    field: str,
    name: str,
    bounds: tuple[float, float],
    signals: Dict[str, pd.DataFrame],
    sig_date: pd.Timestamp,
    instruments: pd.Index,
) -> pd.Series:
    """
    The multiplier of each name's target weight on ``sig_date``.

    Reads the row of the signal ``name`` at the signal date, keeps it within
    ``bounds`` and aligns it to ``instruments``. A name without a value, or a
    date the signal does not have, gives zero: a book is not held at a size
    nobody set. ``field`` is the portfolio setting that named the signal
    (``exposure_signal`` or ``short_exposure_signal``), for the error message.

    Raises:
        KeyError: the named signal is not among the strategy's signals.
    """
    panel = signals.get(name)
    if not isinstance(panel, pd.DataFrame):
        raise KeyError(f"{field} {name!r} is not among the strategy's signals")
    if sig_date not in panel.index:
        return pd.Series(0.0, index=instruments, dtype="float64")
    row = panel.loc[sig_date]
    if isinstance(row, pd.DataFrame):
        row = row.iloc[0]
    low, high = (float(b) for b in bounds)
    scale = pd.to_numeric(row, errors="coerce").astype("float64").clip(lower=low, upper=high)
    return scale.reindex(instruments).fillna(0.0)


def _weighting_values(
    weighting: SignalWeight,
    names: list[str],
    sig_date: Any,
    signals: Dict[str, pd.DataFrame],
) -> pd.Series:
    """The values of ``weighting.signal_name`` on the signal date for the selected names; 0 where there is none.

    Raises:
        KeyError: the named signal is not among the strategy's signals.
    """
    panel = signals.get(weighting.signal_name)
    if not isinstance(panel, pd.DataFrame):
        raise KeyError(f"SignalWeight signal_name {weighting.signal_name!r} is not among the strategy's signals")
    if sig_date not in panel.index:
        return pd.Series(0.0, index=names, dtype="float64")
    row = panel.loc[sig_date]
    if isinstance(row, pd.DataFrame):
        row = row.iloc[0]
    return cast(pd.Series, row).reindex(names).fillna(0.0)


def _apply_notional_limits(
    target: pd.Series,
    limits: NotionalLimits,
    signals: Dict[str, pd.DataFrame],
    sig_date: Any,
    equity: Optional[float],
) -> pd.Series:
    """
    Keep every position between ``limits.min_notional`` and the value of ``limits.max_signal``, in account
    currency, and give what that takes away to the other names of the same side (see ``NotionalLimits``).

    Raises:
        KeyError: the named signal is not among the strategy's signals.
        ValueError: the account's equity is not known here (a caller other than the event-driven engine).
    """
    if equity is None or not np.isfinite(equity):
        raise ValueError("notional_limits need the account's equity: use engine='event_driven'")
    panel = signals.get(limits.max_signal)
    if not isinstance(panel, pd.DataFrame):
        raise KeyError(f"notional_limits.max_signal {limits.max_signal!r} is not among the strategy's signals")
    if equity <= 0.0 or sig_date not in panel.index:
        return target * 0.0
    row = panel.loc[sig_date]
    if isinstance(row, pd.DataFrame):
        row = row.iloc[0]
    room = pd.to_numeric(row, errors="coerce").reindex(target.index).fillna(0.0).clip(lower=0.0).to_numpy("float64")
    smallest = float(limits.min_notional)
    money = target.to_numpy("float64") * float(equity)
    if not limits.redistribute:
        money = np.clip(money, -room, room)
        money[np.abs(money) < smallest] = 0.0
        return pd.Series(money / float(equity), index=target.index)

    side_money = {sign: float(np.abs(money[money * sign > 0.0]).sum()) for sign in (1.0, -1.0)}
    money = np.where((room >= smallest) & (room > 0.0), money, 0.0)
    for cut in np.linspace(0.0, smallest, int(limits.steps) + 1):
        for sign, want in side_money.items():
            side = money * sign > 0.0
            if side.any():
                money = np.where(side, money * want / np.abs(money[side]).sum(), money)
        money = np.clip(money, -room, room)
        money = np.where(np.abs(money) < cut, 0.0, money)
    return pd.Series(money / float(equity), index=target.index)


def _optimized_book_weights(
    weighting: OptimizedWeight,
    names: list[str],
    sig_date: pd.Timestamp,
    signals: Dict[str, pd.DataFrame],
) -> pd.Series:
    """
    Risk-based weights (sum = 1) for ``names`` using the trailing return window
    ending at ``sig_date`` (inclusive — ``sig_date`` is already the lagged
    signal date, so no look-ahead is introduced here).

    Returns source, in order of preference:
      1. ``signals[weighting.returns_signal]`` — an explicit returns panel;
      2. ``signals["__prices__"]`` — the close panel the runner injected, → pct_change;
    If neither is present the book degrades to equal weight with a warning.
    """
    n = len(names)
    if n == 0:
        return pd.Series(dtype="float64")
    if n == 1:
        return pd.Series(1.0, index=names)

    rets: Optional[pd.DataFrame] = None
    if weighting.returns_signal is not None:
        panel = signals.get(weighting.returns_signal)
        if isinstance(panel, pd.DataFrame):
            rets = panel
    if rets is None:
        prices = signals.get(PRICES_PANEL_KEY)
        if isinstance(prices, pd.DataFrame):
            rets = prices.pct_change()

    if rets is None:
        log.warning(
            "OptimizedWeight(%s): no returns/price panel available; using equal weight.",
            weighting.method,
        )
        return pd.Series(1.0 / n, index=names)

    cols = [c for c in names if c in rets.columns]
    if not cols:
        return pd.Series(1.0 / n, index=names)

    # Window ends at sig_date (inclusive). If sig_date isn't in the panel, use
    # everything at/before it via searchsorted.
    idx = rets.index
    if sig_date in idx:
        end = idx.get_loc(sig_date)
        if isinstance(end, slice):
            end = end.start
        end = int(end) + 1
    else:
        end = int(idx.searchsorted(sig_date, side="right"))
    start = max(0, end - int(weighting.lookback_bars))
    window = rets.iloc[start:end][cols]

    w = optimize_weights(
        window,
        weighting.method,
        min_weight=weighting.min_weight,
        max_weight=weighting.max_weight,
        min_periods=weighting.min_periods,
        cvar_beta=weighting.cvar_beta,
    )
    w = w.reindex(names).fillna(0.0)
    tot = float(w.sum())
    if tot <= 0:
        return pd.Series(1.0 / n, index=names)
    return w / tot


def _select_book_names(
    date: pd.Timestamp,
    book: Book,
    rank_row: pd.Series,
    mask: pd.Series,
    debugging: bool = False,
) -> list[str]:
    """
    Based on the Book.selector type, choose instrument names at a given date.
    Currently supports TopN and BottomN.
    """
    # Filter out instruments failing mask or with NaN rank
    masked_valid = rank_row[mask & rank_row.notna()]
    unmasked_valid = rank_row[rank_row.notna()]

    # MaskSelector: select all instruments where the mask is True (no ranking needed)
    if isinstance(book.selector, MaskSelector):
        selected = mask[mask.astype(bool)].index.tolist()
        if debugging:
            log.debug(
                "[%s][%s] MaskSelector: %d instruments selected",
                date,
                book.name,
                len(selected),
            )
        return selected

    if isinstance(book.selector, TopN):
        n = book.selector.n
        do_fill = getattr(book.selector, "fill_from_unmasked", True)
        # sort descending by rank (higher = better)
        selected = masked_valid.sort_values(ascending=False).head(n).index.tolist()
        # If mask yields fewer than n, optionally fill the remainder from the unmasked pool
        if do_fill and len(selected) < n:
            remaining = n - len(selected)
            filler = (
                unmasked_valid.drop(index=selected, errors="ignore")
                .sort_values(ascending=False)
                .head(remaining)
                .index.tolist()
            )
            if debugging and len(filler) > 0:
                log.debug(
                    "[%s][%s] TopN filled %d/%d from unmasked pool",
                    date,
                    book.name,
                    len(filler),
                    n,
                )
            selected.extend(filler)
        return selected

    if isinstance(book.selector, BottomN):
        n = book.selector.n
        do_fill = getattr(book.selector, "fill_from_unmasked", True)
        # sort ascending by rank (lower = worse)
        selected = masked_valid.sort_values(ascending=True).head(n).index.tolist()
        # If mask yields fewer than n, optionally fill the remainder from the unmasked pool
        if do_fill and len(selected) < n:
            remaining = n - len(selected)
            filler = (
                unmasked_valid.drop(index=selected, errors="ignore")
                .sort_values(ascending=True)
                .head(remaining)
                .index.tolist()
            )
            if debugging and len(filler) > 0:
                log.debug(
                    "[%s][%s] BottomN filled %d/%d from unmasked pool",
                    date,
                    book.name,
                    len(filler),
                    n,
                )
            selected.extend(filler)
        return selected

    raise TypeError(f"Unsupported selector type in Book: {type(book.selector)}")


def _apply_turnover_limit(
    prev_weights: pd.Series,
    target_weights: pd.Series,
    max_fraction: float,
) -> pd.Series:
    """
    Apply a simple turnover limit:

        turnover = 0.5 * sum(|target - prev|)

    If turnover > max_fraction, scale the move towards target
    by factor = max_fraction / turnover.

    Returns scaled target weights.
    """
    prev = prev_weights.reindex(target_weights.index).fillna(0.0)
    delta = target_weights - prev
    turnover = 0.5 * np.abs(delta).sum()

    if turnover <= max_fraction or turnover == 0:
        return target_weights

    scale = max_fraction / turnover
    log.debug(
        "Turnover %.4f > %.4f, scaling moves by %.4f", turnover, max_fraction, scale
    )
    return prev + delta * scale
