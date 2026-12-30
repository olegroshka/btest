# src/quantdsl_backtest/engine/vectorized_engine.py

from __future__ import annotations

from typing import Any, Dict, Optional
import os
import time

import numpy as np
import pandas as pd
import vectorbt as vbt

from ..dsl.strategy import Strategy
from ..dsl.costs import Commission
from ..dsl.execution import Execution
from ..models.slippage import build_slippage_model
from ..models.costs import build_cost_model
from ..models.latency import build_latency_model, apply_latency_to_weights
from .data_loader import load_data_for_strategy
from .factor_engine import FactorEngine
from .signal_engine import SignalEngine
from .portfolio_engine import PRICES_PANEL_KEY, compute_target_weights_for_date
from .results import BacktestResult
from .accounting import compute_basic_metrics
from ..utils.logging import get_logger
from .analytics.selection_trace import SelectionTraceCollector
from .analytics.types import (
    SignalAnalyticsConfig,
    SelectionTrace,
)
from .backtest_runner import (
    build_reporting_pipeline,
    ReportingContext,
    compute_signal_analytics_and_attribution,
)
from pathlib import Path
from .metrics_advanced import compute_advanced_metrics_from_result


log = get_logger(__name__)


def _refuse_path_dependent_costs(strategy: Strategy) -> None:
    """Per-order minimums, a monthly account fee and a cash-only gate depend on the path of each order and of
    cash; a fees fraction cannot express them. Refuse rather than silently undercharge."""
    costs = strategy.costs
    taxes = getattr(costs, "tax", None) if costs is not None else None
    taxes = list(taxes) if isinstance(taxes, (list, tuple)) else ([] if taxes is None else [taxes])
    _commission = getattr(costs, "commission", None)
    if (
        float(getattr(_commission, "min_per_order", 0.0) or 0.0) > 0.0
        or getattr(_commission, "max_fraction_of_notional", None) is not None
        or getattr(_commission, "share_price_field_close", None)
        or getattr(_commission, "share_price_field_open", None)
        or any(float(getattr(t, "min_per_trade", 0.0) or 0.0) > 0.0 for t in taxes)
        or float(getattr(getattr(costs, "fees", None), "min_monthly_fee", 0.0) or 0.0) > 0.0
        or bool(getattr(getattr(strategy.execution, "order_policy", None), "cash_only", False))
    ):
        raise NotImplementedError(
            "min_per_order, max_fraction_of_notional, share_price_field_*, min_per_trade, min_monthly_fee "
            "and cash_only need engine='event_driven'."
        )
    policy = getattr(strategy.execution, "order_policy", None)
    exit_on = getattr(policy, "exit_on", "hold")
    if exit_on != "hold":
        # Two fills a bar at two prices (one at the open, one at the close): one weights-times-returns
        # product cannot express it.
        raise NotImplementedError(f"exit_on={exit_on!r} needs engine='event_driven'.")
    if getattr(policy, "fill_on", "close") == "open":
        # This engine fills at the bar's close whatever is asked for: a target formed at a close would be
        # filled at that same close under the name of the next open.
        raise NotImplementedError("fill_on='open' needs engine='event_driven'.")
    if getattr(strategy.portfolio, "notional_limits", None) is not None:
        raise NotImplementedError("notional_limits need engine='event_driven'.")
    for slippage in (strategy.execution.slippage, getattr(strategy.execution, "exit_slippage", None)):
        if getattr(slippage, "k_field", None) or getattr(slippage, "volume_field", None):
            raise NotImplementedError("PowerLawSlippageModel k_field and volume_field need engine='event_driven'.")


def run_backtest_vectorized(strategy: Strategy) -> BacktestResult:
    """
    Vectorized backtest implementation backed by vectorbt.

    Pipeline:
      1) Load data via adapters
      2) Compute factors & signals via DSL engines
      3) Build daily target weight matrix (only on rebalance dates)
      4) Call vectorbt.Portfolio.from_orders with size_type='targetpercent'
      5) Convert vectorbt.Portfolio into BacktestResult
    """
    _refuse_path_dependent_costs(strategy)
    if getattr(strategy.backtest, "trade_start", None) is not None:
        raise NotImplementedError("trade_start needs engine='event_driven'.")

    # ------------------------------------------------------------------ #
    # 1. Load data
    # ------------------------------------------------------------------ #
    md, prices, volumes = load_data_for_strategy(strategy)
    dates = prices.index
    instruments = prices.columns

    log.info(
        "Vectorized backtest: %s, %d instruments, %d bars",
        strategy.name,
        len(instruments),
        len(dates),
    )

    # ------------------------------------------------------------------ #
    # 2. Compute factors & signals using existing engines
    # ------------------------------------------------------------------ #
    ppy = float(getattr(strategy.backtest, "periods_per_year", 252.0) or 252.0)
    if getattr(strategy.costs, "funding", None) is not None:
        raise NotImplementedError("costs.funding (perp funding) is only modelled by the event_driven engine")
    factor_engine = FactorEngine(md, prices, periods_per_year=ppy)
    factor_panels = factor_engine.compute_all(strategy.factors)

    signal_engine = SignalEngine(factor_panels, strategy.signals, index=prices.index, columns=prices.columns)
    signal_panels = signal_engine.compute_all()
    # Expose the close panel to the portfolio engine (OptimizedWeight needs a
    # returns history). Reserved key; a user signal of the same name wins.
    signal_panels.setdefault(PRICES_PANEL_KEY, prices)

    # ------------------------------------------------------------------ #
    # 3. Build target weights panel [time x instrument]
    # ------------------------------------------------------------------ #
    weights = pd.DataFrame(
        np.nan,
        index=dates,
        columns=instruments,
        dtype="float64",
    )
    prev_weights = pd.Series(0.0, index=instruments, dtype="float64")

    sel_collector = SelectionTraceCollector()
    for i, dt in enumerate(dates):
        if _is_rebalance_date_vectorized(i, dates, strategy):
            target = compute_target_weights_for_date(
                date=dt,
                portfolio=strategy.portfolio,
                signals=signal_panels,
                prev_weights=prev_weights,
                collector=sel_collector,
            )
            # Ensure instruments alignment
            target = target.reindex(instruments).fillna(0.0)
            weights.loc[dt] = target
            prev_weights = target

    # ------------------------------------------------------------------ #
    # 3.5 Apply latency model (weights shift)
    # ------------------------------------------------------------------ #
    try:
        latency_cfg = getattr(strategy.execution, "latency", None)
        latency = build_latency_model(latency_cfg)
        weights = apply_latency_to_weights(weights, latency)
    except Exception as exc:
        log.warning("Vectorized engine: failed to apply latency model: %s", exc)

    # ------------------------------------------------------------------ #
    # 4. Build vectorbt portfolio (potentially two-pass for costs)
    # ------------------------------------------------------------------ #
    init_cash = float(strategy.backtest.cash_initial)
    freq = strategy.data.frequency or "1D"

    # Engine options (flags) with sane defaults. Can be overridden via
    # BacktestConfig.extra["vectorized_engine"] or environment variables.
    eng_opts = _resolve_engine_options(getattr(strategy.backtest, "extra", {}))

    # Decide whether we need a two-pass run to emulate per-share commission
    # and power-law slippage using actual order sizes.
    commission = strategy.costs.commission if strategy.costs is not None else None
    exec_cfg = strategy.execution
    sl_cfg = exec_cfg.slippage if exec_cfg is not None else None

    # If execution contains volume participation limits (< 100%), vectorbt's
    # targetpercent sizing cannot enforce them. For parity with the event-driven
    # engine (and to satisfy engine-consistency tests), fall back to the
    # event-driven implementation when such constraints are present.
    try:
        vp = exec_cfg.volume_limits if exec_cfg is not None else None
        max_participation = getattr(vp, "max_participation", None)
        if max_participation is not None and float(max_participation) < 1.0:
            log.info(
                "Vectorized engine: volume participation < 100%% detected (%.2f). "
                "Falling back to event-driven engine for parity.",
                float(max_participation),
            )
            from .backtest_runner import _run_backtest_event_driven

            return _run_backtest_event_driven(strategy)
    except Exception as exc:
        log.warning("Vectorized engine: failed to inspect volume limits, continuing with vectorized path: %s", exc)

    need_per_share = bool(
        commission is not None and getattr(commission, "type", None) == "per_share" and float(getattr(commission, "amount", 0.0)) != 0.0
    )
    need_power_law = bool(
        sl_cfg is not None and (
            float(getattr(sl_cfg, "k", 0.0)) != 0.0 or float(getattr(sl_cfg, "base_bps", 0.0)) != 0.0
        )
    )

    if (need_per_share or need_power_law) and eng_opts["approx_single_pass"]:
        # Optional approximate single-pass path: estimate quantities from weights and
        # constant equity approximation (init_cash). This is faster but less exact.
        log.info("Vectorized engine: using approximate single-pass friction model")
        fees_df, slippage_df = _approximate_cost_matrices(
            prices=prices,
            volumes=volumes,
            weights=weights,
            init_cash=init_cash,
            commission=commission,
            slippage_model=sl_cfg,
        )
        pf = vbt.Portfolio.from_orders(
            close=prices,
            size=weights,
            size_type="targetpercent",
            init_cash=init_cash,
            fees=fees_df if fees_df is not None else 0.0,
            slippage=slippage_df if slippage_df is not None else 0.0,
            cash_sharing=True,
            call_seq="auto",
            freq=freq,
        )
    elif need_per_share or need_power_law:
        t0 = time.perf_counter() if eng_opts["timing"] else None
        # Pass 1: build portfolio with zero costs to get actual order sizes
        pf0 = vbt.Portfolio.from_orders(
            close=prices,
            size=weights,
            size_type="targetpercent",
            init_cash=init_cash,
            fees=0.0,
            slippage=0.0,
            cash_sharing=True,
            call_seq="auto",
            freq=freq,
        )
        t1 = time.perf_counter() if eng_opts["timing"] else None

        # Extract orders and build per-bar cost matrices
        try:
            # Optional cache for pass-1 orders
            orders_rec = None
            if eng_opts["enable_caching"]:
                key = _make_orders_cache_key(weights, prices, init_cash)
                cached = _pass1_orders_cache.get(key)
                if cached is not None:
                    orders_rec = cached
                    log.info("Vectorized engine: Pass-1 orders cache hit")
            if orders_rec is None:
                orders_rec = pf0.orders.records_readable
                if eng_opts["enable_caching"]:
                    _pass1_orders_cache[key] = orders_rec
        except Exception as exc:
            log.warning("Vectorized engine: unable to access orders for cost computation, falling back to constant costs: %s", exc)
            fees = _commission_to_vbt_fees(commission)
            slippage = _slippage_to_vbt_frac(exec_cfg)
            pf = vbt.Portfolio.from_orders(
                close=prices,
                size=weights,
                size_type="targetpercent",
                init_cash=init_cash,
                fees=fees,
                slippage=slippage,
                cash_sharing=True,
                call_seq="auto",
                freq=freq,
            )
        else:
            # Build per-bar cost DataFrames aligned to prices index/columns
            fees_df, slippage_df = _build_cost_matrices_from_orders(
                prices=prices,
                volumes=volumes,
                orders_df=orders_rec,
                commission=commission,
                slippage_model=sl_cfg,
                sparse=eng_opts["sparse_cost_mats"],
                numpy_fast=eng_opts["numpy_fast_path"],
            )
            t2 = time.perf_counter() if eng_opts["timing"] else None

            pf = vbt.Portfolio.from_orders(
                close=prices,
                size=weights,
                size_type="targetpercent",
                init_cash=init_cash,
                fees=fees_df if fees_df is not None else 0.0,
                slippage=slippage_df if slippage_df is not None else 0.0,
                cash_sharing=True,
                call_seq="auto",
                freq=freq,
            )
            if eng_opts["timing"]:
                t3 = time.perf_counter()
                log.info(
                    "Vectorized engine timing: pass1=%.3fs cost_build=%.3fs pass2=%.3fs",
                    (t1 - t0) if (t0 is not None and t1 is not None) else float('nan'),
                    (t2 - t1) if (t1 is not None and t2 is not None) else float('nan'),
                    (t3 - t2) if (t2 is not None) else float('nan'),
                )
    else:
        # Simple single-pass: map constant fees/slippage
        fees = _commission_to_vbt_fees(commission)
        slippage = _slippage_to_vbt_frac(exec_cfg)
        pf = vbt.Portfolio.from_orders(
            close=prices,
            size=weights,
            size_type="targetpercent",  # TargetPercent sizing (per asset)
            init_cash=init_cash,
            fees=fees,
            slippage=slippage,
            cash_sharing=True,
            call_seq="auto",            # sell before buy within a bar
            freq=freq,
        )

    # ------------------------------------------------------------------ #
    # 5. Extract time series & build BacktestResult
    # ------------------------------------------------------------------ #
    # Core portfolio state
    equity = pf.value()
    returns = pf.returns()
    cash = pf.cash()

    # Unified path: extract positions first, compute weights from positions and equity
    def _align_panel(df_like: pd.DataFrame) -> pd.DataFrame:
        """Align any DataFrame-like panel to (dates x instruments) without dropping data.
        If shapes match, force labels to exactly match our prices panel; else reindex.
        """
        if not isinstance(df_like, pd.DataFrame):
            df_like = pd.DataFrame(df_like)
        df = df_like.copy()
        # If df already has the same shape, set labels directly to avoid data loss
        if df.shape == (len(dates), len(instruments)):
            df.index = dates
            df.columns = instruments
            return df.astype("float64")
        # Try vectorbt wrapper metadata if present
        try:
            wrap = getattr(pf, "wrapper", None)
            if wrap is not None:
                idx = getattr(wrap, "index", None)
                cols = getattr(wrap, "columns", None)
                if idx is not None and len(idx) == df.shape[0]:
                    df.index = pd.Index(idx)
                if cols is not None and len(cols) == df.shape[1]:
                    df.columns = pd.Index(cols)
        except Exception:
            pass
        # Final alignment with reindex
        return df.reindex(index=dates, columns=instruments).astype("float64").fillna(0.0)

    # 1) Try direct shares accessor
    positions = None
    try:
        shares_obj = pf.shares()
        if hasattr(shares_obj, "to_pandas"):
            positions = _align_panel(shares_obj.to_pandas())
        else:
            positions = _align_panel(pd.DataFrame(shares_obj))
    except Exception:
        positions = None

    # 2) If not available, reconstruct from orders
    if positions is None:
        try:
            orders = getattr(pf, "orders", None)
            if orders is not None:
                rec = orders.records_readable
                df = rec.copy()
                col_map = {i: inst for i, inst in enumerate(instruments)}
                ts_col = "Timestamp" if "Timestamp" in df.columns else ("timestamp" if "timestamp" in df.columns else None)
                size_col = "Size" if "Size" in df.columns else ("size" if "size" in df.columns else None)
                col_col = "Column" if "Column" in df.columns else ("column" if "column" in df.columns else None)
                if ts_col is not None and size_col is not None and col_col is not None:
                    df["instrument"] = df[col_col].map(col_map)
                    ts = pd.to_datetime(df[ts_col])
                    if getattr(dates, "tz", None) is not None:
                        if getattr(ts.dt, "tz", None) is not None:
                            ts = ts.dt.tz_convert(dates.tz)
                        else:
                            ts = ts.dt.tz_localize(dates.tz)
                    else:
                        if getattr(ts.dt, "tz", None) is not None:
                            ts = ts.dt.tz_localize(None)
                    df[ts_col] = ts
                    order_sizes = df.groupby([ts_col, "instrument"], as_index=False)[size_col].sum()
                    pivot = order_sizes.pivot(index=ts_col, columns="instrument", values=size_col)
                    pivot = pivot.reindex(dates).fillna(0.0)
                    positions = pivot.cumsum().astype("float64")
                    positions = _align_panel(positions)
        except Exception:
            positions = None

    # 3) Try positions accessor variants
    if positions is None:
        try:
            pos_acc = getattr(pf, "positions", None)
            if pos_acc is not None:
                for attr in ("shares", "position", "quantity", "size"):
                    if hasattr(pos_acc, attr):
                        candidate = getattr(pos_acc, attr)
                        if hasattr(candidate, "to_pandas"):
                            positions = _align_panel(candidate.to_pandas())
                        else:
                            positions = _align_panel(pd.DataFrame(candidate))
                        break
                if positions is None and hasattr(pos_acc, "to_pandas"):
                    positions = _align_panel(pos_acc.to_pandas())
        except Exception:
            positions = None

    # 4) Last resort: zeros
    if positions is None:
        positions = pd.DataFrame(0.0, index=dates, columns=instruments, dtype="float64")

    # Align core series
    equity = equity.reindex(dates).astype("float64")
    returns = returns.reindex(dates).fillna(0.0).astype("float64")
    cash = cash.reindex(dates).astype("float64")

    # Compute exposures from positions
    positions = _align_panel(positions)
    notional = positions * prices
    long_exposure = notional.clip(lower=0.0).sum(axis=1)
    short_exposure = notional.clip(upper=0.0).sum(axis=1)
    gross_exposure = long_exposure + np.abs(short_exposure)
    net_exposure = long_exposure + short_exposure
    leverage = (gross_exposure / equity.replace(0.0, np.nan)).fillna(0.0)

    # Planned target weights (forward-filled across non-rebalance days)
    planned_weights = (
        weights.copy()
        .ffill()
        .fillna(0.0)
        .reindex(index=dates, columns=instruments)
        .astype("float64")
    )

    # Weights from notional over equity (actual realized weights)
    eq_nonzero = equity.replace(0.0, np.nan)
    weights_full = (
        notional.div(eq_nonzero, axis=0)
        .replace([np.inf, -np.inf], 0.0)
        .fillna(0.0)
        .astype("float64")
    )

    # Safety fallback: if realized weights are degenerate (all zeros or never change),
    # use planned target weights to compute turnover metrics. This preserves
    # consistency with event-driven engine under perfect execution.
    try:
        degenerate = bool(weights_full.abs().sum().sum() == 0.0)
        if not degenerate:
            # check if there is any change over time
            total_change = float(weights_full.diff().abs().sum().sum())
            degenerate = total_change <= 0.0
        if degenerate:
            weights_full = planned_weights
    except Exception:
        weights_full = planned_weights

    # Trades: map vectorbt order records -> our "trades" DataFrame
    trades_df = _orders_to_trades_df(pf, instruments)

    # ------------------------------------------------------------------ #
    # 6. Apply carry costs (borrow/financing) and management fees to align
    #    with event-driven engine semantics. We adjust equity/returns/cash
    #    post vectorbt simulation to include these daily effects.
    # ------------------------------------------------------------------ #
    try:
        borrow_cfg = strategy.costs.borrow if strategy.costs is not None else None
        fin_cfg = strategy.costs.financing if strategy.costs is not None else None
        fees_cfg = strategy.costs.fees if strategy.costs is not None else None

        from .accounting import has_per_instrument_borrow_rates, resolve_borrow_rates

        has_carry_or_fees = (
            (borrow_cfg is not None and float(getattr(borrow_cfg, "default_annual_rate", 0.0)) != 0.0)
            or (borrow_cfg is not None and has_per_instrument_borrow_rates(borrow_cfg))
            or (fin_cfg is not None and float(getattr(fin_cfg, "spread_bps", 0.0)) != 0.0)
            or (fees_cfg is not None and float(getattr(fees_cfg, "nav_fee_annual", 0.0)) != 0.0)
        )

        if has_carry_or_fees:
            # Prepare series for adjustments
            prev_cash_series = cash.shift(1).fillna(init_cash)
            # Use previous positions and current prices, similar to event-driven loop
            prev_positions_df = positions.shift(1).fillna(0.0)
            price_df = prices

            # Parameters
            dt = 1.0 / ppy
            borrow_rate = float(getattr(borrow_cfg, "default_annual_rate", 0.0)) if borrow_cfg is not None else 0.0
            fin_rate = (float(getattr(fin_cfg, "spread_bps", 0.0)) / 1e4) if fin_cfg is not None else 0.0
            nav_fee_annual = float(getattr(fees_cfg, "nav_fee_annual", 0.0)) if fees_cfg is not None else 0.0
            nav_fee_daily = nav_fee_annual * dt

            # Compute daily deltas
            short_by_name = -prev_positions_df.clip(upper=0.0) * price_df
            short_notional = short_by_name.sum(axis=1)
            equity_before = prev_cash_series + (prev_positions_df * price_df).sum(axis=1)

            if borrow_cfg is not None and has_per_instrument_borrow_rates(borrow_cfg):
                rates = resolve_borrow_rates(borrow_cfg, short_by_name.columns)
                borrow_cost = short_by_name.fillna(0.0).mul(rates, axis=1).sum(axis=1) * dt
            else:
                borrow_cost = short_notional * borrow_rate * dt
            financing_pnl = prev_cash_series * fin_rate * dt
            nav_fee_amt = equity_before * nav_fee_daily

            daily_delta = (-borrow_cost + financing_pnl - nav_fee_amt).astype("float64")
            adj_cumsum = daily_delta.cumsum().fillna(0.0)

            # Adjust equity, cash, returns, and weights to reflect carry/fees
            equity_adj = (equity.astype("float64") + adj_cumsum).astype("float64")
            cash_adj = (cash.astype("float64") + adj_cumsum).astype("float64")
            returns_adj = equity_adj.pct_change().replace([np.inf, -np.inf], np.nan).fillna(0.0).astype("float64")

            # Recompute weights using adjusted equity
            eq_nonzero_adj = equity_adj.replace(0.0, np.nan)
            weights_full = (notional.div(eq_nonzero_adj, axis=0)).replace([np.inf, -np.inf], 0.0).fillna(0.0)

            # Overwrite series with adjusted ones
            equity = equity_adj
            cash = cash_adj
            returns = returns_adj
    except Exception as exc:
        log.warning("Vectorized engine: failed to apply carry/fees adjustments, proceeding with raw vectorbt outputs: %s", exc)

    # Metrics – reuse the same accounting logic for consistency
    metrics = compute_basic_metrics(
        returns=returns,
        equity=equity,
        weights=weights_full,
        periods_per_year=ppy,
    )

    result = BacktestResult(
        equity=equity,
        returns=returns,
        cash=cash,
        gross_exposure=gross_exposure,
        net_exposure=net_exposure,
        long_exposure=long_exposure,
        short_exposure=short_exposure,
        leverage=leverage,
        positions=positions,
        weights=weights_full,
        trades=trades_df,
        metrics=metrics,
        start_date=dates[0],
        end_date=dates[-1],
        benchmark=None,
        metadata={
            "strategy_name": strategy.name,
            "data_source": strategy.data.source,
            "engine": "vectorized",
            "vectorbt_version": getattr(vbt, "__version__", "unknown"),
        },
    )

    # Add advanced PM-style metrics (best-effort; should never crash the run)
    try:
        result.metrics.update(compute_advanced_metrics_from_result(result))
    except Exception as exc:
        log.warning("Vectorized engine: advanced metrics computation failed: %s", exc)

    # Optional analytics & attribution (same logic as event-driven)
    try:
        # Prefer configuration under Reporting; then deprecated BacktestConfig field; then legacy extra dict
        cfg_raw = None
        try:
            rep = getattr(strategy.backtest, "reporting", None)
            if rep is not None:
                cfg_raw = getattr(rep, "signal_analytics", None)
        except Exception:
            cfg_raw = None
        if cfg_raw is None:
            cfg_raw = getattr(strategy.backtest, "signal_analytics", None)
        if cfg_raw is None:
            extra = getattr(strategy.backtest, "extra", {}) or {}
            cfg_raw = extra.get("signal_analytics")
        if cfg_raw is not None:
            if isinstance(cfg_raw, SignalAnalyticsConfig):
                cfg = cfg_raw
            elif isinstance(cfg_raw, dict):
                cfg = SignalAnalyticsConfig(**cfg_raw)
            else:
                raise TypeError("signal_analytics must be dict or SignalAnalyticsConfig")

            # Enforce engine’s actual delay
            try:
                cfg.signal_delay_bars = int(strategy.portfolio.signal_delay_bars)
            except Exception:
                pass

            reports, attribs = compute_signal_analytics_and_attribution(
                prices=prices,
                signal_panels=signal_panels,
                realized_weights=weights_full,
                trades=trades_df,
                cfg=cfg,
                equity=result.equity,
            )

            result.signal_reports = reports
            result.signal_attribution = attribs
            result.selection_trace = SelectionTrace(sel_collector.finalize()) if len(sel_collector.rows) > 0 else None
    except Exception as exc:
        log.warning("Vectorized engine: signal analytics generation failed: %s", exc)

    # Reporting (render pipeline)
    pipeline = build_reporting_pipeline(strategy)
    out_dir: Path | None
    try:
        rep_cfg = getattr(strategy.backtest, "reporting", None)
        out_cfg = getattr(rep_cfg, "output_dir", None) if rep_cfg is not None else None
        out_dir = Path(out_cfg) if out_cfg else (Path("outputs") / (strategy.name or "run"))
    except Exception:
        out_dir = Path("outputs") / (strategy.name or "run")
    pipeline.render_all(result, ReportingContext(strategy=strategy, output_dir=out_dir))

    return result


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


def _is_rebalance_date_vectorized(
    idx: int,
    dates: pd.DatetimeIndex,
    strategy: Strategy,
) -> bool:
    """
    Rebalance schedule for the vectorized engine.

    '1d' - every bar
    '1w' - first bar of each calendar week
    '1m' - first bar of each calendar month
    """
    freq = strategy.portfolio.rebalance_frequency
    if freq == "1d":
        return True
    if idx == 0:
        return True
    if freq == "1w":
        return dates[idx].isocalendar().week != dates[idx - 1].isocalendar().week
    if freq == "1m":
        return dates[idx].month != dates[idx - 1].month
    return True


def _commission_to_vbt_fees(commission: Commission) -> float:
    """
    Map our commission model to vectorbt's `fees` argument
    (fraction of traded notional).

    Currently:
      - 'bps_notional' -> amount / 1e4 (applied per order)
      - 'per_share'    -> handled via two-pass order-based cost matrices elsewhere; returns 0 here
    """
    from ..models.costs import build_cost_model

    if commission is None:
        return 0.0
    cm = build_cost_model(commission)
    return float(cm.vbt_single_pass_fees_frac())


def _slippage_to_vbt_frac(execution: Execution) -> float:
    """
    Map our (potentially non-linear) slippage model to vectorbt's
    constant `slippage` argument (fraction of price).

    For simple single-pass path we only use the base_bps parameter and ignore k/exponent.
    """
    if execution is None or execution.slippage is None:
        return 0.0
    # Use the model but evaluate at zero participation for constant frac
    sl_model = build_slippage_model(execution.slippage)
    return float(sl_model.slippage_bps_from_participation(0.0)) / 1e4


def _build_cost_matrices_from_orders(
    *,
    prices: pd.DataFrame,
    volumes: pd.DataFrame | None,
    orders_df: pd.DataFrame,
    commission: Commission | None,
    slippage_model: Any | None,
    sparse: bool = True,
    numpy_fast: bool = True,
) -> tuple[pd.DataFrame | None, pd.DataFrame | None]:
    """
    Build per-bar, per-asset cost matrices to pass into vectorbt from
    order records. Returns (fees_df, slippage_df) where values are
    fractions of traded notional to apply on that bar for that asset.

    - Per-share commission: fraction = commission_per_share / price for bars with orders
    - Bps commission: handled by single-pass path; we keep None here
    - Power-law slippage: slip_frac = (base_bps + k * (|shares|/volume)^exponent) / 1e4
      on bars with orders; 0 otherwise.
    """
    dates = prices.index
    cols = prices.columns

    # Aggregate signed and absolute order sizes per bar/asset
    df = orders_df.copy()
    # Normalize column names
    ts_col = "Timestamp" if "Timestamp" in df.columns else ("timestamp" if "timestamp" in df.columns else None)
    size_col = "Size" if "Size" in df.columns else ("size" if "size" in df.columns else None)
    col_col = "Column" if "Column" in df.columns else ("column" if "column" in df.columns else None)
    if ts_col is None or size_col is None or col_col is None:
        # Unable to parse; return None to fall back
        return None, None

    # Group by ts/column to get net signed size and absolute size within a bar
    grp_signed = df.groupby([ts_col, col_col], as_index=False)[size_col].sum()
    grp_abs = df.assign(_abs=np.abs(df[size_col])).groupby([ts_col, col_col], as_index=False)["_abs"].sum()
    grp_buy = (
        df[df[size_col] > 0]
        .assign(_buy=lambda x: x[size_col])
        .groupby([ts_col, col_col], as_index=False)["_buy"].sum()
    )
    grp_sell = (
        df[df[size_col] < 0]
        .assign(_sell=lambda x: -x[size_col])
        .groupby([ts_col, col_col], as_index=False)["_sell"].sum()
    )

    # Pivot only on active timestamps; align to full dates later (sparse-aware)
    # If sparse=False, expand immediately to full index to keep identical behavior.
    net_size_by_col = grp_signed.pivot(index=ts_col, columns=col_col, values=size_col)
    abs_size_by_col = grp_abs.pivot(index=ts_col, columns=col_col, values="_abs")
    buy_qty_by_col = grp_buy.pivot(index=ts_col, columns=col_col, values="_buy")
    sell_qty_by_col = grp_sell.pivot(index=ts_col, columns=col_col, values="_sell")

    # Map integer column indices directly to instrument labels where applicable
    def _map_col(c):
        try:
            if isinstance(c, (int, np.integer)):
                j = int(c)
                if 0 <= j < len(cols):
                    return cols[j]
            # Already a label; ensure string match if present
            s = str(c)
            return s if s in cols else c
        except Exception:
            return c

    for _df in (net_size_by_col, abs_size_by_col, buy_qty_by_col, sell_qty_by_col):
        if _df is not None:
            _df.columns = _df.columns.map(_map_col)

    # Now align each to prices index/columns, filling missing with 0.0
    def _align(df_like: pd.DataFrame | None) -> pd.DataFrame:
        if df_like is None or df_like.empty:
            return pd.DataFrame(0.0, index=dates, columns=cols, dtype="float64")
        # Ensure datetime index comparable to prices' index
        try:
            idx = pd.to_datetime(df_like.index)
        except Exception:
            idx = df_like.index
        df_like = df_like.copy()
        df_like.index = idx
        if sparse:
            out = (
                df_like.reindex(index=dates)
                .reindex(columns=cols)
                .fillna(0.0)
                .astype("float64")
            )
        else:
            # Expand to full shape even if there are many zeros
            out = pd.DataFrame(0.0, index=dates, columns=cols, dtype="float64")
            out.loc[df_like.index, df_like.columns] = df_like.astype("float64").values
        return out

    net_size = _align(net_size_by_col)
    abs_size = _align(abs_size_by_col)
    buy_qty = _align(buy_qty_by_col)
    sell_qty = _align(sell_qty_by_col)

    # Build FEES matrix via cost model
    fees_df: pd.DataFrame | None = None
    if commission is not None:
        cm = build_cost_model(commission)
        if numpy_fast:
            p = prices.to_numpy(dtype=float, copy=False)
            abs_a = abs_size.to_numpy(dtype=float, copy=False)
            fees_arr = cm.build_fees_fraction_matrix_from_orders_numpy(prices_arr=p, abs_size_arr=abs_a)
            fees_df = pd.DataFrame(fees_arr, index=dates, columns=cols, dtype="float64")
        else:
            fees_df = cm.build_fees_fraction_matrix_from_orders_pandas(prices=prices, abs_size=abs_size)

    # Build SLIPPAGE matrix
    slippage_df: pd.DataFrame | None = None
    if slippage_model is not None:
        sl_model = build_slippage_model(slippage_model)
        if numpy_fast:
            net_a = net_size.to_numpy(dtype=float, copy=False)
            abs_a = abs_size.to_numpy(dtype=float, copy=False)
            vol_a = None
            if volumes is not None:
                vol_a = volumes.reindex(index=dates, columns=cols).to_numpy(dtype=float, copy=False)
            slip_frac_a = sl_model.build_slippage_fraction_matrix_from_orders_numpy(
                net_size_arr=net_a, abs_size_arr=abs_a, volumes_arr=vol_a
            )
            slippage_df = pd.DataFrame(slip_frac_a, index=dates, columns=cols, dtype="float64")
        else:
            vol_df = None
            if volumes is not None:
                vol_df = volumes.reindex(index=dates, columns=cols).astype("float64")
            slippage_df = sl_model.build_slippage_fraction_matrix_from_orders_pandas(
                net_size=net_size, abs_size=abs_size, volumes=vol_df
            )

    return fees_df, slippage_df


def _approximate_cost_matrices(
    *,
    prices: pd.DataFrame,
    volumes: pd.DataFrame | None,
    weights: pd.DataFrame,
    init_cash: float,
    commission: Commission | None,
    slippage_model: Any | None,
) -> tuple[pd.DataFrame | None, pd.DataFrame | None]:
    """
    Build approximate per-bar cost matrices without running a first vectorbt pass.
    Assumptions:
      - Equity used for target shares is approximated as constant `init_cash`.
      - Positions follow target weights instantly at each rebalance.
    This is purely optional for speed and will not perfectly match event-driven results.
    """
    dates = prices.index
    cols = prices.columns

    # Approximate target shares per bar
    # Use forward-filled weights to mimic vectorbt's hold behavior between rebalances
    weights_ffill = weights.ffill().fillna(0.0)
    eq = float(init_cash)
    with np.errstate(divide="ignore", invalid="ignore"):
        target_shares = (weights_ffill * eq) / prices.replace(0.0, np.nan)
    target_shares = target_shares.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    prev_shares = target_shares.shift(1).fillna(0.0)
    net_shares = (target_shares - prev_shares).astype("float64")
    abs_shares = np.abs(net_shares)

    # Fees via cost model -> per-bar fraction of traded notional
    fees_df: pd.DataFrame | None = None
    if commission is not None:
        cm = build_cost_model(commission)
        fees_df = cm.build_fees_fraction_matrix_from_orders_pandas(prices=prices, abs_size=abs_shares)

    # Slippage (power-law)
    slippage_df: pd.DataFrame | None = None
    if slippage_model is not None:
        sl_model = build_slippage_model(slippage_model)
        vol_df = None
        if volumes is not None:
            vol_df = volumes.reindex(index=dates, columns=cols).astype("float64")
        # In the approximate path, abs_shares is |net_shares|, so scale becomes 1.0
        slippage_df = sl_model.build_slippage_fraction_matrix_from_orders_pandas(
            net_size=net_shares, abs_size=abs_shares, volumes=vol_df
        )

    return fees_df, slippage_df


# -----------------------------
# Options & caching helpers
# -----------------------------

def _resolve_engine_options(extra: Dict[str, object]) -> Dict[str, bool]:
    # Defaults
    opts = {
        "sparse_cost_mats": True,
        "numpy_fast_path": True,
        "approx_single_pass": False,
        "enable_caching": False,
        "timing": bool(int(os.environ.get("QUANTDSL_VEC_TIMING", "0") or 0)),
    }
    # From BacktestConfig.extra
    sub = {}
    if isinstance(extra, dict):
        sub = extra.get("vectorized_engine") if isinstance(extra.get("vectorized_engine"), dict) else {}
    if sub:
        for k in ("sparse_cost_mats", "numpy_fast_path", "approx_single_pass", "enable_caching", "timing"):
            if k in sub:
                opts[k] = bool(sub[k])
    # Env overrides
    def _env_bool(name: str, default: bool) -> bool:
        v = os.environ.get(name)
        if v is None:
            return default
        try:
            return bool(int(v))
        except Exception:
            return default
    opts["sparse_cost_mats"] = _env_bool("QUANTDSL_VEC_SPARSE", opts["sparse_cost_mats"])
    opts["numpy_fast_path"] = _env_bool("QUANTDSL_VEC_NUMPY", opts["numpy_fast_path"])
    opts["approx_single_pass"] = _env_bool("QUANTDSL_VEC_APPROX", opts["approx_single_pass"])
    opts["enable_caching"] = _env_bool("QUANTDSL_VEC_CACHE", opts["enable_caching"])
    return opts


def _make_orders_cache_key(weights: pd.DataFrame, prices: pd.DataFrame, init_cash: float) -> tuple:
    try:
        # Lightweight, collision-resistant key
        w_hash = pd.util.hash_pandas_object(weights.fillna(0.0), index=True).values.sum()
        idx_sig = (len(prices.index), prices.index[0], prices.index[-1])
        col_sig = (len(prices.columns), prices.columns[0], prices.columns[-1])
        return ("v1", int(w_hash), idx_sig, col_sig, float(init_cash))
    except Exception:
        return ("v1_fallback", weights.shape, prices.shape, float(init_cash))


# Simple in-memory cache (module-level). Not persisted across runs.
_pass1_orders_cache: Dict[tuple, pd.DataFrame] = {}


def _orders_to_trades_df(pf: vbt.Portfolio, instruments) -> pd.DataFrame:
    """
    Convert vectorbt's order records into our standard 'trades' DataFrame
    shape as documented in BacktestResult.
    """
    try:
        orders = pf.orders
        rec = orders.records_readable
    except Exception as exc:
        log.warning("Vectorized engine: unable to access pf.orders.records_readable: %s", exc)
        return pd.DataFrame(
            columns=[
                "datetime",
                "instrument",
                "side",
                "quantity",
                "price",
                "notional",
                "slippage_bps",
                "commission",
                "fees",
                "realized_pnl",
            ]
        )

    df = rec.copy()

    # Map column index to instrument name
    col_map = {i: inst for i, inst in enumerate(instruments)}
    if "Column" in df.columns:
        df["instrument"] = df["Column"].map(col_map)
    else:
        df["instrument"] = None

    # Normalize column names
    ts_col = "Timestamp" if "Timestamp" in df.columns else "timestamp"
    size_col = "Size" if "Size" in df.columns else "size"
    price_col = "Price" if "Price" in df.columns else "price"
    fees_col = "Fees" if "Fees" in df.columns else "fees"
    side_col = "Side" if "Side" in df.columns else "side"

    df["datetime"] = df[ts_col]
    df["quantity"] = df[size_col]
    df["price"] = df[price_col]
    df["notional"] = df[size_col] * df[price_col]
    df["commission"] = df[fees_col]
    df["fees"] = 0.0  # separate from commission for now
    df["slippage_bps"] = np.nan
    df["realized_pnl"] = np.nan
    df["side"] = df[side_col]

    cols = [
        "datetime",
        "instrument",
        "side",
        "quantity",
        "price",
        "notional",
        "slippage_bps",
        "commission",
        "fees",
        "realized_pnl",
    ]
    return df[cols].sort_values("datetime").reset_index(drop=True)
