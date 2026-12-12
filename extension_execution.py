"""D022 long-only spot replay with pre-sent FOK limits and finite daily cash.

All fills are conditional public-quote replay assumptions, not established fills.
An unobserved or unsupported order arrival is unknown, never a free cancellation. This module
reads only supplied arrays; it does not load live data, submit orders or fit models.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

SECOND = 1_000_000
QTY = 0.001
CAPACITY_FRACTION = 0.10
ENTRY_BUFFER_BP = 2.0
MAX_HOLD_SECONDS = 300
CLOSE_RESERVE_SECONDS = 60
# Explicit conservative spot-order assumptions; historical rule changes unverified.
PRICE_TICK_USDT = 0.01
MIN_NOTIONAL_USDT = 10.0


@dataclass(frozen=True)
class ExecutionCosts:
    name: str
    latency_seconds: int
    slippage_bp: float
    fee_bp: float
    limit_offset_bp: float
    acknowledgement_seconds: int = 1


BASE = ExecutionCosts("base", 1, 0.5, 10.0, 1.0)
HARSH = ExecutionCosts("harsh", 3, 2.0, 12.5, 4.0)
SCENARIOS = (BASE, HARSH)


def _validate(data, horizon, costs):
    quotes = np.asarray(data["binance"], dtype=float)
    grid = np.asarray(data["grid"])
    if horizon not in (5, 30):
        raise ValueError("D022 horizons are 5s and 30s")
    if grid.ndim != 1 or len(grid) < 2 or quotes.shape != (len(grid), 4):
        raise ValueError("Expected one quote row per grid timestamp")
    if (
        not np.isfinite(grid).all()
        or np.any(np.diff(grid) != SECOND)
        or grid[0] // (86400 * SECOND) != grid[-1] // (86400 * SECOND)
    ):
        raise ValueError("Grid must be a complete within-day one-second clock")
    if (
        costs.latency_seconds < 1
        or costs.acknowledgement_seconds < 1
        or int(costs.latency_seconds) != costs.latency_seconds
        or int(costs.acknowledgement_seconds) != costs.acknowledgement_seconds
        or not np.isfinite(
            [costs.slippage_bp, costs.fee_bp, costs.limit_offset_bp]
        ).all()
        or not 0 <= costs.slippage_bp < 10000
        or not 0 <= costs.fee_bp < 10000
        or not 0 < costs.limit_offset_bp < 10000
    ):
        raise ValueError("Invalid cost/latency specification")
    valid = (
        np.isfinite(quotes).all(axis=1)
        & (quotes > 0).all(axis=1)
        & (quotes[:, 0] < quotes[:, 1])
    )
    return quotes, grid, valid


def executable_labels(data, horizon, costs=BASE):
    """Hypothetical scheduled full-fill net bp, NOT FOK acceptance-conditioned P&L.

    Decision at t, buy at t+latency, sell at t+horizon+latency. Future quote
    support is a training/scoring requirement and must never gate live signals.
    The target assumes a full fill at each observed quote plus uncapped slippage;
    replay subsequently enforces limits, displayed capacity and cash, with its
    assumed adverse execution price capped by the pre-sent order limit. No zero
    label is invented for a future rejected or unobserved entry.
    """
    quotes, _, valid = _validate(data, horizon, costs)
    n = len(quotes)
    net = np.full(n, np.nan)
    good = np.zeros(n, dtype=bool)
    t = np.arange(max(0, n - horizon - costs.latency_seconds))
    entry, exit_ = t + costs.latency_seconds, t + horizon + costs.latency_seconds
    bad_count = np.r_[0, np.cumsum(~valid)]
    good[t] = (bad_count[exit_ + 1] - bad_count[t]) == 0
    t = t[good[t]]
    entry, exit_ = t + costs.latency_seconds, t + horizon + costs.latency_seconds
    slip, fee = costs.slippage_bp / 1e4, costs.fee_bp / 1e4
    buy = quotes[entry, 1] * (1 + slip)
    sell = quotes[exit_, 0] * (1 - slip)
    # Return per entry quote notional, matching the transaction ledger denominator.
    net[t] = 1e4 * (sell - buy - fee * (sell + buy)) / quotes[entry, 1]
    return net, good


def _next_true(mask):
    n = len(mask)
    return np.minimum.accumulate(np.where(mask, np.arange(n), n)[::-1])[::-1]


def _order(quotes, valid, side, decision, costs):
    """Order contents are fixed at decision; later quotes only resolve replay."""
    n = len(quotes)
    if not valid[decision]:
        raise ValueError("Cannot define an order from an unobserved quote")
    is_buy = side == "buy"
    quote_price = quotes[decision, 1 if is_buy else 0]
    limit = quote_price * (1 + (1 if is_buy else -1) * costs.limit_offset_bp / 1e4)
    # Tighten to an orderable assumed tick: never enlarge the submitted cap.
    units = limit / PRICE_TICK_USDT
    limit = (np.floor(units) if is_buy else np.ceil(units)) * PRICE_TICK_USDT
    arrival = decision + costs.latency_seconds
    out = dict(
        side=side,
        decision=int(decision),
        arrival=int(arrival),
        acknowledgement=int(arrival + costs.acknowledgement_seconds),
        quantity=QTY,
        limit_price=float(limit),
        time_in_force="FOK",
        status="pending_at_day_end",
        fill_price=None,
        quote_price=None,
        fees=0.0,
        slippage_capped=False,
    )
    if arrival >= n:
        return out
    if not valid[arrival]:
        out["status"] = "unknown_arrival_quote"
        return out
    raw = quotes[arrival, 1 if is_buy else 0]
    # The observed best price outside our cap cannot match this limit order.
    if raw > limit if is_buy else raw < limit:
        out["status"] = "cancelled_price_limit"
        return out
    size = quotes[arrival, 3 if is_buy else 2]
    if QTY > CAPACITY_FRACTION * size:
        # Our 10% criterion is not encoded in FOK, and unseen deeper levels may
        # be eligible. Therefore this is unknown, not a free cancellation.
        out["status"] = "unknown_capacity_support"
        return out
    adverse = raw * (1 + (1 if is_buy else -1) * costs.slippage_bp / 1e4)
    filled = min(adverse, limit) if is_buy else max(adverse, limit)
    # Conditional bounded-fill scenario: real FOK execution is not established.
    out["slippage_capped"] = bool(filled != adverse)
    out.update(
        status="filled",
        fill_price=float(filled),
        quote_price=float(raw),
        fees=float(QTY * filled * costs.fee_bp / 1e4),
    )
    return out


def simulate(
    data,
    pred_net_bp,
    pred_mid_bp,
    horizon,
    policy="fixed",
    costs=BASE,
    initial_cash=200.0,
):
    """Return (summary, {'orders': list, 'trades': list}) for one daily account.

    Entry requires predicted net bp > 2 and current depth/cash. A fixed policy
    exits at signal+horizon; hysteresis exits when a received forward gross-mid
    forecast <= current one-exit friction, forecast is missing, or signal+300s.
    Rejected exit orders are retried only after their acknowledgement. An unknown
    arrival stops the replay; no unknowable cancellation/duplicate sell is used.

    Inputs are causal predictions; callers MUST NOT mask them by label validity.
    Daily cash is independent across sampled days, with no intraday replenishment.
    """
    quotes, grid, valid = _validate(data, horizon, costs)
    if policy not in ("fixed", "hysteresis"):
        raise ValueError("Unknown registered exit policy")
    if not np.isfinite(initial_cash) or initial_cash <= 0:
        raise ValueError("Initial daily cash must be positive")
    pred_net = np.asarray(pred_net_bp, dtype=float)
    pred_mid = np.asarray(pred_mid_bp, dtype=float)
    n = len(grid)
    if (
        pred_net.shape != (n,)
        or pred_mid.shape != (n,)
        or np.isinf(pred_net).any()
        or np.isinf(pred_mid).any()
    ):
        raise ValueError("Predictions must match grid; NaN means unavailable")
    max_hold = horizon if policy == "fixed" else MAX_HOLD_SECONDS
    room = (
        np.arange(n) + max_hold + costs.latency_seconds + costs.acknowledgement_seconds
        < n - CLOSE_RESERVE_SECONDS
    )
    candidates = np.flatnonzero((pred_net > ENTRY_BUFFER_BP) & valid & room)
    can_sell = (
        valid
        & (quotes[:, 2] * CAPACITY_FRACTION >= QTY)
        & (quotes[:, 0] * QTY >= MIN_NOTIONAL_USDT)
    )
    next_sell = _next_true(can_sell)
    last_valid = np.maximum.accumulate(np.where(valid, np.arange(n), -1))
    marks = (
        quotes[np.maximum(last_valid, 0), 0]
        * (1 - costs.slippage_bp / 1e4)
        * (1 - costs.fee_bp / 1e4)
    )
    marks[last_valid < 0] = np.nan
    equity = np.full(n, float(initial_cash))
    cash = float(initial_cash)
    available = 0
    orders, trades = [], []
    rejected_cash = rejected_decision_capacity = rejected_minimum_notional = 0
    unresolved = False
    unknown_order = None
    open_entry = None
    cash_reserved = 0.0
    stale_mark_seconds = 0
    first_open = None
    exit_reason = None

    for decision in candidates:
        if decision < available:
            continue
        if quotes[decision, 1] * QTY < MIN_NOTIONAL_USDT:
            rejected_minimum_notional += 1
            continue
        if quotes[decision, 3] * CAPACITY_FRACTION < QTY:
            rejected_decision_capacity += 1
            continue
        limit_buy = quotes[decision, 1] * (1 + costs.limit_offset_bp / 1e4)
        worst_debit = QTY * limit_buy * (1 + costs.fee_bp / 1e4)
        if worst_debit > cash:
            rejected_cash += 1
            continue
        entry = _order(quotes, valid, "buy", int(decision), costs)
        orders.append(entry)
        available = entry["acknowledgement"]
        if (
            entry["status"].startswith("unknown_")
            or entry["status"] == "pending_at_day_end"
        ):
            unresolved = True
            unknown_order = entry
            cash_reserved = worst_debit
            start = min(entry["arrival"], n - 1)
            # Conservative risk path if the unknown buy filled at its limit.
            equity[start:] = cash - worst_debit + QTY * marks[start:]
            stale_mark_seconds += int((~valid[start:]).sum())
            first_open = start
            break
        if entry["status"] != "filled":
            continue
        debit = QTY * entry["fill_price"] + entry["fees"]
        cash -= debit
        open_entry = entry
        first_open = entry["arrival"]
        equity[first_open:] = cash + QTY * marks[first_open:]
        if policy == "fixed":
            exit_decision = max(int(decision) + horizon, available)
            exit_reason = "fixed_horizon"
        else:
            cap = min(int(decision) + MAX_HOLD_SECONDS, n - 1)
            consider = np.arange(min(available, n - 1), cap + 1)
            half_spread = (
                1e4
                * (quotes[consider, 1] - quotes[consider, 0])
                / (quotes[consider, 1] + quotes[consider, 0])
            )
            exit_cost = costs.fee_bp + costs.slippage_bp + half_spread
            end_signal = ~np.isfinite(pred_mid[consider]) | (
                pred_mid[consider] <= exit_cost
            )
            if end_signal.any():
                exit_decision = int(consider[np.flatnonzero(end_signal)[0]])
                exit_reason = (
                    "missing_prediction"
                    if not np.isfinite(pred_mid[exit_decision])
                    else "forecast_below_exit_cost"
                )
            else:
                exit_decision = cap
                exit_reason = "maximum_hold"
        first_exit_decision = exit_decision
        closed = False
        while exit_decision < n:
            send = int(next_sell[exit_decision])
            if send >= n:
                break
            close = _order(quotes, valid, "sell", send, costs)
            orders.append(close)
            if (
                close["status"].startswith("unknown_")
                or close["status"] == "pending_at_day_end"
            ):
                unknown_order = close
                break
            if close["status"] != "filled":
                exit_decision = close["acknowledgement"]
                continue
            proceeds = QTY * close["fill_price"] - close["fees"]
            cash += proceeds
            sx = close["arrival"]
            stale_mark_seconds += int((~valid[first_open:sx]).sum())
            equity[sx:] = cash
            raw_pnl = QTY * (close["quote_price"] - entry["quote_price"])
            actual_before_fees = QTY * (close["fill_price"] - entry["fill_price"])
            fees = entry["fees"] + close["fees"]
            trades.append(
                dict(
                    decision=int(decision),
                    entry=int(first_open),
                    exit=int(sx),
                    exit_reason=exit_reason,
                    first_exit_decision=int(first_exit_decision),
                    exit_delay_seconds=int(
                        sx - first_exit_decision - costs.latency_seconds
                    ),
                    held_seconds=int(sx - first_open),
                    quantity=QTY,
                    entry_quote=entry["quote_price"],
                    exit_quote=close["quote_price"],
                    entry_fill=entry["fill_price"],
                    exit_fill=close["fill_price"],
                    entry_notional=QTY * entry["quote_price"],
                    gross=float(raw_pnl),
                    slippage=float(raw_pnl - actual_before_fees),
                    fees=float(fees),
                    funding=0.0,
                    net=float(actual_before_fees - fees),
                )
            )
            available = close["acknowledgement"]
            open_entry = None
            first_open = None
            closed = True
            break
        if not closed:
            unresolved = True
            stale_mark_seconds += int((~valid[first_open:]).sum())
            break

    # An unknown order is not assigned a realised outcome. Confirmed debits stay
    # in cash; outstanding buys reserve their worst-case limit debit separately.
    open_qty = QTY if open_entry is not None else 0.0
    possible_qty = [0.0, QTY] if unknown_order is not None else [open_qty, open_qty]
    mark = float(marks[-1]) if np.isfinite(marks[-1]) else None
    marked_net = (
        (cash + open_qty * mark - initial_cash)
        if mark is not None
        else (cash - initial_cash if not open_qty else None)
    )
    if unknown_order is not None and unknown_order["side"] == "buy":
        marked_net = None  # Whether the asset was acquired is unknown.
    max_drawdown = None
    if np.isfinite(equity).all():
        peak = np.maximum.accumulate(np.r_[initial_cash, equity])
        max_drawdown = float(np.max(peak[1:] - equity))
    totals = {
        key: float(sum(t[key] for t in trades))
        for key in ("gross", "slippage", "fees", "funding", "entry_notional")
    }
    # Paid entry costs remain reported even when the position cannot be closed.
    filled = [o for o in orders if o["status"] == "filled"]
    totals["fees"] = float(sum(o["fees"] for o in filled))
    totals["slippage"] = float(
        sum(QTY * abs(o["fill_price"] - o["quote_price"]) for o in filled)
    )
    totals["entry_notional"] = float(
        sum(QTY * o["quote_price"] for o in filled if o["side"] == "buy")
    )
    realised = float(sum(t["net"] for t in trades))
    summary = dict(
        **totals,
        trades=len(trades),
        net=None if unresolved else float(cash - initial_cash),
        realised_closed_trade_net=realised,
        initial_cash=float(initial_cash),
        final_cash=None if unknown_order is not None else float(cash),
        confirmed_cash=float(cash),
        cash_change_confirmed=float(cash - initial_cash),
        cash_reserved=float(cash_reserved),
        worst_case_cash=float(cash - cash_reserved),
        marked_net=marked_net,
        mark_uses_last_quote=True,
        mark_age_seconds=int(n - 1 - last_valid[-1]) if last_valid[-1] >= 0 else None,
        open_quantity=float(open_qty),
        possible_quantity_range=possible_qty,
        unresolved=int(unresolved),
        unknown_order_outcome=int(unknown_order is not None),
        unresolved_reason=unknown_order["status"]
        if unknown_order is not None
        else ("unable_to_close_before_day_end" if unresolved else None),
        max_drawdown_usdt=max_drawdown,
        max_drawdown_fraction_initial=max_drawdown / initial_cash
        if max_drawdown is not None
        else None,
        risk_mark_note="Bid less exit fee/slippage; unknown buy assumed filled at limit for risk only; not guaranteed liquidation value",
        stale_mark_seconds=stale_mark_seconds,
        candidate_seconds=int(len(candidates)),
        orders_sent=len(orders),
        entry_fills=sum(o["side"] == "buy" and o["status"] == "filled" for o in orders),
        exit_fills=sum(o["side"] == "sell" and o["status"] == "filled" for o in orders),
        rejected_cash=rejected_cash,
        rejected_decision_capacity=rejected_decision_capacity,
        rejected_minimum_notional=rejected_minimum_notional,
        cancelled_price=sum(o["status"] == "cancelled_price_limit" for o in orders),
        unknown_capacity_support=sum(
            o["status"] == "unknown_capacity_support" for o in orders
        ),
        capped_slippage_fills=sum(
            o["status"] == "filled" and o["slippage_capped"] for o in orders
        ),
        maximum_hold_seconds=max(
            [t["held_seconds"] for t in trades]
            + ([n - 1 - first_open] if first_open is not None else [0])
        ),
        unresolved_open_seconds=int(n - 1 - first_open)
        if unresolved and first_open is not None
        else 0,
        max_exit_delay_seconds=max(
            (t["exit_delay_seconds"] for t in trades), default=0
        ),
        net_bp_per_trade=(
            1e4 * realised / totals["entry_notional"]
            if totals["entry_notional"] and not unresolved
            else None
        ),
        policy=policy,
        horizon_seconds=horizon,
        scenario=costs.name,
        initial_cash_replenished_intraday=False,
    )
    return summary, {"orders": orders, "trades": trades}
