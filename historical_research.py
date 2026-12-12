"""D019 historical research: chronological quote forecasts and small taker replay.

This exploratory replay does not establish fills, causality or live profitability.
It never loads the current capture. See DECISIONS.md D019 and the local notebook.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

import historical_data as hd
from research import fit_ridge, metrics

MODELS = ("spot", "perp", "perp_delay2")
HORIZONS = (5, 30)
QTY = 0.001


@dataclass(frozen=True)
class Costs:
    name: str = "base"
    latency: int = 1
    slippage_bp: float = 0.5
    spot_fee_bp: float = 10.0
    perp_fee_bp: float = 5.5


SCENARIOS = (Costs(), Costs("harsh", 3, 2.0, 12.5, 6.875))


def trailing_complete(valid, past, future=0):
    """Require every second in [t-past,t+future]; never bridge missing days."""
    valid = np.asarray(valid, dtype=bool)
    ix = np.arange(len(valid))
    lo, hi = ix - past, ix + future + 1
    cs = np.r_[0, np.cumsum(~valid)]
    return (
        (lo >= 0)
        & (hi <= len(valid))
        & (cs[np.clip(hi, 0, len(valid))] == cs[np.maximum(lo, 0)])
    )


def past_mean(values, seconds):
    """Exclude the current observation; require a complete trailing window."""
    x = np.asarray(values)
    result = np.full(len(x), np.nan)
    cs = np.r_[0.0, np.cumsum(np.nan_to_num(x))]
    bad = np.r_[0, np.cumsum(~np.isfinite(x))]
    idx = np.arange(seconds, len(x))
    good = (bad[idx] - bad[idx - seconds]) == 0
    result[idx[good]] = (cs[idx[good]] - cs[idx[good] - seconds]) / seconds
    return result


def lag(x, seconds):
    out = np.full_like(x, np.nan)
    if seconds == 0:
        return x.copy()
    out[seconds:] = x[:-seconds]
    return out


def features(data):
    spot = data["binance"][:, :2].mean(axis=1)
    perp = data["bybit"][:, :2].mean(axis=1)
    s, p = np.log(spot), np.log(perp)
    sx = np.column_stack([(s - lag(s, h)) * 1e4 for h in HORIZONS])
    px = np.column_stack([(p - lag(p, h)) * 1e4 for h in HORIZONS])
    x = {
        "spot": sx,
        "perp": np.column_stack([sx, px]),
        "perp_delay2": np.column_stack([sx, lag(px, 2)]),
    }
    y = {h: (np.roll(s, -h) - s) * 1e4 for h in HORIZONS}
    causal = trailing_complete(np.isfinite(spot) & np.isfinite(perp), 32)
    common = causal.copy()
    common &= trailing_complete(np.isfinite(spot), 0, 30)
    for h in HORIZONS:
        y[h][-h:] = np.nan
    premium = (p - s) * 1e4
    return x, y, common, premium - past_mean(premium, 1800), causal


def folds(dates):
    if tuple(dates) != hd.DATES:
        raise ValueError("Study dates are incomplete or reordered")
    for start in (12, 18, 24, 30):
        yield list(dates[:start]), list(dates[start : start + 6])


def variants():
    items = []
    for model in MODELS:
        for h in HORIZONS:
            for theta in (0, 2, 5):
                items.append(
                    dict(
                        id=f"lead_{model}_{h}s_{theta}bp",
                        family="lead",
                        model=model,
                        horizon=h,
                        threshold=theta,
                    )
                )
    for theta in (2, 5, 10):
        for hold in (60, 300):
            items.append(
                dict(
                    id=f"basis_{theta}bp_{hold}s",
                    family="basis",
                    threshold=theta,
                    hold=hold,
                )
            )
    for before in (300, 1800):
        for theta in (0, 2, 5):
            items.append(
                dict(
                    id=f"funding_{before}s_{theta}bp",
                    family="funding",
                    before=before,
                    threshold=theta,
                )
            )
    return items


def next_valid(valid):
    n = len(valid)
    return np.minimum.accumulate(np.where(valid, np.arange(n), n)[::-1])[::-1]


def funding_cash(data, entry, exit_):
    """Actual settlements affect cash only; forecasts never substitute for them."""
    grid = data["grid"]
    events = data["funding"]
    selected = events[(events[:, 0] > grid[entry]) & (events[:, 0] <= grid[exit_])]
    total = 0.0
    for ts, rate in selected:
        index = int((ts - grid[0]) // hd.SECOND)
        mark = data["ticker"][index, 2]
        if not np.isfinite(mark) or mark <= 0:
            return None
        total += QTY * mark * rate  # Short receives a positive rate.
    return total


def trade_cash(spot_entry, spot_exit, perp_entry, perp_exit, costs, funding=0.0):
    """Quotes are [bid, ask, bid BTC, ask BTC]; pay spread only once."""
    slip = costs.slippage_bp / 1e4
    se, sx = spot_entry[1], spot_exit[0]
    raw = QTY * (sx - se)
    actual = QTY * (sx * (1 - slip) - se * (1 + slip))
    fees = QTY * (sx * (1 - slip) + se * (1 + slip)) * costs.spot_fee_bp / 1e4
    if perp_entry is not None:
        pe, px = perp_entry[0], perp_exit[1]
        raw += QTY * (pe - px)
        actual += QTY * (pe * (1 - slip) - px * (1 + slip))
        fees += QTY * (pe * (1 - slip) + px * (1 + slip)) * costs.perp_fee_bp / 1e4
    return dict(
        gross=raw,
        slippage=raw - actual,
        fees=fees,
        funding=funding,
        net=actual - fees + funding,
        entry_notional=QTY * se,
    )


def simulate(data, spec, predictions, deviation, costs):
    """One position, sequential legs, causal exits; never discard an open bad trade.

    A simulated execution gateway checks a fresh quote/size at arrival and cancels
    an unfillable entry. This conditional-fill assumption is reported explicitly.
    Missing exits wait until observable liquidity returns; unresolved days fail.
    """
    n = len(data["grid"])
    index = np.arange(n)
    spot, perp, ticker = data["binance"], data["bybit"], data["ticker"]
    valid_s, valid_p = np.isfinite(spot).all(axis=1), np.isfinite(perp).all(axis=1)
    buy_s = valid_s & (spot[:, 3] * 0.1 >= QTY)
    sell_s = valid_s & (spot[:, 2] * 0.1 >= QTY)
    sell_p = valid_p & (perp[:, 2] * 0.1 >= QTY)
    buy_p = valid_p & (perp[:, 3] * 0.1 >= QTY)
    next_s, next_p = next_valid(sell_s), next_valid(buy_p)
    if spec["family"] == "lead":
        signal = predictions[(spec["model"], spec["horizon"])] > spec["threshold"]
        horizon = spec["horizon"]
    elif spec["family"] == "basis":
        signal = deviation > spec["threshold"]
        horizon = spec["hold"]
    else:
        until = (ticker[:, 0] - data["grid"]) / hd.SECOND
        signal = (
            (until == spec["before"])
            & (ticker[:, 1] * 1e4 > spec["threshold"])
            & np.isfinite(ticker).all(axis=1)
        )
        horizon = spec["before"] + 60
    signal &= valid_s & valid_p
    # Reserve a fixed minute for closing; not a data-dependent right boundary.
    signal &= index + horizon + costs.latency + 2 < n - 60
    candidates = np.flatnonzero(signal)
    trades = []
    skipped_entry = failed_hedge = delayed_exit = unresolved = 0
    available = 0
    reverted = np.flatnonzero(deviation <= 0)
    for decision in candidates:
        if decision < available:
            continue
        se = decision + costs.latency
        if not buy_s[se]:
            skipped_entry += 1
            available = se + 1
            continue
        paired = spec["family"] != "lead"
        pe = se + 1 if paired else -1
        aborted = paired and not sell_p[pe]
        if aborted:
            failed_hedge += 1
            exit_decision = pe
            pe = -1
        elif spec["family"] == "basis":
            # Observe a return to the past-only mean after both legs have arrived.
            ri = np.searchsorted(reverted, pe + 1)
            reversion = reverted[ri] if ri < len(reverted) else n
            exit_decision = min(decision + horizon, reversion)
        else:
            exit_decision = decision + horizon
        sx_request = exit_decision + costs.latency
        sx = next_s[min(sx_request, n - 1)]
        px_request = sx_request + 1
        px = next_p[min(px_request, n - 1)] if pe >= 0 else -1
        if sx >= n or px >= n:
            unresolved += 1
            break
        funding = funding_cash(data, pe, px) if pe >= 0 else 0.0
        if funding is None:
            unresolved += 1
            break
        delayed_exit += int(sx > sx_request or (px >= 0 and px > px_request))
        cash = trade_cash(
            spot[se],
            spot[sx],
            perp[pe] if pe >= 0 else None,
            perp[px] if pe >= 0 else None,
            costs,
            funding,
        )
        trades.append(
            dict(
                decision=int(decision),
                spot_entry=int(se),
                spot_exit=int(sx),
                perp_entry=int(pe),
                perp_exit=int(px),
                failed_hedge=bool(aborted),
                exit_wait_seconds=int(
                    max(sx - sx_request, px - px_request if px >= 0 else 0)
                ),
                **cash,
            )
        )
        available = max(sx, px) + 1
    totals = {
        key: float(sum(t[key] for t in trades))
        for key in ("gross", "slippage", "fees", "funding", "net", "entry_notional")
    }
    valid_mids = spot[valid_s, :2].mean(axis=1)
    unit_notional = QTY * valid_mids[0] if len(valid_mids) else np.nan
    totals.update(
        trades=len(trades),
        skipped_entries=skipped_entry,
        failed_hedges=failed_hedge,
        delayed_exits=delayed_exit,
        max_exit_wait_seconds=max((t["exit_wait_seconds"] for t in trades), default=0),
        unresolved=unresolved,
        net_bp_per_day_unit=float(1e4 * totals["net"] / unit_notional),
        net_bp_per_trade=(
            1e4 * totals["net"] / totals["entry_notional"]
            if totals["entry_notional"]
            else None
        ),
    )
    return totals, trades


def uncertainty(values, seed=9217):
    """Day clusters, never millions of correlated seconds as independent samples."""
    values = np.asarray(values, dtype=float)
    if not len(values) or not np.isfinite(values).all():
        return dict(p=1.0, mean=None, ci95=None)
    rng = np.random.default_rng(seed)
    draws = 9999
    observed = values.mean()
    null = (rng.choice([-1.0, 1.0], size=(draws, len(values))) * values).mean(axis=1)
    p = (1 + np.count_nonzero(null >= observed)) / (draws + 1)
    boot = values[rng.integers(0, len(values), size=(draws, len(values)))].mean(axis=1)
    return dict(
        p=float(p),
        mean=float(observed),
        ci95=np.quantile(boot, [0.025, 0.975]).tolist(),
        positive_days=int((values > 0).sum()),
        n_days=len(values),
        minimum_leave_one_day_out_mean=float(
            ((values.sum() - values) / (len(values) - 1)).min()
        )
        if len(values) > 1
        else None,
    )


def holm(pvalues):
    order = sorted(pvalues, key=pvalues.get)
    result, prev = {}, 0.0
    for i, key in enumerate(order):
        prev = max(prev, min(1.0, pvalues[key] * (len(order) - i)))
        result[key] = prev
    return result


def load_days():
    hd.verify_plan()
    output = {}
    for day in hd.DATES:
        path = hd.DATA / "prepared" / f"{day}.npz"
        audit = json.loads(path.with_suffix(".json").read_text())
        if hd.digest(path) != audit["prepared_sha256"]:
            raise ValueError("Prepared data checksum mismatch")
        with np.load(path, allow_pickle=False) as archive:
            data = {key: archive[key] for key in archive.files}
        lo, hi = hd.bounds(day)
        if not np.array_equal(data["grid"], np.arange(lo, hi, hd.SECOND)):
            raise ValueError("Historical grid changed")
        output[day] = data
    return output


def run(prior_report):
    hd.verify_plan()
    prior_report = Path(prior_report)
    prior = json.loads(prior_report.read_text())
    expected_claims = {v["id"] for v in variants()} | {
        f"predict_{m}_{h}s" for m in MODELS[1:] for h in HORIZONS
    }
    if (
        set(prior["claims"]) != expected_claims
        or prior["dates"] != list(hd.DATES)
        or prior["frozen_plan_sha256"] != hd.PLAN_SHA
    ):
        raise ValueError(
            "Prior quality-version report must match the registered 34 claims and dates"
        )
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = hd.ROOT / ".runtime" / f"historical-results-{stamp}"
    out.mkdir()
    data = load_days()
    calculated = {day: features(d) for day, d in data.items()}
    report = dict(
        kind="REAL HISTORICAL EXPLORATION; quoted-price conditional taker replay",
        created_utc=stamp,
        quality_version="receipt_and_exchange_age_at_most_2s",
        prior_report_sha256=hd.digest(prior_report),
        frozen_plan_sha256=hd.PLAN_SHA,
        holdout_value_reads=0,
        code_sha256={
            p: hd.digest(hd.ROOT / p)
            for p in ("historical_data.py", "historical_research.py", "research.py")
        },
        input_manifest_sha256=hd.digest(hd.DATA / "download-manifest.json"),
        quality_report_sha256=hd.digest(hd.DATA / "quality-report.json"),
        dates=list(hd.DATES),
        variants=variants(),
        scenarios=[vars(s) for s in SCENARIOS],
        folds=[],
        fitted_models=[],
        predictions=[],
        economics=[],
        claims={},
    )
    prediction_pool = {(m, h): [] for m in MODELS for h in HORIZONS}
    targets_pool = {h: [] for h in HORIZONS}
    claims = {f"predict_{m}_{h}s": [] for m in MODELS[1:] for h in HORIZONS}
    ledger_path = out / "trades.csv.gz"
    fields = [
        "date",
        "fold",
        "variant",
        "scenario",
        "decision",
        "spot_entry",
        "spot_exit",
        "perp_entry",
        "perp_exit",
        "failed_hedge",
        "exit_wait_seconds",
        "gross",
        "slippage",
        "fees",
        "funding",
        "net",
        "entry_notional",
    ]
    with gzip.open(ledger_path, "wt", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for fold, (train, validation) in enumerate(folds(hd.DATES), 1):
            report["folds"].append(dict(fold=fold, train=train, validation=validation))
            models = {}
            for m in MODELS:
                x = np.concatenate(
                    [calculated[d][0][m][calculated[d][2]] for d in train]
                )
                for h in HORIZONS:
                    y = np.concatenate(
                        [calculated[d][1][h][calculated[d][2]] for d in train]
                    )
                    models[m, h] = fit_ridge(x, y)
                    fitted = models[m, h]
                    report["fitted_models"].append(
                        dict(
                            fold=fold,
                            model=m,
                            horizon=h,
                            train_rows=len(y),
                            mean=fitted.mean.tolist(),
                            scale=fitted.scale.tolist(),
                            coefficients=fitted.coefficients.tolist(),
                            intercept=fitted.intercept,
                        )
                    )
                del x
            for day in validation:
                xs, ys, good, deviation, causal = calculated[day]
                pred = {}
                for h in HORIZONS:
                    targets_pool[h].append(ys[h][good])
                    for m in MODELS:
                        pred[m, h] = np.full(len(good), np.nan)
                        pred[m, h][causal] = models[m, h].predict(xs[m][causal])
                        prediction_pool[m, h].append(pred[m, h][good])
                        report["predictions"].append(
                            dict(
                                date=day,
                                fold=fold,
                                model=m,
                                horizon=h,
                                **metrics(ys[h][good], pred[m, h][good]),
                            )
                        )
                    baseline_error = (ys[h][good] - pred["spot", h][good]) ** 2
                    for m in MODELS[1:]:
                        claims[f"predict_{m}_{h}s"].append(
                            float(
                                np.mean(
                                    baseline_error
                                    - (ys[h][good] - pred[m, h][good]) ** 2
                                )
                            )
                        )
                for spec in variants():
                    for costs in SCENARIOS:
                        totals, trades = simulate(
                            data[day], spec, pred, deviation, costs
                        )
                        meta = dict(
                            date=day, fold=fold, variant=spec["id"], scenario=costs.name
                        )
                        report["economics"].append(dict(**meta, **totals))
                        writer.writerows(dict(**meta, **trade) for trade in trades)
                print(f"Evaluated fold {fold}, {day}", flush=True)
    report["pooled_predictions"] = [
        dict(
            model=m,
            horizon=h,
            **metrics(
                np.concatenate(targets_pool[h]), np.concatenate(prediction_pool[m, h])
            ),
        )
        for m in MODELS
        for h in HORIZONS
    ]
    report["pooled_predictions"] += [
        dict(
            model="zero",
            horizon=h,
            **metrics(
                np.concatenate(targets_pool[h]),
                np.zeros(sum(map(len, targets_pool[h]))),
            ),
        )
        for h in HORIZONS
    ]
    report["fold_predictions"] = []
    for fold in range(1, 5):
        for h in HORIZONS:
            target = np.concatenate(targets_pool[h][(fold - 1) * 6 : fold * 6])
            for m in (*MODELS, "zero"):
                prediction = (
                    np.concatenate(prediction_pool[m, h][(fold - 1) * 6 : fold * 6])
                    if m != "zero"
                    else np.zeros(len(target))
                )
                report["fold_predictions"].append(
                    dict(fold=fold, horizon=h, model=m, **metrics(target, prediction))
                )
    report["claims"] = {
        key: dict(**uncertainty(values), day_values=values)
        for key, values in claims.items()
    }
    for spec in variants():
        base = [
            r
            for r in report["economics"]
            if r["variant"] == spec["id"] and r["scenario"] == "base"
        ]
        u = uncertainty([r["net_bp_per_day_unit"] for r in base])
        if any(r["unresolved"] for r in base) or not any(r["trades"] for r in base):
            u["p"] = 1.0
        report["claims"][spec["id"]] = u
    adjusted = holm({key: u["p"] for key, u in report["claims"].items()})
    for key, u in report["claims"].items():
        u["holm_p_34_claims"] = adjusted[key]
    combined_p = {
        f"previous::{key}": value["p"] for key, value in prior["claims"].items()
    }
    combined_p.update(
        {f"current::{key}": value["p"] for key, value in report["claims"].items()}
    )
    combined_adjusted = holm(combined_p)
    report["cross_version_claims"] = {
        key: dict(raw_p=p, holm_p_68_claims=combined_adjusted[key])
        for key, p in combined_p.items()
    }
    for key, value in report["claims"].items():
        value["holm_p_68_claims"] = combined_adjusted[f"current::{key}"]
    report["economic_summary"] = []
    for spec in variants():
        for costs in SCENARIOS:
            rows = [
                r
                for r in report["economics"]
                if r["variant"] == spec["id"] and r["scenario"] == costs.name
            ]
            summary = {
                key: float(sum(r[key] for r in rows))
                for key in (
                    "net",
                    "gross",
                    "slippage",
                    "fees",
                    "funding",
                    "entry_notional",
                )
            }
            summary.update(
                variant=spec["id"],
                family=spec["family"],
                scenario=costs.name,
                trades=sum(r["trades"] for r in rows),
                unresolved=sum(r["unresolved"] for r in rows),
                failed_hedges=sum(r["failed_hedges"] for r in rows),
                delayed_exits=sum(r["delayed_exits"] for r in rows),
                max_exit_wait_seconds=max(r["max_exit_wait_seconds"] for r in rows),
                skipped_entries=sum(r["skipped_entries"] for r in rows),
                breakeven_fee_multiplier=(
                    summary["gross"] + summary["funding"] - summary["slippage"]
                )
                / summary["fees"]
                if summary["fees"]
                else None,
                folds=[
                    float(sum(r["net"] for r in rows if r["fold"] == fold))
                    for fold in range(1, 5)
                ],
                net_bp_per_trade=1e4 * summary["net"] / summary["entry_notional"]
                if summary["entry_notional"]
                else None,
            )
            report["economic_summary"].append(summary)
    report["ledger_sha256"] = hd.digest(ledger_path)
    report["selection_count"] = dict(
        economic_variants=30,
        cost_scenario_cells=60,
        primary_claims=34,
        quality_versions=2,
        total_economic_cells=120,
        cumulative_primary_claims=68,
    )
    hd.atomic_json(out / "report.json", report)
    hd.atomic_json(
        hd.DATA / "latest-result.json", dict(report=str(out / "report.json"))
    )
    print(f"COMPLETE {out}", flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--prior-report",
        type=Path,
        required=True,
        help="Saved first quality-version report; required to count earlier tests",
    )
    run(parser.parse_args().prior_report)
