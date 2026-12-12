"""Invented, deterministic teaching data. Never market evidence or collector output.

Uses the production parser, observer and Parquet writer to exercise the actual
saved schema. The artificial relation is deliberately constructed: the perpetual
buy/sell direction precedes the spot movement. Recovering it proves nothing
about Bitcoin; it is a way to check that the experiment machinery works.
"""
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np

import collector as c
from research import Plan, SECOND, save_json


def make_example(root, seconds=900, seed=7):
    root = Path(root)
    if root.exists():
        raise FileExistsError("fixture capture directory already exists")
    if type(seconds) is not int or seconds < 600:
        raise ValueError("example needs at least 600 seconds")
    start = 1_800_000_000 * SECOND
    plan = Plan("synthetic-strategy-example", start, start + seconds * SECOND, synthetic=True)
    run = root / "runs" / plan.run_id
    run.mkdir(parents=True)
    rng = np.random.default_rng(seed)
    directions = rng.choice([-1, 1], size=seconds + 1)
    spot = rng.choice([-1, 1], size=seconds + 1)
    noise = rng.normal(0, 0.1, size=seconds + 1)
    log_mid = np.log(100.0)
    health = {f.name: c.StreamHealth() for f in c.BYBIT_FEEDS}
    all_rows = {f.name: [] for f in c.BYBIT_FEEDS}
    events = []
    for i in range(seconds + 1):
        if i:
            # Deliberately invented one-second lead plus irrelevant price noise.
            log_mid += (0.8 * directions[i - 1] + noise[i]) / 10000
        mid = float(np.exp(log_mid))
        for feed in c.BYBIT_FEEDS:
            ts = start + i * SECOND
            exchange_ms = ts // 1000 - 50
            if feed.stream == "bookTicker":
                values = [f"{mid - 0.001:.8f}", f"{mid + 0.001:.8f}", "1.2", "0.8"]
                bid, ask, bq, aq = values
                if feed.venue == "binance_spot":
                    packet = dict(s=c.SYMBOL, u=i+1, b=bid, a=ask, B=bq, A=aq)
                else:
                    packet = dict(topic="orderbook.1.BTCUSDT", type="snapshot", ts=exchange_ms, cts=exchange_ms,
                                  data=dict(s=c.SYMBOL, u=i+1, seq=i+1, b=[[bid, bq]], a=[[ask, aq]]))
            elif feed.stream == "aggTrade":
                packet = dict(e="aggTrade", s=c.SYMBOL, E=exchange_ms, T=exchange_ms,
                              a=i+1, f=i+1, l=i+1, p=str(mid), q="1.0", m=bool(spot[i] < 0))
            else:
                packet = dict(topic="publicTrade.BTCUSDT", type="snapshot", ts=exchange_ms,
                              data=[dict(T=exchange_ms, s=c.SYMBOL, S="Buy" if directions[i] > 0 else "Sell",
                                         v="1.0", p=str(mid), i=f"fixture-{i}", seq=i+1, BT=False, RPI=False)])
            rows = c.interpret_frames(feed, json.dumps(packet), ts, plan.run_id, 1)
            all_rows[feed.name].extend(c.observe(row, health[feed.name]) for row in rows)
            if i == 0:
                events.append(dict(feed=feed.name, event="first_valid", ts_local=ts,
                                   first_local=ts, connection_id=1, preceding_local=None))
    for feed in c.BYBIT_FEEDS:
        entries = [(row, None) for row in all_rows[feed.name]]
        for group in c.partition_entries(entries):
            c.save_group(root, group)
        health[feed.name].written = health[feed.name].accepted
        health[feed.name].last_written_local = start + seconds * SECOND
    save_json(run / "config.json", dict(feeds=[asdict(f) for f in c.BYBIT_FEEDS], synthetic=True))
    save_json(run / "health.json", dict(streams={name: asdict(h) for name, h in health.items()}))
    (run / "events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
    save_json(root / "example_plan.json", asdict(plan))
    (root / "SYNTHETIC.txt").write_text("Invented teaching fixture. Not live data or evidence of predictive performance.\n")
    return plan
