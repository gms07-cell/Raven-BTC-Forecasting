"""Ingress structure/identity checks and payload-free source inventory.

These functions inspect incoming messages inside the collector, never saved
holdout files. Diagnostics expose field names and counts, never market values.
"""
from decimal import Decimal, InvalidOperation


TICKER_FIELDS = {"markPrice", "indexPrice", "openInterest", "fundingRate", "nextFundingTime"}


def finite(value, *, nonnegative=False):
    try:
        result = Decimal(str(value))
    except (InvalidOperation, ValueError):
        raise ValueError("invalid numeric field") from None
    if not result.is_finite() or nonnegative and result < 0:
        raise ValueError("invalid numeric field")
    return result


def require_fields(item, required):
    if not isinstance(item, dict) or not required <= item.keys():
        raise ValueError("missing required fields")


def rest_structure(feed, packet):
    """Reject HTTP-success error/empty/wrong-instrument bodies; no value output."""
    if not isinstance(packet, dict) or packet.get("error"):
        raise ValueError("provider error")
    if feed == "deribit_BTC_options_summary":
        items = packet.get("result")
        required = {"instrument_name", "base_currency", "creation_timestamp",
                    "mark_price", "mark_iv", "open_interest", "bid_price", "ask_price"}
        if not isinstance(items, list) or not items:
            raise ValueError("empty option response")
        identities = set()
        for item in items:
            require_fields(item, required)
            name = item["instrument_name"]
            if not isinstance(name, str) or not name.startswith("BTC-") or name.split("-")[-1] not in {"C", "P"} or item["base_currency"] != "BTC":
                raise ValueError("wrong options identity")
            if name in identities:
                raise ValueError("duplicate option identity")
            identities.add(name)
            for key in ("mark_price", "mark_iv", "open_interest", "bid_price", "ask_price"):
                # Null bids/asks are legitimate in illiquid option contracts.
                if item[key] is not None:
                    finite(item[key], nonnegative=True)
            if int(item["creation_timestamp"]) <= 0:
                raise ValueError("invalid timestamp")
        source = min(int(i["creation_timestamp"]) for i in items) * 1000
    elif feed.startswith("okx_") and feed.endswith("_instruments"):
        items = packet.get("data")
        swap = feed == "okx_swap_instruments"
        expected = "BTC-USDT-SWAP" if swap else "BTC-USDT"
        required = {"instId", "instType", "tickSz", "lotSz"} | ({"ctVal", "ctMult", "ctValCcy", "ctType", "settleCcy"} if swap else {"baseCcy", "quoteCcy"})
        if packet.get("code") != "0" or not isinstance(items, list) or len(items) != 1:
            raise ValueError("invalid instrument response")
        item = items[0]; require_fields(item, required)
        if item["instId"] != expected or item["instType"] != ("SWAP" if swap else "SPOT"):
            raise ValueError("wrong instrument identity")
        if swap:
            if item["ctType"] != "linear" or item["settleCcy"] != "USDT" or item["ctValCcy"] not in {"BTC", "USDT"}:
                raise ValueError("incompatible contract units")
            for key in ("ctVal", "ctMult"):
                if finite(item[key]) <= 0: raise ValueError("invalid contract multiplier")
        elif item["baseCcy"] != "BTC" or item["quoteCcy"] != "USDT":
            raise ValueError("wrong quote/base currency")
        for key in ("tickSz", "lotSz"):
            if finite(item[key]) <= 0: raise ValueError("invalid increment")
        source = None
    elif feed.startswith("bybit_") and feed.endswith("_settled_funding"):
        result = packet.get("result", {})
        if not isinstance(result, dict):
            raise ValueError("invalid funding result shape")
        items = result.get("list")
        required = {"symbol", "fundingRate", "fundingRateTimestamp"}
        if packet.get("retCode") != 0 or result.get("category") != "linear" or not isinstance(items, list) or len(items) != 1:
            raise ValueError("invalid funding response")
        item = items[0]; require_fields(item, required)
        if item["symbol"] != feed.split("_")[1]:
            raise ValueError("wrong funding symbol")
        finite(item["fundingRate"])  # Negative funding is legitimate.
        source = int(item["fundingRateTimestamp"]) * 1000
        if source <= 0: raise ValueError("invalid funding timestamp")
    else:
        raise ValueError("unknown REST identity")
    return {"records": len(items), "required_fields_verified": sorted(required),
            "source_us": source, "identity_verified": True}


def ticker_structure(packet, state):
    """Deltas may omit unchanged fields, but each connection needs a snapshot."""
    data = packet["data"]
    kind = packet["type"]
    previous = state.get("snapshot_verified", False)
    state["snapshot_verified"] = False
    if kind == "snapshot":
        state.clear()
        require_fields(data, TICKER_FIELDS | {"symbol"})
    elif kind != "delta" or not previous:
        raise ValueError("ticker needs initial snapshot")
    for key in TICKER_FIELDS & data.keys():
        if key == "nextFundingTime":
            if int(data[key]) <= 0: raise ValueError("invalid funding time")
        else:
            finite(data[key], nonnegative=key != "fundingRate")
    state["snapshot_verified"] = True
    return {"records": 1, "required_fields_verified": sorted(TICKER_FIELDS),
            "fields_present_this_message": sorted(TICKER_FIELDS & data.keys()),
            "initial_snapshot_verified": True}


def expected_inventory():
    """Cadence allowances are operational, not research freshness thresholds."""
    result = {}
    for stream in ("btcusdt@depth20@100ms", "ethusdt@bookTicker", "ethusdt@aggTrade", "ethbtc@bookTicker", "usdcusdt@bookTicker"):
        result["binance_" + stream] = ("binance", 120 if stream.startswith("usdc") else 60)
    for topic in ("orderbook.50.BTCUSDT", "orderbook.1.ETHUSDT", "publicTrade.ETHUSDT", "tickers.BTCUSDT", "tickers.ETHUSDT"):
        result["bybit_" + topic] = ("bybit", 60)
    for symbol in ("BTCUSDT", "ETHUSDT"):
        result["bybit_allLiquidation." + symbol] = ("bybit", None)
        result["bybit_" + symbol + "_settled_funding"] = ("bybit_" + symbol + "_settled_funding", 960)
    for instrument in ("BTC-USDT", "BTC-USDT-SWAP"):
        for stream in ("books5", "trades"):
            result["okx_" + instrument + "_" + stream] = ("okx", 60)
    for feed in ("okx_spot_instruments", "okx_swap_instruments"):
        result[feed] = (feed, 3660)
    result["deribit_BTC_options_summary"] = ("deribit_BTC_options_summary", 180)
    result["polymarket_catalogue"] = ("polymarket_discovery", 120)
    result["polymarket_subscription_manifest"] = ("polymarket_discovery", 120)
    for event in ("book", "price_change", "last_trade_price"):
        result["polymarket_" + event] = ("polymarket", None)
    return result


def inventory_status(health, persisted, now):
    status = {}
    for feed, (connection, max_age) in expected_inventory().items():
        saved = persisted.get(feed)
        state = health.get("connections", {}).get(connection, {})
        if saved is None:
            result = "no_events_yet" if max_age is None and state.get("state") == "receiving" else "missing"
        elif not saved["all_latest_valid"]:
            result = "invalid_latest"
        elif saved["age_s"] < 0 or max_age is not None and saved["age_s"] > max_age:
            result = "stale"
        else:
            result = "persisted" if max_age is not None else "event_feed_persisted"
        if state.get("state") in {"retrying", "reconnecting", "provider_error", "schema_error", "no_eligible_contracts"}:
            result = state["state"]
        status[feed] = {"status": result, "age_s": None if saved is None else saved["age_s"],
                        "allowance_s": max_age}
    poly = health.get("connections", {}).get("polymarket", {})
    missing = poly.get("expected_outcomes", 0) - poly.get("outcome_snapshots_seen", 0)
    snapshot_age = (now - poly.get("connected_us", now)) / 1e6
    issues = [feed + ": " + s["status"] for feed, s in status.items() if s["status"] not in {"persisted", "event_feed_persisted", "no_events_yet"}]
    if missing > 0 and snapshot_age > 30:
        issues.append("polymarket: missing initial outcome snapshots")
    bybit = health.get("connections", {}).get("bybit", {})
    if bybit.get("state") == "receiving" and not bybit.get("subscription_confirmed") and (now - bybit.get("connected_us", now)) / 1e6 > 30:
        issues.append("bybit: subscription acknowledgement missing")
    okx = health.get("connections", {}).get("okx", {})
    if okx.get("state") == "receiving" and len(okx.get("acknowledged_channels", [])) != 4 and (now - okx.get("connected_us", now)) / 1e6 > 30:
        issues.append("okx: incomplete subscription acknowledgements")
    if health.get("status") != "running" or not 0 <= (now - health.get("updated_us", 0)) / 1e6 < 15:
        issues.append("collector heartbeat is not current/running")
    return {"feeds": status, "issues": issues, "all_expected_operational": not issues,
            "prediction_initial_snapshots_missing": missing}
