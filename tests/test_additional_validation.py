"""Invented messages only: fail closed on false success and incomplete feeds."""
import unittest
import tempfile
from pathlib import Path
from unittest.mock import patch

import additional_collector as a
import additional_validation as v
import additional_quality as q


def ticker(kind="snapshot"):
    return {"type": kind, "data": {"symbol": "BTCUSDT", "markPrice": "100",
            "indexPrice": "100", "openInterest": "10", "fundingRate": "-0.001",
            "nextFundingTime": "1800000000000"}}


def option():
    return {"instrument_name": "BTC-4DEC26-100-C", "base_currency": "BTC",
            "creation_timestamp": 1800000000000, "mark_price": 0.1,
            "mark_iv": 25, "open_interest": 0, "bid_price": None, "ask_price": None}


class Validation(unittest.TestCase):
    def test_audit_refuses_market_columns_before_opening_file(self):
        with patch.object(q.pq, "ParquetFile") as opening:
            with self.assertRaises(ValueError): q.read_metadata("not-opened", ["receipt_us", "payload"])
            with self.assertRaises(ValueError): q.read_metadata("not-opened", ["book"])
            opening.assert_not_called()

    def test_audit_real_fixture_files_is_metadata_only(self):
        import asyncio
        with tempfile.TemporaryDirectory() as tmp:
            store = a.Store(tmp, "fixture", min_free=0)
            t = a.now_us()
            async def write():
                for offset in (0, 1000):
                    await store.put('fixture', 'c', b'{"market_secret":123}', t+offset, 10+offset, source=t+offset, event='snapshot')
                await store.queue.put(None)
                await store.writer()
            asyncio.run(write())
            a.atomic_json(Path(tmp)/'health.json', {'run_id':'fixture','pid':1,'status':'running','updated_us':a.now_us(),
                          'feeds':dict(store.health),'bytes_total':store.total_bytes,'connections':{}})
            result=q.audit(tmp)
            self.assertEqual(result['errors'],[])
            self.assertEqual(result['feeds']['fixture']['rows'],2)
            self.assertEqual(result['feeds']['fixture']['largest_receipt_interval_s'],0.001)
            self.assertNotIn('market_secret',str(result))

    def test_relative_output_status_resolves_absolute_persisted_paths(self):
        import asyncio,os
        with tempfile.TemporaryDirectory() as tmp:
            store=a.Store(tmp,'fixture',min_free=0)
            async def write():
                await store.put('fixture','c',b'{}',a.now_us(),1)
                await store.queue.put(None)
                await store.writer()
            asyncio.run(write())
            a.atomic_json(Path(tmp)/'health.json',{'run_id':'fixture','pid':1,'status':'running','updated_us':a.now_us(),
                          'feeds':dict(store.health),'bytes_total':store.total_bytes,'connections':{}})
            report=a.metadata_status(Path(os.path.relpath(tmp)))
            self.assertEqual(report['persisted']['fixture']['rows_this_run'],1)

    def test_acknowledgements_are_required_for_subscribed_channels(self):
        health={'status':'running','updated_us':40_000_000,'connections':{
            'okx':{'state':'receiving','connected_us':1,'acknowledged_channels':['BTC-USDT:books5']},
            'bybit':{'state':'receiving','connected_us':1}}}
        report=v.inventory_status(health,{},40_000_000)
        self.assertIn('okx: incomplete subscription acknowledgements',report['issues'])
        self.assertIn('bybit: subscription acknowledgement missing',report['issues'])

    def test_empty_or_error_rest_is_not_success(self):
        for feed in ("deribit_BTC_options_summary", "okx_spot_instruments", "bybit_BTCUSDT_settled_funding"):
            for packet in ({}, {"error": "fixture"}, {"result": []}, {"code": "0", "data": []}):
                with self.subTest(feed=feed, packet=packet):
                    with self.assertRaises((ValueError, TypeError, KeyError)):
                        v.rest_structure(feed, packet)

    def test_options_identity_fields_and_legitimate_null_quotes(self):
        result = v.rest_structure("deribit_BTC_options_summary", {"result": [option()]})
        self.assertEqual(result["records"], 1)
        self.assertNotIn("mark_price", {k: val for k, val in result.items() if k != "required_fields_verified"})
        for change in ({"instrument_name": "ETH-4DEC26-100-C"}, {"mark_iv": "nan"}, {"instrument_name": "BTC-PERPETUAL"}):
            with self.assertRaises(ValueError): v.rest_structure("deribit_BTC_options_summary", {"result": [option() | change]})
        with self.assertRaises(ValueError): v.rest_structure("deribit_BTC_options_summary", {"result": [option(), option()]})

    def test_funding_sign_identity_and_time(self):
        packet = {"retCode": 0, "result": {"category": "linear", "list": [{"symbol": "BTCUSDT", "fundingRate": "-0.001", "fundingRateTimestamp": "1800000000000"}]}}
        self.assertEqual(v.rest_structure("bybit_BTCUSDT_settled_funding", packet)["source_us"], 1800000000000000)
        with self.assertRaises(ValueError): v.rest_structure("bybit_ETHUSDT_settled_funding", packet)

    def test_okx_contract_units_must_be_known(self):
        item = {"instId": "BTC-USDT-SWAP", "instType": "SWAP", "tickSz": "0.1", "lotSz": "0.01",
                "ctVal": "0.01", "ctMult": "1", "ctValCcy": "BTC", "ctType": "linear", "settleCcy": "USDT"}
        self.assertTrue(v.rest_structure("okx_swap_instruments", {"code": "0", "data": [item]})["identity_verified"])
        with self.assertRaises(ValueError): v.rest_structure("okx_swap_instruments", {"code": "0", "data": [item | {"ctType": "inverse"}]})

    def test_ticker_snapshot_then_partial_delta(self):
        state = {}
        v.ticker_structure(ticker(), state)
        result = v.ticker_structure({"type": "delta", "data": {"symbol": "BTCUSDT", "markPrice": "101"}}, state)
        self.assertEqual(result["fields_present_this_message"], ["markPrice"])
        self.assertEqual(set(result["required_fields_verified"]), v.TICKER_FIELDS)

    def test_ticker_missing_snapshot_or_field_fails(self):
        with self.assertRaises(ValueError): v.ticker_structure(ticker("delta"), {})
        p = ticker(); del p["data"]["fundingRate"]
        with self.assertRaises(ValueError): v.ticker_structure(p, {})
        state = {}; v.ticker_structure(ticker(), state)
        p = ticker("delta");p["data"]["openInterest"] = "nan"
        with self.assertRaises(ValueError): v.ticker_structure(p, state)
        self.assertFalse(state["snapshot_verified"])

    def test_bad_book_payload_cannot_leave_valid_state(self):
        b = a.Book()
        p = {"type": "snapshot", "data": {"u": 1, "seq": 1, "b": [["100", "2"]], "a": [["101", "3"]]}}
        b.apply(p)
        p["data"]["a"] = [["nan", "3"]]
        with self.assertRaises(ValueError): b.apply(p)
        self.assertFalse(b.valid)

    def test_missing_feed_is_visible_in_inventory(self):
        report = v.inventory_status({"status": "running", "updated_us": 100}, {}, 100)
        self.assertFalse(report["all_expected_operational"])
        self.assertEqual(report["feeds"]["binance_btcusdt@depth20@100ms"]["status"], "missing")

    def test_quiet_liquidations_are_not_missing_quotes(self):
        health = {"status": "running", "updated_us": 100, "connections": {"bybit": {"state": "receiving"}}}
        report = v.inventory_status(health, {}, 100)
        self.assertEqual(report["feeds"]["bybit_allLiquidation.BTCUSDT"]["status"], "no_events_yet")

    def test_missing_prediction_outcome_snapshot_is_reported(self):
        health = {"status": "running", "updated_us": 40_000_000, "connections": {
            "polymarket": {"state": "receiving", "expected_outcomes": 2, "outcome_snapshots_seen": 1, "connected_us": 1}}}
        report = v.inventory_status(health, {}, 40_000_000)
        self.assertEqual(report["prediction_initial_snapshots_missing"], 1)
        self.assertIn("polymarket: missing initial outcome snapshots", report["issues"])

    def test_prediction_selection_excludes_disabled_expired_and_duplicate_outcomes(self):
        market = {"id": "1", "endDate": a.datetime.fromtimestamp(1800000300, a.timezone.utc).isoformat(), "clobTokenIds": ["1", "2"]}
        for change in ({"acceptingOrders": False}, {"enableOrderBook": False}, {"active": False}, {"clobTokenIds": ["1", "1"]}):
            self.assertEqual(a.select_markets([{"title": "Bitcoin", "markets": [market | change]}],1800000000), [])
        self.assertEqual(a.select_markets([{"title": "Bitcoin", "markets": [market]}],1800000300), [])


if __name__ == "__main__":
    unittest.main()
