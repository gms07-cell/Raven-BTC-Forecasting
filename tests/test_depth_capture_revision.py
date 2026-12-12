"""SYNTHETIC protocol checks; no market files or model fits."""
import copy
import unittest
from unittest.mock import patch
import depth_capture_revision as c
import depth_protocol as p
import depth_data as d


class RevisionTests(unittest.TestCase):
    def test_only_six_capture_run_ids_change(self):
        before=copy.deepcopy(p.config());run='20261205T230000Z-12345678'
        with c.bind(run):
            after=p.config()
            old_feeds=before.pop('feeds');new_feeds=after.pop('feeds')
            self.assertEqual(before,after)
            for key,(folder,old_run) in old_feeds.items():
                self.assertEqual(new_feeds[key],(folder,old_run if key in p.ORIGINAL_FEEDS else run))
            self.assertEqual(len(new_feeds),10)
            self.assertNotIn('depth_timed',str(new_feeds))
            self.assertEqual(sum(map(len,after['primary_pairs'].values())),36)
        self.assertEqual(p.digest(),c.PROTOCOL_SHA)

    def test_restore_on_error_and_reject_changed_protocol(self):
        with self.assertRaises(RuntimeError):
            with c.bind('20261205T230000Z-12345678'):raise RuntimeError('fixture')
        self.assertEqual(p.digest(),c.PROTOCOL_SHA)
        with patch.object(p,'MIN_COVERAGE',.8):
            with self.assertRaises(ValueError):
                with c.bind('20261205T230000Z-12345678'):pass

    def test_wait_precedes_any_inventory_or_market_read(self):
        with c.bind('20261205T230000Z-12345678'),patch.object(d,'inventory',side_effect=AssertionError('No reads')):
            result=d.readiness('/missing',now_us=p.START)
        self.assertEqual(result['status'],'WAITING_FOR_FIXED_WINDOW')
        self.assertEqual(result['market_value_reads'],0)

    def test_later_start_rejected(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        import json
        run='20261206T000001Z-12345678'
        with TemporaryDirectory() as folder:
            root=Path(folder);path=root/f'data/additional/runs/{run}/config.json';path.parent.mkdir(parents=True)
            path.write_text(json.dumps(dict(run_id=run,started_us=p.START+1)))
            with self.assertRaisesRegex(ValueError,'before the fixed window'):c.capture_config(root,run)

    def test_service_class_and_snapshot_are_bound(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        import json,plistlib
        import additional_collector as a
        from additional_routes import routes,STREAM_ROUTES
        run='20261205T233900Z-12345678'
        with TemporaryDirectory() as folder:
            root=Path(folder);capture=root/f'data/additional/runs/{run}';capture.mkdir(parents=True)
            for name in ('additional_collector.py','additional_service.py','additional_validation.py','additional_routes.py','collector_timing.py'):
                (root/name).write_text('SYNTHETIC source hash fixture: '+name)
            service=capture/'service.plist';service.write_bytes(plistlib.dumps({'ProcessType':'Standard'}))
            config=dict(run_id=run,started_us=p.START-1000,max_total_bytes=96*1024**3,disk_reserve_bytes=40*1024**3,
                code_sha256=d.digest(root/'additional_collector.py'),validation_sha256=d.digest(root/'additional_validation.py'),
                service_source_sha256=d.digest(root/'additional_service.py'),service_config_sha256=d.digest(service),
                service_process_type='Standard',dependency_sha256={n:d.digest(root/n) for n in ('additional_routes.py','collector_timing.py')},
                routes=routes(a.BINANCE_STREAMS,a.BYBIT_TOPICS),stream_routes=STREAM_ROUTES)
            (capture/'config.json').write_text(json.dumps(config));c.capture_config(root,run)
            service.write_bytes(plistlib.dumps({'ProcessType':'Background'}))
            with self.assertRaisesRegex(ValueError,'configuration changed'):c.capture_config(root,run)
            config['service_config_sha256']=d.digest(service);(capture/'config.json').write_text(json.dumps(config))
            with self.assertRaisesRegex(ValueError,'wrong scheduling'):c.capture_config(root,run)


if __name__=='__main__':unittest.main()
