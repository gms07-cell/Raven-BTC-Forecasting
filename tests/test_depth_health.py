"""Synthetic-only operational audit checks; no live values or model fits."""
from pathlib import Path
import json
import tempfile
import time
import unittest
from unittest.mock import patch
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import additional_collector as a
import depth_health as h
import depth_protocol as p
import depth_data as d

START=p.PROTECTED_END+3600*p.SECOND


def rows(feed,times,**kw):
    result=[]
    for i,t in enumerate(times):
        row={'feed':Path(p.FEEDS[feed][0]).name,'run_id':p.ADDITIONAL_RUN,'receipt_us':int(t),
            'mono_ns':int(t)*1000,'source_us':None if feed in ('spot_depth','eth_spot_quote') else int(t),
            'connection':'invented','valid':True,'flags':'','sequence':str(i),'event_type':'snapshot',
            'payload':b'FORBIDDEN FIXTURE MARKET PAYLOAD','book':b'FORBIDDEN FIXTURE BOOK'}
        row.update(kw);result.append(row)
    return pa.Table.from_pylist(result,schema=a.SCHEMA)


def save(root,feed,table):
    t=table['receipt_us'].to_numpy();stamp=h.iso(int(t.min()))[:13].replace('T','/')
    path=Path(root)/p.FEEDS[feed][0]/stamp/'fixture.parquet';path.parent.mkdir(parents=True,exist_ok=True)
    pq.write_table(table,path);s=path.stat()
    return {'path':str(path.relative_to(root)),'min_us':int(t.min()),'max_us':int(t.max()),
        'rows':len(table),'bytes':s.st_size,'mtime_ns':s.st_mtime_ns}


class DepthHealthTests(unittest.TestCase):
    def test_scope_protects_both_windows_and_future(self):
        h.check_scope(START,START+10*p.SECOND)
        for a,b in [(p.PROTECTED_END-p.SECOND,START),(START,p.END+p.SECOND)]:
            with self.assertRaises(PermissionError):h.check_scope(a,b)
        with patch.object(h.time,'time_ns',return_value=START*1000):
            with self.assertRaises(ValueError):h.check_scope(START,START+p.SECOND)

    def test_projection_never_decodes_payload_book_or_prices(self):
        with tempfile.TemporaryDirectory() as root:
            item=save(root,'spot_depth',rows('spot_depth',[START,START+p.SECOND]))
            original=pq.ParquetFile.read;seen=[]
            def guarded(pf,columns=None,**kw):
                self.assertIsNotNone(columns);self.assertFalse({'payload','book','price'}&set(columns))
                seen.extend(columns);return original(pf,columns=columns,**kw)
            with patch.object(pq.ParquetFile,'read',guarded):
                table=h.read_metadata(root,item,'spot_depth');self.assertEqual(len(table),2)
                with self.assertRaises(PermissionError):h.read_metadata(root,item,'spot_depth',['payload'])
            self.assertIn('receipt_us',seen)

    def test_file_guard_identity_and_immutability(self):
        with tempfile.TemporaryDirectory() as root:
            item=save(root,'spot_depth',rows('spot_depth',[p.PROTECTED_END-1,START]))
            with patch.object(pq.ParquetFile,'read',side_effect=AssertionError('read')):
                with self.assertRaises(PermissionError):h.read_metadata(root,item,'spot_depth')
        with tempfile.TemporaryDirectory() as root:
            item=save(root,'spot_depth',rows('spot_depth',[START],run_id='wrong'))
            with self.assertRaises(ValueError):h.read_metadata(root,item,'spot_depth')
            with self.assertRaises(ValueError):h.read_metadata(root,{**item,'bytes':item['bytes']+1},'spot_depth')

    def test_wall_clock_mask_preserves_gap_lengths(self):
        grid=START+np.arange(100)*p.SECOND;valid=np.ones(100,bool);valid[10:30]=False
        s=h.mask_summary(grid,valid);self.assertEqual(s['metadata_qualified_seconds'],80)
        self.assertEqual(s['largest_unavailable_seconds'],20)
        self.assertEqual(s['largest_unavailable_intervals'][0]['start_us'],int(grid[10]))
        with self.assertRaises(ValueError):h.mask_summary(grid[::2],valid[::2])

    def test_owned_rows_not_double_counted_and_long_gap_is_retained(self):
        z=h.new_counts();t1=rows('spot_depth',[START,START+p.SECOND])
        h.accumulate(z,t1,'spot_depth',START,START+300*p.SECOND)
        t2=rows('spot_depth',[START+900*p.SECOND,START+901*p.SECOND])
        h.accumulate(z,t2,'spot_depth',START+900*p.SECOND,START+1200*p.SECOND)
        self.assertEqual(z['rows'],4);self.assertEqual(z['largest_receipt_interval_s'],899)
        self.assertEqual(z['wall_monotonic_jumps_over_100ms'],0)

    def test_source_age_flags_and_aggregate_gap_counts(self):
        tab=rows('eth_spot_trade',[START,START+p.SECOND]);items=tab.to_pylist()
        items[1].update(source_us=START-3*p.SECOND,flags='storage_backpressure',sequence='5')
        z=h.new_counts();h.accumulate(z,pa.Table.from_pylist(items,schema=a.SCHEMA),'eth_spot_trade',START,START+2*p.SECOND)
        self.assertEqual(z['source_over_2s_rows'],1);self.assertEqual(z['bad_metadata_rows'],1)
        self.assertEqual(z['missing_aggregate_ids'],4);self.assertEqual(z['flags']['storage_backpressure'],1)

    def test_all_ten_synthetic_feeds_and_no_market_projection(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);n=660;end=START+n*p.SECOND;plan=root/'.runtime/research-plan.json'
            plan.parent.mkdir();plan.write_text('invented plan')
            config=root/'data/additional/runs'/p.ADDITIONAL_RUN/'config.json';config.parent.mkdir(parents=True)
            config.write_text(json.dumps({'started_us':START}))
            for feed,(folder,run) in p.FEEDS.items():
                if feed in p.ORIGINAL_FEEDS:
                    from collector import SCHEMAS
                    venue,symbol,stream=Path(folder).parts[-3:];items=[]
                    for i in range(n):
                        t=START+i*p.SECOND;item={'run_id':run,'venue':venue,'symbol':symbol,'stream':stream,
                            'ts_local':t,'ts_exchange':None if feed=='spot_quote' else t,'ts_transaction':None,
                            'connection_id':1,'id_status':'forward','quote_status':'normal','missing_agg_ids':0}
                        items.append(item)
                    tab=pa.Table.from_pylist(items,schema=SCHEMAS[stream]);stamp=h.iso(START)[:13].replace('T','/')
                    path=root/folder/stamp/'fixture.parquet';path.parent.mkdir(parents=True);pq.write_table(tab,path)
                else:
                    step=p.STEP if feed.endswith('depth') else p.SECOND
                    save(root,feed,rows(feed,range(START,end,step)))
            original=pq.ParquetFile.read
            def guarded(pf,columns=None,**kw):
                self.assertIsNotNone(columns);self.assertFalse({'payload','book','price','bid_px','qty'}&set(columns))
                return original(pf,columns=columns,**kw)
            with patch.object(p,'PLAN_SHA',d.digest(plan)),patch.object(pq.ParquetFile,'read',guarded):
                result=h.audit(root,START,end)
            common=result['common']['all_ten_with_34s_history_and_30s_target_timing_buffers']
            self.assertEqual(common['metadata_qualified_seconds'],n-34-30)
            self.assertEqual(result['feeds']['spot_depth']['rows'],n*4)
            self.assertEqual(result['feeds']['eth_spot_trade']['rows'],n)
            self.assertEqual(result['market_value_columns_read'],[]);self.assertEqual(result['real_fits'],0)
            self.assertEqual(result['e011_development_seconds_elapsed'],0)


if __name__=='__main__':unittest.main()
