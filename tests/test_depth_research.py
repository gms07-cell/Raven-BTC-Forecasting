"""E011 synthetic-only tests. Never open saved live values or fit a real model."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import depth_protocol as p
import depth_features as f
import depth_data as d
import depth_research as e
import additional_collector as collector


def book(scale=1.,mid=100.):
    bids=[[str(mid-.01-i*.01),str(scale*(i+1))] for i in range(20)]
    asks=[[str(mid+.01+i*.01),str(i+1)] for i in range(20)]
    return {'bids':bids,'asks':asks}


def extra_row(feed,ts=None,payload=None,**kw):
    ts=p.START+p.SECOND if ts is None else ts
    row=dict(feed=Path(p.FEEDS[feed][0]).name,run_id=p.ADDITIONAL_RUN,connection='fixture',
        receipt_us=ts,mono_ns=ts*1000,source_us=None if feed in ('spot_depth','eth_spot_quote') else ts,
        valid=True,flags='',sequence='1',event_type='snapshot',payload=json.dumps(payload or {}).encode(),book=None)
    row.update(kw);return row


def depth_row(feed,ts,scale=1.,seq=1,**kw):
    b=book(scale)
    if feed=='spot_depth':raw={'stream':'btcusdt@depth20@100ms','data':{'lastUpdateId':seq,**b}}
    else:raw={'topic':'orderbook.50.BTCUSDT','type':'snapshot','data':{'s':'BTCUSDT','u':seq,'seq':seq,'b':b['bids'],'a':b['asks']}}
    return extra_row(feed,ts,raw,sequence=str(seq),book=json.dumps(b).encode() if feed=='perp_depth' else None,**kw)


def table(rows):return pa.Table.from_pylist(rows,schema=collector.SCHEMA)


class ProtocolTests(unittest.TestCase):
    def test_dates_models_and_count(self):
        self.assertEqual(p.iso(p.START),'2026-12-06T00:00:00+00:00')
        self.assertEqual(p.iso(p.END),'2026-12-10T00:00:00+00:00')
        self.assertEqual(p.iso(p.RESERVED_END),'2026-12-11T00:00:00+00:00')
        self.assertEqual(len(p.models()),9);self.assertEqual(sum(len(p.pairs(h)) for h in p.HORIZONS),36)
        self.assertEqual(p.config()['planned_learned_fits'],54)
        for h in p.HORIZONS:self.assertEqual(len(p.pairs(h)),len(set(p.pairs(h))))
        self.assertGreater(p.START,p.PROTECTED_END)

    def test_waiting_never_opens_data_or_attempt(self):
        with patch.object(Path,'read_text',side_effect=AssertionError('opened data')),patch.object(pq,'ParquetFile',side_effect=AssertionError('opened data')):
            z=d.readiness('/not/a/real/path',now_us=p.START)
            self.assertEqual(z['status'],'WAITING_FOR_FIXED_WINDOW')
            with self.assertRaises(RuntimeError):e.check_wait(p.END)
        with tempfile.TemporaryDirectory() as tmp,patch.object(e,'check_wait',side_effect=RuntimeError('wait')):
            out=Path(tmp)/'results'
            with self.assertRaises(RuntimeError):e.run(tmp,Path(tmp)/'absent.json',out)
            self.assertFalse(out.exists())

    def test_coverage_every_day_and_block_counts(self):
        grid=np.arange(p.START,p.END,p.SECOND);ok=np.ones(len(grid),bool)
        self.assertTrue(d.coverage(grid,ok)['passes'])
        ok[100:1010]=False
        z=d.coverage(grid,ok);self.assertFalse(z['passes']);self.assertEqual(z['days'][0]['largest_shared_gap_seconds'],910)
        ok[:]=True;ok[:9000]=False
        self.assertLess(d.coverage(grid,ok)['days'][0]['coverage_fraction'],.9)
        with self.assertRaises(ValueError):d.coverage(grid[::2],ok[::2])

    def test_fold_purge_and_reserved_day(self):
        for a,b in p.FOLDS:
            t=np.arange(a-35*p.SECOND,b+35*p.SECOND,p.SECOND)
            train=t+30*p.SECOND<a;valid=(t>=a)&(t+30*p.SECOND<b)
            self.assertLess((t[train]+30*p.SECOND).max(),t[valid].min())
            self.assertLess((t[valid]+30*p.SECOND).max(),b)
        self.assertEqual(p.FOLDS[-1][1],p.END)


class GuardTests(unittest.TestCase):
    def write(self,root,feed,rows):
        path=Path(root)/p.FEEDS[feed][0]/'2026-12-06/00/fixture.parquet';path.parent.mkdir(parents=True)
        pq.write_table(table(rows),path)
        t=[x['receipt_us'] for x in rows]
        return {'path':str(path.relative_to(root)),'min_us':min(t),'max_us':max(t),'sha256':d.digest(path)}

    def test_old_holdout_boundary_rejected_before_value_decode(self):
        with tempfile.TemporaryDirectory() as root:
            item=self.write(root,'spot_depth',[depth_row('spot_depth',p.PROTECTED_END-1),depth_row('spot_depth',p.START)])
            with patch.object(pq.ParquetFile,'read',side_effect=AssertionError('decoded values')):
                with self.assertRaises(PermissionError):d.guarded_read(root,item,'spot_depth')

    def test_reserved_boundary_rejected_before_value_decode(self):
        with tempfile.TemporaryDirectory() as root:
            item=self.write(root,'spot_depth',[depth_row('spot_depth',p.END-1),depth_row('spot_depth',p.END)])
            with patch.object(pq.ParquetFile,'read',side_effect=AssertionError('decoded values')):
                with self.assertRaises(PermissionError):d.guarded_read(root,item,'spot_depth')

    def test_old_source_rejected_before_value_decode(self):
        with tempfile.TemporaryDirectory() as root:
            item=self.write(root,'perp_depth',[depth_row('perp_depth',p.START+p.SECOND,source_us=p.PROTECTED_END-1)])
            with patch.object(pq.ParquetFile,'read',side_effect=AssertionError('decoded values')):
                with self.assertRaises(PermissionError):d.guarded_read(root,item,'perp_depth')

    def test_nested_old_trade_time_rejected_before_full_decode(self):
        for old_time in (p.PROTECTED_END-1000,p.END):
            with self.subTest(old_time=old_time),tempfile.TemporaryDirectory() as root:
                raw={'stream':'ethusdt@aggTrade','data':{'T':old_time//1000,'p':'999.','q':'9.'}}
                item=self.write(root,'eth_spot_trade',[extra_row('eth_spot_trade',payload=raw)])
                real=pq.ParquetFile.read;calls=[]
                def safe(pf,*args,**kwargs):
                    calls.append(kwargs.get('columns'))
                    if kwargs.get('columns')!=['payload']:raise AssertionError('Full market read')
                    return real(pf,*args,**kwargs)
                with patch.object(pq.ParquetFile,'read',safe),patch.object(json,'loads',side_effect=AssertionError('Market JSON decode')):
                    with self.assertRaises(PermissionError):d.guarded_read(root,item,'eth_spot_trade')
                self.assertEqual(calls,[['payload']])

    def test_malformed_trade_timestamp_fails_closed(self):
        with tempfile.TemporaryDirectory() as root:
            item=self.write(root,'eth_spot_trade',[extra_row('eth_spot_trade',payload={'T':'not-an-integer'})])
            with self.assertRaises(PermissionError):d.guarded_read(root,item,'eth_spot_trade')

    def test_one_missing_timestamp_in_multi_trade_packet_fails_closed(self):
        with tempfile.TemporaryDirectory() as root:
            raw={'topic':'publicTrade.ETHUSDT','data':[{'i':'one','T':(p.START+p.SECOND)//1000},{'i':'two'}]}
            item=self.write(root,'eth_perp_trade',[extra_row('eth_perp_trade',payload=raw)])
            with patch.object(json,'loads',side_effect=AssertionError('Decoded values')):
                with self.assertRaises(PermissionError):d.guarded_read(root,item,'eth_perp_trade')

    def test_safe_read_hash_identity_and_metadata_projection(self):
        with tempfile.TemporaryDirectory() as root:
            item=self.write(root,'spot_depth',[depth_row('spot_depth',p.START+p.SECOND)])
            self.assertEqual(d.guarded_read(root,item,'spot_depth').num_rows,1)
            with self.assertRaises(PermissionError):d.guarded_read(root,item,'spot_depth',['payload'])
            with self.assertRaises(ValueError):d.guarded_read(root,{**item,'sha256':'wrong'},'spot_depth')
            with self.assertRaises(PermissionError):d.guarded_read(root,item,'perp_depth')
        with tempfile.TemporaryDirectory() as root:
            item=self.write(root,'spot_depth',[depth_row('spot_depth',p.START+p.SECOND,run_id='unreviewed-run')])
            with self.assertRaises(ValueError):d.guarded_read(root,item,'spot_depth')

    def test_new_file_does_not_make_release_mutable(self):
        with tempfile.TemporaryDirectory() as root:
            path=Path(root)/'release.json';d.save_new(path,{'one':1})
            with self.assertRaises(FileExistsError):d.save_new(path,{'one':2})


class FeatureTests(unittest.TestCase):
    def test_depth_arithmetic(self):
        b=book(2);v=f.depth_vector(b['bids'],b['asks'])
        np.testing.assert_allclose(v[:3],1/3)
        self.assertAlmostEqual(v[3],15/210);self.assertAlmostEqual(v[4],15/210)
        self.assertAlmostEqual(v[5],19.);self.assertAlmostEqual(v[6],19.)
        self.assertAlmostEqual(v[7],np.log(630));self.assertEqual(v[8],420);self.assertEqual(v[9],210)

    def test_depth_rejects_thin_crossed_unsorted_and_negative(self):
        b=book()
        for bids,asks in [(b['bids'][:19],b['asks']),(b['bids'][::-1],b['asks']),([['101','1']]+b['bids'][1:],b['asks']),([b['bids'][0][0:1]+['0']]+b['bids'][1:],b['asks'])]:
            with self.assertRaises(ValueError):f.depth_vector(bids,asks)

    def test_causal_and_depth_age_at_prediction(self):
        start=p.START;grid=start+np.arange(8)*p.STEP
        rows=[depth_row('spot_depth',start),depth_row('spot_depth',start+p.SECOND,scale=2,seq=2)]
        z=f.depth_grid(table(rows),'spot_depth',grid)
        self.assertEqual(z[0,2],0);self.assertTrue(np.isnan(z[3]).all());self.assertAlmostEqual(z[4,2],1/3)
        rows[1]=depth_row('spot_depth',start+p.SECOND,scale=3,seq=2)
        zz=f.depth_grid(table(rows),'spot_depth',grid)
        np.testing.assert_array_equal(z[:4],zz[:4])
        ix=f.selected_indices([start],[start-400_000],[True],[start+200_000],500_000)
        self.assertEqual(ix[0],-1)

    def test_invalid_and_ambiguous_updates_never_resurrect_old_book(self):
        t=p.START;rows=[depth_row('spot_depth',t),depth_row('spot_depth',t+100_000,scale=2,seq=2,valid=False)]
        self.assertTrue(np.isnan(f.depth_grid(table(rows),'spot_depth',[t+200_000])).all())
        rows=[depth_row('spot_depth',t),depth_row('spot_depth',t,scale=2,seq=2)]
        self.assertTrue(np.isnan(f.depth_grid(table(rows),'spot_depth',[t])).all())

    def test_perp_saved_book_identity_and_source_age(self):
        t=p.START+p.SECOND;row=depth_row('perp_depth',t,scale=2)
        self.assertAlmostEqual(f.depth_grid(table([row]),'perp_depth',[t])[0,2],1/3)
        row['source_us']=t-600_000
        self.assertTrue(np.isnan(f.depth_grid(table([row]),'perp_depth',[t])).all())

    def test_history_is_path_sensitive_and_strictly_backward(self):
        a=np.tile(f.depth_vector(**book()),(80,1));b=a.copy()
        a[37:40,8]=100.;b[36:39,8]=100.
        x=f.depth_history(a,'spot');y=f.depth_history(b,'spot')
        self.assertEqual(a[40,8],b[40,8])
        self.assertNotEqual(x['spot_history_late_minus_early_change_1s'][40],y['spot_history_late_minus_early_change_1s'][40])
        b=a.copy();b[50:]*=2;z=f.depth_history(b,'spot')
        for k in x:np.testing.assert_array_equal(x[k][:50],z[k][:50])
        a[40]=np.nan;z=f.depth_history(a,'spot')
        self.assertTrue(np.isnan(z['spot_history_signed_depth_change_5s'][55]))

    def test_wrapped_eth_spot_and_perp_quotes(self):
        t=p.START+p.SECOND
        raw={'stream':'ethusdt@bookTicker','data':{'s':'ETHUSDT','b':'100','a':'102','B':'2','A':'1'}}
        q=f.eth_quote(table([extra_row('eth_spot_quote',t,raw)]),'eth_spot_quote',[t])
        np.testing.assert_array_equal(q,[[100,102,2,1]])
        raw={'topic':'orderbook.1.ETHUSDT','type':'snapshot','data':{'s':'ETHUSDT','b':[['100','2']],'a':[['102','1']]}}
        q=f.eth_quote(table([extra_row('eth_perp_quote',t,raw)]),'eth_perp_quote',[t])
        np.testing.assert_array_equal(q,[[100,102,2,1]])

    def test_eth_trade_dedup_actual_event_age_and_side(self):
        t=p.START+5*p.SECOND;grid=p.START+np.arange(45)*p.SECOND
        raw={'stream':'ethusdt@aggTrade','data':{'e':'aggTrade','s':'ETHUSDT','a':7,'T':t//1000,'m':True,'p':'100','q':'2'}}
        a=extra_row('eth_spot_trade',t,raw);flows,good=f.eth_trades(table([a,a]),'eth_spot_trade',grid)
        self.assertEqual(flows[5][7],-1);self.assertTrue(good[5])
        raw['data']['T']=(t-3*p.SECOND)//1000
        flows,good=f.eth_trades(table([extra_row('eth_spot_trade',t,raw)]),'eth_spot_trade',grid)
        self.assertFalse(good[5]);self.assertEqual(flows[5][7],0)

    def test_eth_perp_flow_is_dimensionless_and_validates_instrument(self):
        t=p.START+5*p.SECOND;grid=p.START+np.arange(45)*p.SECOND
        raw={'topic':'publicTrade.ETHUSDT','data':[{'s':'ETHUSDT','T':t//1000,'i':'id','S':'Buy','p':'100','v':'3'}]}
        flows,good=f.eth_trades(table([extra_row('eth_perp_trade',t,raw)]),'eth_perp_trade',grid)
        self.assertEqual(flows[5][6],1.)
        raw['data'][0]['s']='BTCUSDT'
        _,good=f.eth_trades(table([extra_row('eth_perp_trade',t,raw)]),'eth_perp_trade',grid)
        self.assertFalse(good.any())

    def test_metadata_resets_flags_clock_and_silent_trade_exclusions(self):
        t=p.START;rows=[depth_row('spot_depth',t),depth_row('spot_depth',t+p.SECOND,connection='new',seq=2),depth_row('spot_depth',t+2*p.SECOND,seq=3,flags='storage_backpressure')]
        good,issues,_=d.metadata_state(table(rows),'spot_depth',t+np.arange(4)*p.SECOND)
        self.assertTrue(issues);self.assertFalse(good[1]);self.assertFalse(good[2])
        trade=extra_row('eth_perp_trade',t)
        good,_,_=d.metadata_state(table([trade]),'eth_perp_trade',t+np.arange(8)*p.SECOND)
        self.assertTrue(good[5]);self.assertFalse(good[6])

    def test_common_features_targets_gap_buffers_and_future_invariance(self):
        n=160;grid=p.START+np.arange(n)*p.SECOND;mid=100+np.arange(n)*.01
        quote=np.c_[mid-.01,mid+.01,np.full(n,2.),np.ones(n)]
        quotes={k:quote.copy() for k in ('spot','perp','eth_spot','eth_perp')}
        flows={k:{w:np.zeros(n) for w in (5,30)} for k in quotes}
        depth={k:np.tile(f.depth_vector(**book()),(n*4,1)) for k in ('spot','perp')}
        quality=np.ones(n,bool);quality[80]=False;spot_quality=quality.copy()
        a=f.assemble(quotes,flows,depth,quality,spot_quality,grid)
        self.assertTrue(a['eligible'][40].as_py());self.assertFalse(a['eligible'][60].as_py());self.assertFalse(a['eligible'][100].as_py());self.assertTrue(a['eligible'][120].as_py())
        self.assertAlmostEqual(a['y_5s'][40].as_py(),1e4*np.log(mid[45]/mid[40]))
        depth['perp'][100*4:,8]*=2;b=f.assemble(quotes,flows,depth,quality,spot_quality,grid)
        for _,fields in p.models().values():
            for name in fields:np.testing.assert_array_equal(a[name].to_numpy()[:100],b[name].to_numpy()[:100])


class PipelineTests(unittest.TestCase):
    def test_freeze_waits_before_opening_reports(self):
        with patch.object(e,'check_wait',side_effect=RuntimeError('wait')),patch.object(Path,'read_text',side_effect=AssertionError('opened report')):
            with self.assertRaises(RuntimeError):e.freeze('/missing','/missing','/missing','/missing')

    def test_protected_dependency_hash_and_inventory(self):
        with tempfile.TemporaryDirectory() as root:
            root=Path(root);(root/'.runtime').mkdir();plan=root/'.runtime/research-plan.json';plan.write_text('invented plan')
            for file in (*e.SOURCES,*e.REQUIRED_PROTECTED):
                path=root/file;path.parent.mkdir(parents=True,exist_ok=True);path.write_text('invented source')
            with patch.object(p,'PLAN_SHA',d.digest(plan)):
                prep={'protocol_sha256':p.digest(),'sources':{x:d.digest(root/x) for x in e.SOURCES},
                      'protected':{x:d.digest(root/x) for x in e.REQUIRED_PROTECTED},'versions':{},'capture_configs':{}}
                e.verify_preparation(root,prep)
                with self.assertRaises(ValueError):e.verify_preparation(root,{**prep,'protected':{}})
                (root/'research.py').write_text('changed')
                with self.assertRaises(ValueError):e.verify_preparation(root,prep)

    def test_prepare_all_ten_sources_from_synthetic_parquet(self):
        with tempfile.TemporaryDirectory() as root:
            inputs={};n=660
            for feed,(folder,run) in p.FEEDS.items():
                rows=[]
                ticks=np.arange(n*4)*p.STEP if feed.endswith('depth') else np.arange(n)*p.SECOND
                for i,offset in enumerate(ticks):
                    t=p.START+int(offset)
                    if feed in p.ORIGINAL_FEEDS:
                        venue,symbol,stream=Path(folder).parts[-3:]
                        row=dict(venue=venue,symbol=symbol,stream=stream,ts_local=t,
                            ts_exchange=None if feed=='spot_quote' else t,ts_transaction=None if feed=='spot_quote' else t,
                            run_id=run,connection_id=1,id_status='forward')
                        if feed.endswith('quote'):row.update(update_id=i,bid_px=99.99,ask_px=100.01,bid_qty=2.,ask_qty=1.,quote_status='normal')
                        elif feed=='spot_trade':row.update(agg_id=i,first_trade_id=i,last_trade_id=i,price=100.,qty=1.,is_buyer_maker=False,missing_agg_ids=0)
                        else:row.update(trade_id=str(i),source_seq=i,price=100.,qty=1.,is_buyer_maker=False,is_block_trade=False,is_rpi_trade=False)
                    elif feed.endswith('depth'):row=depth_row(feed,t,seq=i+1)
                    elif feed=='eth_spot_quote':row=extra_row(feed,t,{'stream':'ethusdt@bookTicker','data':{'s':'ETHUSDT','b':'99.99','a':'100.01','B':'2','A':'1'}})
                    elif feed=='eth_perp_quote':row=extra_row(feed,t,{'topic':'orderbook.1.ETHUSDT','type':'snapshot','data':{'s':'ETHUSDT','b':[['99.99','2']],'a':[['100.01','1']]}})
                    elif feed=='eth_spot_trade':row=extra_row(feed,t,{'stream':'ethusdt@aggTrade','data':{'e':'aggTrade','s':'ETHUSDT','a':i,'T':t//1000,'m':False,'p':'100','q':'1'}})
                    else:row=extra_row(feed,t,{'topic':'publicTrade.ETHUSDT','data':[{'s':'ETHUSDT','T':t//1000,'i':str(i),'S':'Buy','p':'100','v':'1'}]})
                    rows.append(row)
                schema=collector.SCHEMA if feed not in p.ORIGINAL_FEEDS else __import__('collector').SCHEMAS[Path(folder).name]
                tab=pa.Table.from_pylist(rows,schema=schema);path=Path(root)/folder/'2026-12-06/00/fixture.parquet';path.parent.mkdir(parents=True)
                pq.write_table(tab,path);clock,_,_=d.clocks(feed);tt=tab[clock].to_numpy()
                inputs[feed]=[{'path':str(path.relative_to(root)),'min_us':int(tt.min()),'max_us':int(tt.max()),'sha256':d.digest(path)}]
            with patch.object(p,'END',p.START+n*p.SECOND),patch.object(d.time,'time_ns',return_value=(p.READINESS_NOT_BEFORE+1)*1000),patch.object(d,'coverage',return_value={'passes':True,'synthetic':True}):
                release={'protocol_sha256':p.digest(),'inputs':inputs,'clock_reset_intervals':[],'metadata_coverage':{'passes':True}}
                result,report=d.prepare(root,release,Path(root)/'prepared')
                self.assertEqual(result.num_rows,n);self.assertTrue(result['eligible'][50].as_py())
                self.assertTrue(np.isfinite(result['eth_perp_flow_30s'][50].as_py()))
                self.assertEqual(report['input_files_read'],10)
                self.assertEqual(result['y_5s'][50].as_py(),0.)
                for boundary in (299,300,301,599,600):self.assertTrue(result['eligible'][boundary].as_py())

    def test_feature_preparation_refuses_failed_metadata_gate(self):
        with tempfile.TemporaryDirectory() as root,patch.object(d.time,'time_ns',return_value=(p.READINESS_NOT_BEFORE+1)*1000),patch.object(pq,'ParquetFile',side_effect=AssertionError('Data opened')):
            with self.assertRaises(ValueError):d.prepare(root,{'protocol_sha256':p.digest(),'metadata_coverage':{'passes':False}},Path(root)/'prepared')

    def test_insufficient_feature_gate_saves_attempt_without_fits(self):
        with tempfile.TemporaryDirectory() as root,patch.object(e,'check_wait'),patch.object(e,'verify_preparation'),patch.object(e.os,'nice'),patch.object(d,'prepare',return_value=(None,{'coverage':{'passes':False}})),patch.object(e.prior,'fit_model',side_effect=AssertionError('fit')):
            release=Path(root)/'release.json';release.write_text(json.dumps({'protocol_sha256':p.digest(),'config':p.config(),'preparation':{},'versions':{}}))
            out=Path(root)/'results';report=e.run(root,release,out)
            self.assertEqual(report['real_fits'],0);self.assertEqual(json.loads((out/'attempt.json').read_text())['status'],'INSUFFICIENT_DATA')
            with self.assertRaises(FileExistsError):e.run(root,release,out)
            with self.assertRaises(FileExistsError):e.run(root,release,Path(root)/'different-output')
            self.assertFalse((Path(root)/'different-output').exists())
            self.assertEqual(json.loads((Path(root)/'.runtime/live-extension-E011-attempt.json').read_text())['status'],'INSUFFICIENT_DATA')

    def test_complete_54_pipeline_assembly_and_exclusive_attempt(self):
        with tempfile.TemporaryDirectory() as root:
            n=1200;t=p.START+np.arange(n)*p.SECOND;rng=np.random.default_rng(20)
            columns={field:rng.normal(size=n) for _,fields in p.models().values() for field in fields}
            columns.update(ts_local=t,eligible=np.ones(n,bool),y_5s=rng.normal(size=n),y_30s=rng.normal(size=n))
            tab=pa.table(columns);folds=[(int(t[i]),int(t[j])) for i,j in [(300,600),(600,900),(900,1199)]]
            with patch.object(p,'FOLDS',folds),patch.object(p,'MIN_PURGED_ROWS',50),patch.object(e,'check_wait'),patch.object(e,'verify_preparation'),patch.object(e.os,'nice'),patch.object(d,'prepare',return_value=(tab,{'coverage':{'passes':True},'synthetic':True})),patch.object(e.prior,'fit_model',return_value={'synthetic':True}),patch.object(e.prior,'predict',side_effect=lambda kind,model,x:np.zeros(len(x))),patch.object(e,'bootstrap',return_value={'blocks':600,'blocks_per_day':{'1':200,'2':200,'3':200},'mse_gain_ci95':[0.,0.],'p':1.}):
                release=Path(root)/'release.json';release.write_text(json.dumps({'protocol_sha256':p.digest(),'config':p.config(),'preparation':{},'versions':{}}))
                out=Path(root)/'results';report=e.run(root,release,out)
                self.assertEqual(len(report['fits']),54);self.assertEqual(len(report['scores']),80)
                self.assertEqual(len(report['contrasts']),36);self.assertEqual(report['cumulative_primary_comparisons'],345)
                self.assertEqual(json.loads((out/'attempt.json').read_text())['status'],'COMPLETE')
                with self.assertRaises(FileExistsError):e.run(root,release,out)
                with self.assertRaises(FileExistsError):e.run(root,release,Path(root)/'different-output')

    def test_failure_retains_exclusive_attempt(self):
        with tempfile.TemporaryDirectory() as root,patch.object(e,'check_wait'),patch.object(e,'verify_preparation'),patch.object(e.os,'nice'),patch.object(d,'prepare',side_effect=ValueError('synthetic bad input')):
            release=Path(root)/'release.json';release.write_text(json.dumps({'protocol_sha256':p.digest(),'config':p.config(),'preparation':{},'versions':{}}))
            out=Path(root)/'results'
            with self.assertRaises(ValueError):e.run(root,release,out)
            self.assertEqual(json.loads((out/'attempt.json').read_text())['status'],'FAILED')
            with self.assertRaises(FileExistsError):e.run(root,release,out)
            with self.assertRaises(FileExistsError):e.run(root,release,Path(root)/'different-output')


class InferenceTests(unittest.TestCase):
    def test_blocks_not_inflated_by_gaps_and_constant_gain(self):
        ts=np.r_[np.arange(10),np.arange(100,110),np.arange(300,310)]*p.SECOND
        z=e.bootstrap(ts,np.ones(len(ts)),np.ones(len(ts)),draws=100)
        self.assertEqual(z['blocks'],2);self.assertEqual(z['mse_gain_ci95'],[1.,1.])
        with self.assertRaises(ValueError):e.bootstrap(ts[::-1],np.ones(len(ts)),np.ones(len(ts)))

    def test_holm_family_and_no_materiality_floor(self):
        rows=[dict(p=.0001,mse_gain=.00001,fold_mse_gains=[.00001]*3,mae_change_bp=0.,non_tail_mse_gain=.00001,spaced_30s_mse_gain=.00001) for _ in range(36)]
        e.adjust(rows);self.assertAlmostEqual(rows[0]['holm_p'],.0036);self.assertTrue(rows[0]['passes_registered_contrast'])
        rows[0]['fold_mse_gains'][0]=-.001;e.adjust(rows);self.assertFalse(rows[0]['passes_registered_contrast'])
        with self.assertRaises(ValueError):e.adjust(rows[:10])

    def test_tree_and_ridge_training_only_preprocessing(self):
        rng=np.random.default_rng(1);x=rng.normal(size=(1000,3));y=x[:,0]*.1+rng.normal(size=1000)
        for family in ('R','T'):
            fitted=e.prior.fit_model(family,x,y,['spot_return_5s','depth','history']);saved=fitted[1].high.copy()
            result=e.prior.predict(family,fitted,np.array([[1e8,1e8,1e8]]))
            self.assertTrue(np.isfinite(result).all());np.testing.assert_array_equal(fitted[1].high,saved)


if __name__=='__main__':unittest.main()
