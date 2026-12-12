"""Synthetic E009 guards, clock alignment and inference; no real market values."""
from datetime import date, datetime, timezone
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import daily_correlation_data as d
import daily_correlations as c


class DataTests(unittest.TestCase):
    def test_candles_reject_outside_years_before_values(self):
        with self.assertRaisesRegex(ValueError,'outside'):
            d.parse_candles(json.dumps([[d.HI,'bad','bad','bad','bad','bad']]),d.LO,d.HI)
        raw=json.dumps([[d.LO,99,101,100,100,1]])
        self.assertEqual(len(d.parse_candles(raw,d.LO,d.LO+3600)),1)
        with self.assertRaises(ValueError):d.parse_candles(json.dumps([[d.LO,99,101,102,100,1]]),d.LO,d.LO+3600)
        with self.assertRaises(ValueError):d.parse_candles(json.dumps([[d.LO,99,101,100,100,1]]*2),d.LO,d.LO+3600)

    def test_mixed_boundary_file_never_decodes_values(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'mixed.parquet'
            pq.write_table(pa.table({'date':[date(2025,12,31),date(2026,12,3)],'value':[1.,2.]}),path)
            original=d.pq.ParquetFile
            class Trap:
                def __init__(self,path):
                    pf=original(path);self.metadata=pf.metadata;self.schema_arrow=pf.schema_arrow
                def read(self):raise AssertionError('values decoded')
            with patch.object(d.pq,'ParquetFile',Trap):
                with self.assertRaisesRegex(ValueError,'unsafe'):d.bounded_read(path,'date',d.FIRST,d.LAST)

    def test_calendar_dst_early_close_and_special_holiday(self):
        schedule=d.session_closes()
        self.assertEqual(datetime.fromtimestamp(schedule[date(2025,7,3)],timezone.utc).hour,17)
        self.assertEqual(datetime.fromtimestamp(schedule[date(2025,3,7)],timezone.utc).hour,21)
        self.assertEqual(datetime.fromtimestamp(schedule[date(2025,3,10)],timezone.utc).hour,20)
        self.assertNotIn(date(2025,1,9),schedule)

    def test_missing_close_is_not_filled_or_bridged(self):
        dates=[date(2018,1,i) for i in [2,3,4,5]]
        data={k:{t:100.+i for i,t in enumerate(dates)} for k in ['CBBTCUSD',*d.ASSETS]}
        schedule={day:d.LO+3600*(24*i+21) for i,day in enumerate(dates)}
        candles={ts-3600:200.+i for i,ts in enumerate(schedule.values()) if i!=1}
        frames,audit=d.align(data,candles,schedule)
        self.assertEqual(len(frames['SP500']),1)
        self.assertEqual(frames['SP500'][0]['start'],'2018-01-04')
        self.assertEqual(audit['SP500']['excluded_pairs'],2)

    def test_units(self):
        self.assertEqual(d.transform('DGS2',2.,1.),1.)
        self.assertEqual(d.transform('DCOILWTICO',-10.,20.),-30.)
        self.assertEqual(d.transform('VIXCLS',12.,10.),2.)
        self.assertAlmostEqual(d.transform('SP500',110.,100.),np.log(1.1))


class ResearchTests(unittest.TestCase):
    def test_stage_guard_purges_cross_boundary_target(self):
        rows=[{'start':'2022-12-30','date':'2023-01-02'}, {'start':'2023-01-02','date':'2023-01-03'}]
        self.assertEqual(c.subset(rows,'validation'),rows[1:])
        self.assertEqual(c.subset(rows,'discovery'),[])

    def test_leads_have_no_future_predictor_and_do_not_bridge_gaps(self):
        rows=[{'start':'2023-01-01','date':'2023-01-02','x':1,'btc':2},
              {'start':'2023-01-02','date':'2023-01-03','x':3,'btc':4},
              {'start':'2023-01-04','date':'2023-01-05','x':5,'btc':6}]
        out=c.lead_rows(rows)
        self.assertEqual(len(out),1);self.assertEqual(out[0]['x'],1)
        self.assertEqual(out[0]['last_btc'],2);self.assertEqual(out[0]['btc'],4)

    def test_scaling_is_training_only(self):
        rows=[{'last_btc':x,'x':x*x,'btc':x/2} for x in range(10)]
        model=c.fit_ridge(rows,True);before=json.dumps(model)
        c.predict(model,[{'last_btc':10000,'x':1e9}])
        self.assertEqual(json.dumps(model),before)
        self.assertEqual(model['mean'],[4.5,28.5])

    def test_holm_known_values(self):
        self.assertTrue(np.allclose(c.holm([.01,.04,.03]),[.03,.06,.06]))

    def test_bootstrap_deterministic_and_detects_fixture_effect(self):
        x=np.arange(100,dtype=float);y=x+.01*np.sin(x)
        a=c.bootstrap(x,y,draws=200,seed=1);b=c.bootstrap(x,y,draws=200,seed=1)
        self.assertEqual(a,b);self.assertLess(a['p'],.02)
        self.assertGreater(a['ci95'][0],.99)
        self.assertEqual(c.bootstrap([1]*100,[2]*100)['p'],1)
        self.assertEqual(c.bootstrap([-1]*100,draws=100)['p'],1)

    def test_rank_ties(self):
        self.assertTrue(np.allclose(c.ranks([3,1,1]),[2,.5,.5]))

    def test_synthetic_end_to_end_has_exact_registered_claims(self):
        frames={}
        for name in d.ASSETS:
            rows=[]
            for year in range(2018,2026):
                for i in range(1,180):
                    day=date(year,1,1)+d.timedelta(days=i)
                    rows.append({'start':(day-d.timedelta(days=1)).isoformat(),'date':day.isoformat(),
                                 'x':float(np.sin(i)), 'btc':float(np.sin(i)*.01+.001*np.cos(i)),
                                 'x_level':100+float(np.sin(i)), 'btc_level':200+float(np.cos(i))})
            frames[name]=rows
        with patch.object(c,'bootstrap',side_effect=lambda x,y=None,**k:{'estimate':0.,'ci95':[0.,0.],'p':1.,'n':len(x)}):
            report,pred=c.analyse(frames,{k:{'fixture':True} for k in frames})
        self.assertEqual(len(report['claims']),17)
        self.assertEqual(len(report['assets']),9)
        self.assertEqual(sum('models' in v for v in report['assets'].values()),4)
        self.assertTrue(pred)
        json.dumps(report,allow_nan=False)


if __name__=='__main__':unittest.main()
