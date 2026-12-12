"""Invented daily fixtures only; no external data or frozen study access."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import daily_market_data as d


class DailyTests(unittest.TestCase):
    def test_identity_and_missing(self):
        rows = d.parse_fred(b'observation_date,SP500\n2020-01-01,.\n2020-01-02,10\n', 'SP500')
        self.assertIsNone(rows[0]['value'])
        self.assertEqual(d.quality(rows)['nonmissing'], 1)
        with self.assertRaises(ValueError): d.parse_fred(b'observation_date,WRONG\n2020-01-01,1\n', 'SP500')

    def test_date_guard_precedes_value_conversion(self):
        with self.assertRaisesRegex(ValueError, 'outside'):
            d.checked_rows([('2026-12-03', 'DO NOT CONVERT')], 'SP500')
        with self.assertRaisesRegex(ValueError, 'outside'):
            d.checked_rows([('2017-12-31', 'DO NOT CONVERT')], 'SP500')

    def test_duplicates_order_invalid_and_empty(self):
        for rows in [[], [('2020-01-01','.')], [('2020-01-01','nan')], [('2020-01-01','-1')],
                     [('2020-01-01','1'),('2020-01-01','2')], [('2020-01-02','1'),('2020-01-01','2')]]:
            with self.assertRaises(ValueError): d.checked_rows(rows, 'SP500')

    def test_negative_oil_and_zero_yield(self):
        self.assertEqual(d.checked_rows([('2020-01-01','-1')], 'DCOILWTICO')[0]['value'], -1)
        self.assertEqual(d.checked_rows([('2020-01-01','0')], 'DGS2')[0]['value'], 0)

    def test_gold_identity_and_lengths(self):
        p={'chart':{'error':None,'result':[{'meta':{'symbol':'GLD','currency':'USD'},
           'timestamp':[1577836800],'indicators':{'quote':[{'close':[100]}]}}]}}
        self.assertEqual(d.parse_gold(json.dumps(p))[0]['series'],'GLD')
        p['chart']['result'][0]['timestamp'].append(1577923200)
        with self.assertRaises(ValueError): d.parse_gold(json.dumps(p))
        p['chart']['result'][0]['meta']['symbol']='BTC-USD'
        with self.assertRaises(ValueError): d.parse_gold(json.dumps(p))

    def test_acquisition_writes_verified_parquet_and_all_failures(self):
        def fake(url):
            if 'finance.yahoo' in url: raise OSError('fixture failure')
            key=url.split('id=')[1].split('&')[0]
            return f'observation_date,{key}\n2020-01-01,100\n'.encode()
        with tempfile.TemporaryDirectory() as tmp, patch.object(d, 'fetch', side_effect=fake), patch.object(d.time,'sleep'):
            out=Path(tmp)/'new'
            result=d.acquire(out)
            self.assertFalse(result['complete'])
            self.assertEqual(len(result['series']),9)
            self.assertEqual(len(result['errors']['GLD']),3)
            self.assertEqual(len(list(out.glob('*.parquet'))),9)
            with self.assertRaises(FileExistsError): d.acquire(out)


if __name__ == '__main__': unittest.main()
