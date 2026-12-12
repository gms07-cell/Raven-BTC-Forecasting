"""Bounded daily archive acquisition, separate from frozen Raven research.

No correlations, forecasts or live-window reads. Defaults are intentionally fixed
to 2018–2025. Raw provider responses and date-only quality summaries stay local.
"""
from __future__ import annotations

import argparse
import csv
from datetime import date, datetime, timezone
import hashlib
import io
import json
import math
from pathlib import Path
import time
import urllib.request
import uuid

import pyarrow as pa
import pyarrow.parquet as pq

START, END = date(2018, 1, 1), date(2025, 12, 31)
SERIES = {
    'CBBTCUSD': ('BTC/USD', 'Coinbase daily observation; verify close time before pairing'),
    'CBETHUSD': ('ETH/USD', 'Coinbase daily observation; verify close time before pairing'),
    'NASDAQCOM': ('Nasdaq Composite', 'US trading-session close'),
    'SP500': ('S&P 500', 'US trading-session close; provider history limit'),
    'DTWEXBGS': ('Broad trade-weighted US dollar', 'Daily index, not executable DXY quote; release lag'),
    'DGS2': ('2-year Treasury yield', 'Percent yield; use changes, not price returns; release lag'),
    'DGS10': ('10-year Treasury yield', 'Percent yield; use changes, not price returns; release lag'),
    'DCOILWTICO': ('WTI spot oil', 'USD per barrel; zero/negative values are not corruption'),
    'VIXCLS': ('VIX', 'Index level; not a tradable price'),
}
SCHEMA = pa.schema([('date', pa.date32()), ('series', pa.string()), ('value', pa.float64())])


def fetch(url):
    request = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0 Raven-public-research/1.0'})
    with urllib.request.urlopen(request, timeout=25) as response:
        raw = response.read(8 * 1024**2 + 1)
    if len(raw) > 8 * 1024**2:
        raise ValueError('response exceeds bound')
    return raw


def checked_rows(rows, series):
    """Enforce date bounds BEFORE numeric conversion; never silently clip dates."""
    result, seen = [], set()
    for d, value in rows:
        d = date.fromisoformat(d) if isinstance(d, str) else d
        if not START <= d <= END:
            raise ValueError('date outside approved historical acquisition window')
        if d in seen:
            raise ValueError('duplicate date')
        seen.add(d)
        value = None if value in (None, '', '.') else float(value)
        if value is not None and not math.isfinite(value):
            raise ValueError('nonfinite value')
        if value is not None and series not in ('DGS2', 'DGS10', 'DCOILWTICO') and value <= 0:
            raise ValueError('nonpositive level')
        result.append({'date': d, 'series': series, 'value': value})
    if not result or not any(r['value'] is not None for r in result):
        raise ValueError('empty history')
    if [r['date'] for r in result] != sorted(seen):
        raise ValueError('unsorted history')
    return result


def parse_fred(raw, series):
    reader = csv.DictReader(io.StringIO(raw.decode('utf-8-sig')))
    if reader.fieldnames != ['observation_date', series]:
        raise ValueError('wrong CSV identity/header')
    return checked_rows(((r['observation_date'], r[series]) for r in reader), series)


def parse_gold(raw):
    packet = json.loads(raw)
    chart = packet['chart']
    if chart.get('error') or len(chart['result']) != 1:
        raise ValueError('chart error')
    data = chart['result'][0]
    if data['meta']['symbol'] != 'GLD' or data['meta']['currency'] != 'USD':
        raise ValueError('wrong gold-proxy identity')
    dates = [datetime.fromtimestamp(t, timezone.utc).date() for t in data['timestamp']]
    values = data['indicators']['quote'][0]['close']
    if len(dates) != len(values):
        raise ValueError('unequal timestamp/value lengths')
    return checked_rows(zip(dates, values), 'GLD')


def quality(rows):
    dates = [r['date'] for r in rows]
    valid_dates = [r['date'] for r in rows if r['value'] is not None]
    return {'rows': len(rows), 'nonmissing': len(valid_dates), 'missing': len(rows)-len(valid_dates),
            'first_date': dates[0].isoformat(), 'last_date': dates[-1].isoformat(),
            'first_nonmissing_date': valid_dates[0].isoformat(), 'last_nonmissing_date': valid_dates[-1].isoformat(),
            'largest_observation_gap_days': max((b-a).days for a,b in zip(dates, dates[1:])) if len(dates)>1 else 0}


def acquire(output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    report = {'start': str(START), 'end_inclusive': str(END), 'created_utc': datetime.now(timezone.utc).isoformat(),
              'purpose': 'Acquisition only; not aligned, not point-in-time, not research-ready',
              'source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'series': {}, 'errors': {}, 'limits': [
                  'Latest-vintage archives may include revisions; no availability-time claim.',
                  'Different daily closing/publication times; no forward fill, joining or returns performed.',
                  'GLD is a gold ETF proxy, not spot gold or futures.',
                  'Raw GLD response may include current provider metadata; only bounded historical observations extracted.',
                  '2022–2025 crypto dates overlap earlier inspected research; not independent replication.']}
    specs = [(key, 'https://fred.stlouisfed.org/graph/fredgraph.csv?id='+key+'&cosd='+str(START)+'&coed='+str(END),
              parse_fred, desc, note) for key,(desc,note) in SERIES.items()]
    specs.append(('GLD', 'https://query1.finance.yahoo.com/v8/finance/chart/GLD?period1=1514764800&period2=1767225600&interval=1d',
                  parse_gold, 'Gold ETF proxy GLD', 'US exchange session close; raw unadjusted close retained'))
    for key, url, parser, desc, note in specs:
        for attempt in range(3):
            try:
                raw = fetch(url)
                # Raw evidence retained even for failed validation. Never print values.
                rawpath = output / (key + f'-attempt{attempt+1}.raw')
                rawpath.write_bytes(raw)
                rows = parser(raw, key) if parser is parse_fred else parser(raw)
                table = pa.Table.from_pylist(rows, schema=SCHEMA)
                path = output / (key + '.parquet')
                tmp = path.with_suffix('.partial')
                pq.write_table(table, tmp, compression='zstd', write_statistics=['date','series'])
                tmp.replace(path)
                # Verify persisted structure, identity and dates without displaying values.
                saved = pq.ParquetFile(path)
                assert saved.schema_arrow == SCHEMA
                identity = saved.read(columns=['date','series']).to_pydict()
                assert set(identity['series']) == {key}
                assert len(identity['date']) == len(rows)
                report['series'][key] = dict(description=desc, timing=note, url=url, raw_file=rawpath.name,
                    raw_sha256=hashlib.sha256(raw).hexdigest(), parquet_file=path.name,
                    parquet_sha256=hashlib.sha256(path.read_bytes()).hexdigest(), **quality(rows))
                break
            except Exception as exc:
                report['errors'].setdefault(key, []).append({'attempt': attempt+1, 'type': type(exc).__name__})
                if attempt < 2:
                    time.sleep(2 ** attempt)
        (output / 'manifest.json').write_text(json.dumps(report, indent=2))
    report['complete'] = set(report['series']) == set(SERIES) | {'GLD'}
    (output / 'manifest.json').write_text(json.dumps(report, indent=2))
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('data/daily_markets') /
                        (datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'-'+uuid.uuid4().hex[:6]))
    args = parser.parse_args()
    result = acquire(args.output)
    print(json.dumps({'output': str(args.output.resolve()), 'complete': result['complete'],
                      'series': result['series'], 'errors': result['errors']}, indent=2))
    raise SystemExit(0 if result['complete'] else 1)
