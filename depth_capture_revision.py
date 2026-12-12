"""D054 explicit E011 capture-only amendment, with the frozen engine unchanged.

Only a supplementary run started BEFORE the registered window may replace the
old run. Dates, identities, features, gaps, thresholds and comparisons cannot
change through this adapter. The new diff-depth acquisition remains excluded.
"""
import argparse
from contextlib import contextmanager
import copy
import json
from pathlib import Path
import plistlib
import re

import depth_protocol as p
import depth_data as d
import depth_research as r

BASE = '.runtime/E011-preparation.json'
BASE_SHA = '363ec2f4d99b084c24c1e6636e18fe85511548d00a80d87ed14f581395a00099'
PROTOCOL_SHA = 'd96bd33c69caa598e932be50c48bc64285a9fbed323d39847198e88b9e434ebe'
OLD_RUN = '20261205T193636Z-8f0f5032'
ADDED = ('additional_routes.py','collector_timing.py','depth_capture_revision.py',
         'tests/test_collector_improvements.py','tests/test_depth_capture_revision.py')


def capture_config(root, run):
    if not re.fullmatch(r'\d{8}T\d{6}Z-[0-9a-f]{8}',run) or run==OLD_RUN:
        raise ValueError('Expected a new explicitly reviewed capture run')
    path=f'data/additional/runs/{run}/config.json'
    config=json.loads((root/path).read_text())
    if config['run_id']!=run or not p.PROTECTED_END<config['started_us']<p.START:
        raise ValueError('Replacement capture must start before the fixed window')
    if config['max_total_bytes']!=96*1024**3 or config['disk_reserve_bytes']!=40*1024**3:
        raise ValueError('Unreviewed resource configuration')
    if config['code_sha256']!=d.digest(root/'additional_collector.py'):
        raise ValueError('Collector source differs from capture')
    if config['validation_sha256']!=d.digest(root/'additional_validation.py'):
        raise ValueError('Validation source differs from capture')
    if config.get('service_source_sha256')!=d.digest(root/'additional_service.py') or config.get('service_process_type')!='Standard':
        raise ValueError('Unreviewed service scheduling')
    if config.get('service_config_sha256')!=d.digest(root/f'data/additional/runs/{run}/service.plist'):
        raise ValueError('Service configuration changed')
    saved_service=plistlib.loads((root/f'data/additional/runs/{run}/service.plist').read_bytes())
    if saved_service.get('ProcessType')!='Standard':raise ValueError('Service snapshot has wrong scheduling class')
    if config['dependency_sha256']!={name:d.digest(root/name) for name in ('additional_routes.py','collector_timing.py')}:
        raise ValueError('Routing/timing source differs from capture')
    from additional_routes import routes, STREAM_ROUTES
    import additional_collector as a
    if p.canonical(config['routes'])!=p.canonical(routes(a.BINANCE_STREAMS,a.BYBIT_TOPICS)) or config['stream_routes']!=STREAM_ROUTES:
        raise ValueError('Unreviewed connection routing')
    return path, config


@contextmanager
def bind(run):
    if p.ADDITIONAL_RUN!=OLD_RUN or p.digest()!=PROTOCOL_SHA:
        raise ValueError('Frozen E011 protocol changed before amendment')
    old_feeds=p.FEEDS
    try:
        p.ADDITIONAL_RUN=run
        p.FEEDS={feed:(folder,run if feed not in p.ORIGINAL_FEEDS else original)
                 for feed,(folder,original) in old_feeds.items()}
        yield
    finally:
        p.ADDITIONAL_RUN=OLD_RUN;p.FEEDS=old_feeds


def base(root):
    if d.digest(root/BASE)!=BASE_SHA:raise ValueError('Original preparation changed')
    return json.loads((root/BASE).read_text())


def revised(root,run):
    root=Path(root);original=base(root)
    path,config=capture_config(root,run)
    value=copy.deepcopy(original)
    value['protected']['additional_collector.py']=d.digest(root/'additional_collector.py')
    value['protected']['additional_service.py']=d.digest(root/'additional_service.py')
    value['protected'].update({name:d.digest(root/name) for name in ADDED})
    value['protected'][BASE]=BASE_SHA
    value['capture_configs'][path]=d.digest(root/path)
    service=f'data/additional/runs/{run}/service.plist'
    value['capture_configs'][service]=d.digest(root/service)
    with bind(run):value['protocol_sha256']=p.digest()
    value['capture_revision']=dict(decision='D054',old_run=OLD_RUN,new_run=run,
        base_preparation_sha256=BASE_SHA,base_protocol_sha256=PROTOCOL_SHA,
        new_started_us=config['started_us'],scientific_settings_changed=False,
        diff_depth_included=False,service_process_type='Standard')
    return value


@contextmanager
def verified(root,preparation):
    root=Path(root)
    run=preparation['capture_revision']['new_run']
    if preparation!=revised(root,run):
        raise ValueError('Unreviewed amendment; only the recorded capture changes are allowed')
    with bind(run):
        r.verify_preparation(root,preparation)
        yield


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path.cwd())
    sub=parser.add_subparsers(dest='action',required=True)
    s=sub.add_parser('register');s.add_argument('--run-id',required=True);s.add_argument('--output',type=Path,required=True)
    for command in ('readiness','freeze','run'):
        s=sub.add_parser(command);s.add_argument('--preparation',type=Path,required=True);s.add_argument('--output',type=Path,required=True)
        if command=='freeze':s.add_argument('--metadata',type=Path,required=True)
        if command=='run':s.add_argument('--release',type=Path,required=True)
    args=parser.parse_args()
    if args.action=='register':
        preparation=revised(args.root,args.run_id)
        with verified(args.root,preparation):pass
        d.save_new(args.output,preparation)
        print(json.dumps(dict(status='PREPARED_WAITING',preparation=str(args.output),sha256=d.digest(args.output))))
        return
    preparation=json.loads(args.preparation.read_text())
    with verified(args.root,preparation):
        if args.action=='readiness':
            report=d.readiness(args.root);d.save_new(args.output,report)
            print(json.dumps({k:v for k,v in report.items() if k!='inputs'}))
        elif args.action=='freeze':
            report=r.freeze(args.root,args.preparation,args.metadata,args.output)
            print(json.dumps(dict(status='INPUT_RELEASE',protocol_sha256=report['protocol_sha256'])))
        else:
            # Release must contain this exact reviewed preparation, not another
            # run accidentally selected by the old command or a changed file.
            release=json.loads(args.release.read_text())
            if release['preparation']!=preparation:raise ValueError('Release capture amendment differs')
            print(json.dumps(r.run(args.root,args.release,args.output)))


if __name__=='__main__':main()
