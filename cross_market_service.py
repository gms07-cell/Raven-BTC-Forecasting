"""Launch only the independent cross-market service; never stop existing jobs."""
import argparse
import json
import os
import plistlib
import sys
from cross_market_collector import OUTPUT, status
from additional_collector import ROOT, output_lock
from additional_service import launch, wait_stopped

LABEL='local.raven.cross-market'


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['start','stop','status'])
    args=parser.parse_args()
    target=f'gui/{os.getuid()}/{LABEL}'
    loaded=launch('print',target).returncode==0
    if args.action=='status':
        print(json.dumps({'loaded':loaded,**status()},indent=2));return
    if args.action=='stop':
        if loaded and launch('bootout',target).returncode:raise RuntimeError('stop failed')
        wait_stopped(OUTPUT,target);return
    if (OUTPUT/'PAUSED_RESOURCE.json').exists():raise RuntimeError('review resource pause')
    if not loaded:
        with output_lock(OUTPUT):pass
        config=dict(Label=LABEL,ProgramArguments=['/usr/bin/caffeinate','-is',sys.executable,
                    str(ROOT/'cross_market_collector.py'),'run'],WorkingDirectory=str(ROOT),
                    EnvironmentVariables={'PYTHONUNBUFFERED':'1'},RunAtLoad=True,
                    KeepAlive={'SuccessfulExit':False},ThrottleInterval=60,ExitTimeOut=60,
                    ProcessType='Background',Nice=10,StandardOutPath=str(OUTPUT/'service.log'),
                    StandardErrorPath=str(OUTPUT/'errors.log'))
        path=OUTPUT/'service.plist';path.write_bytes(plistlib.dumps(config))
        result=launch('bootstrap',f'gui/{os.getuid()}',str(path))
        if result.returncode:raise RuntimeError('cross-market bootstrap failed')
    print('Cross-market job loaded; verify fresh persisted records separately.')


if __name__=='__main__':main()
