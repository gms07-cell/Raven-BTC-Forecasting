"""macOS service for the independent timestamped depth collector only."""
import argparse
import json
import os
import plistlib
import sys

import additional_service as service
from timed_depth_collector import OUTPUT, a, status


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['start','stop','status'])
    args=parser.parse_args()
    if sys.platform!='darwin':parser.error('macOS only')
    name='local.raven.timed-depth'
    target=f'gui/{os.getuid()}/{name}'
    loaded=service.launch('print',target).returncode==0
    if args.action=='stop':
        if loaded and service.launch('bootout',target).returncode:raise RuntimeError('timed depth stop failed')
        service.wait_stopped(OUTPUT,target)
        print('Timed depth unloaded; other collectors untouched.')
    elif args.action=='start':
        if (OUTPUT/'PAUSED_RESOURCE.json').exists():raise RuntimeError('review resource pause first')
        if not loaded:
            with a.output_lock(OUTPUT):pass
            config=dict(Label=name,ProgramArguments=['/usr/bin/caffeinate','-is',sys.executable,
                        str(a.ROOT/'timed_depth_collector.py'),'run'],WorkingDirectory=str(a.ROOT),
                        EnvironmentVariables={'PYTHONUNBUFFERED':'1'},RunAtLoad=True,
                        KeepAlive={'SuccessfulExit':False},ThrottleInterval=60,ExitTimeOut=70,
                        ProcessType='Standard',Nice=10,StandardOutPath=str(OUTPUT/'service.log'),
                        StandardErrorPath=str(OUTPUT/'errors.log'))
            path=OUTPUT/'service.plist';path.write_bytes(plistlib.dumps(config))
            result=service.launch('bootstrap',f'gui/{os.getuid()}',str(path))
            if result.returncode:raise RuntimeError('timed depth bootstrap failed: '+result.stderr)
        print('Timed depth job loaded; verify fresh persisted records separately.')
    else:print(json.dumps(dict(loaded=loaded,**status()),indent=2))


if __name__=='__main__':main()
