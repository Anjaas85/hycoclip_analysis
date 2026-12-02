"""Select the authorized GPU before importing anything that imports torch."""
import argparse
import os
import subprocess
import sys
import traceback
from .common import ART, ROOT, code_id, progress, read, select_gpu, write


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['all','prepare','cache','smoke','tune','run','summarize'])
    args=parser.parse_args()
    ART.mkdir(parents=True,exist_ok=True)
    import fcntl
    lock=open(ART/'pipeline.lock','w')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    REPORT=ROOT/'reports/continual_hycoclip_pilot.md'
    os.environ.setdefault('HF_HOME',str(ART/'hf'))
    os.environ.setdefault('MPLCONFIGDIR',str(ART/'matplotlib'))
    try:
        if args.stage!='summarize':
            select_gpu()
        from .orchestrator import queue_init
        queue_init()
        if args.stage in ['all','prepare']:
            from .prepare import prepare
            prepare()
        if args.stage in ['all','cache']:
            from .features import cache_features
            cache_features()
        if args.stage in ['all','smoke']:
            from .checks import smoke
            smoke()
        if args.stage in ['all','tune']:
            from .orchestrator import tune
            tune()
        if args.stage in ['all','run']:
            from .orchestrator import run_final
            run_final()
        if args.stage in ['all','summarize']:
            from .analysis import summarize
            summarize()
    except Exception as e:
        write(ART/'failure.json',{'stage':args.stage,'error':repr(e),'traceback':traceback.format_exc(),'code':code_id()})
        progress('blocked or failed',f'Inspect artifacts/continual/failure.json; stage {args.stage} incomplete',repr(e))
        if not REPORT.exists():
            REPORT.write_text('# Continual HyCoCLIP pilot — incomplete\n\n'
                              f'Execution stopped in `{args.stage}`: `{e!r}`.\n\n'
                              'No experimental conclusion is available. See continual_hycoclip_progress.md and '
                              'artifacts/continual/failure.json for exact status and resume instructions.\n')
        raise


if __name__=='__main__':
    main()
