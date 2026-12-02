from __future__ import annotations
import itertools
import os
import time
import traceback
from pathlib import Path
import numpy as np
from .common import ART, CONFIG, code_id, digest, progress, read, sha, write
from .features import load_cache
from .engine import initializer, run_stream


def final_root():
    return ART/f'runs/{code_id()}'


def queue_init():
    qpath=ART/'queue.json'
    version=code_id()
    if qpath.exists() and read(qpath)['code']==version:
        queue=read(qpath)
    else:
        queue={'code':version,'created':time.time(),'tasks':{}}
    # IDs include selected settings once known; queue enumerates required matrix before tuning.
    for backbone,geometry,condition,seed,schedule in itertools.product(
            CONFIG['backbones'],['euclidean','hyperbolic','nearflat'],CONFIG['conditions'],CONFIG['seeds'],CONFIG['schedules']):
        name=f'{backbone}-{geometry}-{condition}-s{seed}-{schedule}'
        queue['tasks'].setdefault(name,{'status':'pending','backbone':backbone,'geometry':geometry,
                                       'condition':condition,'seed':seed,'schedule':schedule})
    assert len(queue['tasks'])==108
    for task in queue['tasks'].values():
        if task['status']=='running':
            pid=task.get('pid')
            try:
                os.kill(pid,0)
            except (ProcessLookupError,TypeError):
                task['status']='pending'
                task['stale_running_recovered']=True
    write(qpath,queue)
    return queue


def tune():
    smoke=read(ART/'checks/smoke.json')
    assert smoke['code']==code_id(), 'Rerun smoke after code/config changes'
    manifest=read(ART/'manifests/seed0.json')
    selected_path=ART/f'tuning/{code_id()}/selected.json'
    if selected_path.exists():
        existing=read(selected_path)
        write(ART/'selected.json',existing)
        return existing
    selected={'code':code_id(),'backbones':{},'criterion':'mean validation union accuracy across three endpoints and both conditions; no test metrics used'}
    rows=[]
    for backbone in CONFIG['backbones']:
        cache=load_cache(backbone)
        selected['backbones'][backbone]={}
        for geometry in ['euclidean','hyperbolic']:
            if geometry=='euclidean':
                trials=[(lr,m,0.) for lr,m in itertools.product(CONFIG['learning_rates'],CONFIG['euclidean_temperature_multipliers'])]
            else:
                trials=list(itertools.product(CONFIG['learning_rates'],CONFIG['hyperbolic_temperature_multipliers'],CONFIG['curvatures']))
            assert len(trials)==8
            candidates=[]
            for slot,(lr,m,c) in enumerate(trials):
                t0=initializer(cache,manifest,c)
                setting={'lr':lr,'c':c,'temperature':t0*m,'temperature_initializer':t0,'temperature_multiplier':m,'name':geometry}
                scores=[]
                for condition in CONFIG['conditions']:
                    path=ART/f'tuning/{code_id()}/{backbone}-{geometry}-t{slot}-{condition}'
                    progress('tuning','remaining bounded tuning, 108 final streams, analysis',f'{backbone} {geometry} slot {slot+1}/8 {condition}')
                    result=run_stream(cache,manifest,condition,setting,'history',CONFIG['tuning_epochs'],path,kind='tune')
                    score=result['summary']['validation_score']
                    scores.append(score)
                    rows.append({'backbone':backbone,'geometry':geometry,'slot':slot,'condition':condition,
                                 **setting,'validation_score':score,'run_id':result['id']})
                    write(ART/f'tuning/{code_id()}/sweep.json',rows)
                candidates.append({'setting':setting,'validation_score':float(np.mean(scores)),'slot':slot})
            # Prespecified deterministic tie-break: lowest slot in the listed grid.
            best=dict(max(candidates,key=lambda v:(v['validation_score'],-v['slot'])))
            selected['backbones'][backbone][geometry]=best
            selected['backbones'][backbone][geometry]['trials']=candidates
        flat=dict(selected['backbones'][backbone]['hyperbolic']['setting'])
        flat.update({'c':CONFIG['near_flat_c'],'name':'nearflat','inherits':'hyperbolic; no retuning'})
        selected['backbones'][backbone]['nearflat']={'setting':flat}
    write(selected_path,selected)
    write(ART/'selected.json',selected)
    return selected


def run_final():
    selected=read(ART/'selected.json')
    assert selected['code']==code_id()
    queue=queue_init()
    caches={}
    started=time.perf_counter()
    for name,task in queue['tasks'].items():
        backbone=task['backbone']
        if backbone not in caches:
            caches={backbone:load_cache(backbone)}
        path=final_root()/name
        setting=selected['backbones'][backbone][task['geometry']]['setting']
        manifest=read(ART/f'manifests/seed{task["seed"]}.json')
        completed=sum(t['status']=='completed' for t in queue['tasks'].values())
        progress(f'final runs {completed}/108',f'{108-completed} final streams and analysis',name)
        task.update({'status':'running','pid':os.getpid(),'started':time.time(),'path':str(path.relative_to(ART))})
        write(ART/'queue.json',queue)
        try:
            result=run_stream(caches[backbone],manifest,task['condition'],setting,task['schedule'],CONFIG['epochs'],path)
            expected=CONFIG['epochs']*36*len(CONFIG['schedules'][task['schedule']])
            assert result['optimizer_steps']==expected
            assert len(result['phase_records'])==len(CONFIG['schedules'][task['schedule']])
            task.update({'status':'completed','finished':time.time(),'id':result['id'],
                         'steps':result['optimizer_steps'],'complete_sha256':sha(path/'complete.json')})
        except Exception as e:
            task.update({'status':'failed','error':repr(e),'traceback':traceback.format_exc()})
            write(ART/'queue.json',queue)
            progress('run failed',f'{108-completed} final streams and analysis',f'{name}: {e!r}')
            raise
        write(ART/'queue.json',queue)
    progress('108/108 final streams completed','analysis and report',f'{time.perf_counter()-started:.1f} seconds this invocation')
