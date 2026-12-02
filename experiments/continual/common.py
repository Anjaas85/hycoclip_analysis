from __future__ import annotations
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

ROOT = Path(__file__).resolve().parents[2]
ART = ROOT / 'artifacts/continual'
REPORTS = ROOT / 'reports'
CONFIG = json.loads((Path(__file__).parent / 'config.json').read_text())


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(8*1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n')
    temp.replace(path)


def code_id():
    paths = sorted(Path(__file__).parent.glob('*.py')) + [Path(__file__).parent/'config.json',Path(__file__).parent/'requirements-resolved.txt']
    paths += sorted((ROOT/'hycoclip').rglob('*.py')) + sorted((ROOT/'configs').glob('*.py'))
    return digest({str(p.relative_to(ROOT)): sha(p) for p in paths})


def progress(stage, remaining, extra=''):
    REPORTS.mkdir(exist_ok=True)
    (REPORTS/'continual_hycoclip_progress.md').write_text(
        '# Continual HyCoCLIP pilot progress\n\n'
        f'Updated: {time.strftime("%Y-%m-%d %H:%M:%S %Z")}\n\nStage: {stage}\n\n'
        f'{extra}\n\nRemaining: {remaining}\n\n'
        'Resume from repository root:\n\n```bash\n'
        '.venv-continual/bin/python -m experiments.continual all\n```\n\n'
        'GPU/network access must be available to the process. The launcher verifies host GPU 1 '
        'and sets its UUID before importing PyTorch. See artifacts/continual/queue.json.\n')
    print(f'[{time.strftime("%H:%M:%S")}] {stage}: {extra}', flush=True)


def select_gpu():
    # This module deliberately imports no torch. Selection precedes every Python CUDA import.
    result = subprocess.run(['nvidia-smi', '--query-gpu=index,uuid,name,memory.total,memory.free',
                             '--format=csv,noheader,nounits'], capture_output=True, text=True, check=True)
    rows = [dict(zip(['index','uuid','name','total_mib','free_mib'], [s.strip() for s in line.split(',')]))
            for line in result.stdout.strip().splitlines()]
    intended = next((r for r in rows if r['index']=='1' and r['name']=='NVIDIA GeForce RTX 3090'), None)
    if intended is None and len(rows)==1 and rows[0]['index']=='0' and rows[0]['name']=='NVIDIA GeForce RTX 3090':
        intended = rows[0]
    if intended is None:
        raise RuntimeError(f'Cannot safely select requested RTX 3090: {rows}')
    os.environ['CUDA_VISIBLE_DEVICES'] = intended['uuid']
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    os.environ['OMP_NUM_THREADS'] = '4'
    os.environ['MKL_NUM_THREADS'] = '4'
    write(ART/'gpu.json', {'observed': rows, 'selected': intended, 'process_device': 'cuda:0',
                          'timestamp': time.time()})
    return intended
