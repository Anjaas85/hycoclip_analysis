from __future__ import annotations
import pickle
from pathlib import Path
import numpy as np
from .common import ART, CONFIG, ROOT, digest, progress, read, sha, write


def prepare():
    from huggingface_hub import HfApi, hf_hub_download
    from torchvision.datasets import CIFAR100
    progress('prepare', 'downloads, manifests, cache, checks, tuning, 108 final streams, analysis')
    repo = 'avik-pal/hycoclip'
    saved = ART/'checkpoints.json'
    meta = read(saved) if saved.exists() else {'repo': repo, 'revision': HfApi().model_info(repo).sha, 'models': {}}
    for name in CONFIG['backbones']:
        if name in meta['models']:
            assert sha(ROOT/meta['models'][name]['path']) == meta['models'][name]['sha256']
            continue
        filename = f'{name}_vit_s.pth'
        path = Path(hf_hub_download(repo, filename, revision=meta['revision'], local_dir=ROOT/'checkpoints'))
        meta['models'][name] = {'path': str(path.relative_to(ROOT)), 'sha256': sha(path),
                                'config': f'configs/train_{name}_vit_s.py'}
        write(saved, meta)
    # HTTPS official source; torchvision release metadata otherwise unchanged.
    CIFAR100.url = CIFAR100.url.replace('http://', 'https://')
    for train in [True, False]:
        CIFAR100(str(ROOT/'datasets'), train=train, download=True)
    data = ROOT/'datasets/cifar-100-python'
    with open(data/'train', 'rb') as f:
        train = pickle.load(f, encoding='latin1')
    with open(data/'test', 'rb') as f:
        test = pickle.load(f, encoding='latin1')
    with open(data/'meta', 'rb') as f:
        labels = pickle.load(f, encoding='latin1')
    dataset = {'source': CIFAR100.url, 'train_offset': 0, 'test_offset': 50000,
               'files': {p.name: sha(p) for p in [data/'train', data/'test', data/'meta']},
               'fine_names': labels['fine_label_names'], 'coarse_names': labels['coarse_label_names'],
               'train_fine': train['fine_labels'], 'train_coarse': train['coarse_labels'],
               'test_fine': test['fine_labels'], 'test_coarse': test['coarse_labels']}
    dataset['id'] = digest(dataset)
    write(ART/'dataset.json', dataset)
    y, coarse = np.array(train['fine_labels']), np.array(train['coarse_labels'])
    yt = np.array(test['fine_labels'])
    mapping = {k: int(np.unique(coarse[y==k]).item()) for k in range(100)}
    assert all(np.sum(y==k)==500 and np.sum(yt==k)==100 for k in range(100))
    assert all(mapping[int(f)]==int(c) for f,c in zip(test['fine_labels'],test['coarse_labels']))
    assert len(labels['fine_label_names'])==100 and len(labels['coarse_label_names'])==20
    for seed in CONFIG['seeds']:
        rng = np.random.default_rng(seed)
        superclasses = rng.permutation(20).tolist()
        A, Br, Bu = [], [], []
        for k, superclass in enumerate(superclasses):
            fine = rng.permutation([f for f in range(100) if mapping[f]==superclass]).tolist()
            if k<10:
                A += fine[:2]
                Br += fine[2:4]
            else:
                Bu += fine[:2]
        splits = {}
        for f in range(100):
            ids = rng.permutation(np.flatnonzero(y==f)).tolist()
            splits[str(f)] = {'validation': ids[:50], 'first': ids[50:275], 'second': ids[275:],
                              'test': (np.flatnonzero(yt==f)+50000).tolist()}
        manifest = {'seed': seed, 'dataset_id': dataset['id'], 'superclass_permutation': superclasses,
                    'A': A, 'related_B': Br, 'unrelated_B': Bu, 'class_to_coarse': mapping, 'splits': splits}
        checks = {}
        for condition, B in [('related', Br), ('unrelated', Bu)]:
            assert len(A)==len(B)==20 and not set(A)&set(B)
            ac, bc = {mapping[f] for f in A}, {mapping[f] for f in B}
            assert len(ac)==len(bc)==10
            assert (ac==bc if condition=='related' else not ac&bc)
            stream = {'vocabulary': sorted(A+B), 'A1': [], 'B': [], 'A2': [], 'validation': [], 'test': [], 'unused_B': []}
            for f in A:
                stream['A1'] += splits[str(f)]['first']
                stream['A2'] += splits[str(f)]['second']
            for f in B:
                stream['B'] += splits[str(f)]['first']
                stream['unused_B'] += splits[str(f)]['second']
            for f in sorted(A+B):
                for s in ['validation', 'test']:
                    stream[s] += splits[str(f)][s]
            for a in ['A1','A2','B','validation','test','unused_B']:
                for b in ['A1','A2','B','validation','test','unused_B']:
                    if a!=b:
                        assert not set(stream[a])&set(stream[b]), (a,b)
            assert [len(stream[s]) for s in ['A1','A2','B','validation','test']]==[4500,4500,4500,2000,4000]
            stream['checksums'] = {k: digest(v) for k,v in stream.items()}
            manifest[condition] = stream
            checks[condition] = {'all_splits_disjoint': True, 'class_count': 40,
                                 'coarse_overlap': sorted(ac&bc)}
        assert manifest['related']['A1']==manifest['unrelated']['A1']
        assert manifest['related']['A2']==manifest['unrelated']['A2']
        checks['paired_A_identical']=True
        manifest['checks'] = checks
        manifest['id'] = digest(manifest)
        write(ART/f'manifests/seed{seed}.json', manifest)
    progress('prepared', 'feature extraction and numerical checks, tuning, final runs, analysis',
             f"Dataset {dataset['id'][:12]}; checkpoints revision {meta['revision']}")
