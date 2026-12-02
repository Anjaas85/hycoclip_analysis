from __future__ import annotations
import copy
import time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset
import torchvision.transforms as T
from torchvision.datasets import CIFAR100
from .common import ART, CONFIG, ROOT, digest, progress, read, sha, write
from hycoclip import lorentz as L
from hycoclip.config import LazyConfig, LazyFactory
from hycoclip.tokenizer import Tokenizer


def save_tensor(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp = path.with_suffix('.tmp')
    torch.save(value,tmp)
    tmp.replace(path)


def load_cache(backbone):
    meta = read(ART/f'cache/{backbone}.json')
    path = ART/meta['path']
    assert sha(path)==meta['sha256'], 'Feature cache corruption'
    cache = torch.load(path,map_location='cpu',weights_only=False)
    assert cache['id']==meta['id']
    return cache


def cache_features():
    checkpoint_meta = read(ART/'checkpoints.json')
    dataset = read(ART/'dataset.json')
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    transform = T.Compose([T.Resize(224,T.InterpolationMode.BICUBIC),T.CenterCrop(224),T.ToTensor()])
    invalid = set()
    for seed in CONFIG['seeds']:
        m = read(ART/f'manifests/seed{seed}.json')
        for split in m['splits'].values():
            invalid.update(split['validation'])
    scale_ids = sorted(set(range(50000))-invalid)
    for backbone in CONFIG['backbones']:
        info = checkpoint_meta['models'][backbone]
        cfg = LazyConfig.load(ROOT/info['config'])
        from omegaconf import OmegaConf
        config_text = OmegaConf.to_yaml(cfg.model,resolve=True)
        identity = {'checkpoint_sha256':info['sha256'],'source_revision':checkpoint_meta['revision'],
                    'model_config':config_text,'dataset':dataset['id'],'prompt':CONFIG['prompt'],
                    'preprocess':repr(transform),'tokenizer':sha(ROOT/'hycoclip/bpe_simple_vocab_16e6.txt.gz'),
                    'features_version':2,'torch':torch.__version__,
                    'source_hashes':{str(p.relative_to(ROOT)):sha(p) for p in [ROOT/'hycoclip/models.py',ROOT/'hycoclip/lorentz.py',ROOT/'hycoclip/tokenizer.py',ROOT/'hycoclip/encoders/image_encoders.py',ROOT/'hycoclip/encoders/text_encoders.py']},
                    'torchvision':__import__('torchvision').__version__, 'pillow':__import__('PIL').__version__}
        key = digest(identity)
        summary_path = ART/f'cache/{backbone}.json'
        if summary_path.exists() and read(summary_path)['id']==key:
            load_cache(backbone)
            print(f'Validated existing cache {backbone}',flush=True)
            continue
        progress(f'cache {backbone}', 'remaining cache, checks, tuning, final runs, analysis',key[:12])
        start = time.perf_counter()
        model = LazyFactory.build_model(cfg,torch.device('cuda:0')).eval().requires_grad_(False)
        checkpoint = torch.load(ROOT/info['path'],map_location='cpu',weights_only=False)
        assert 'model' in checkpoint, f'Unsupported checkpoint layout: {checkpoint.keys()}'
        compatibility = model.load_state_dict(checkpoint['model'],strict=True)
        assert not compatibility.missing_keys and not compatibility.unexpected_keys
        del checkpoint
        assert not model.training and all(not p.requires_grad for p in model.parameters())
        tokenizer = Tokenizer()
        prompts = [CONFIG['prompt'].format(class_name=n.replace('_',' ')) for n in dataset['fine_names']]
        with torch.inference_mode():
            tokens = tokenizer(prompts)
            text = model.encode_text(copy.deepcopy(tokens),project=False).float()
            if backbone=='hycoclip':
                text = text*model.textual_alpha.exp()
                native_text = L.exp_map0(text,model.curv.exp())
            else:
                native_text = F.normalize(text,dim=-1)
            direct_text = model.encode_text(copy.deepcopy(tokens),project=True)
            torch.testing.assert_close(native_text,direct_text,rtol=1e-5,atol=2e-6)
        pieces, native_scores = [], []
        reconstruction = {}
        microbatch = 128
        for split, train in [('train',True),('test',False)]:
            ds = CIFAR100(str(ROOT/'datasets'),train=train,transform=transform,download=False)
            split_features=[]
            # Durable shards allow resume of extraction without losing completed batches.
            for offset in range(0,len(ds),1024):
                path = ART/f'cache/shards/{key}/{split}-{offset}.pt'
                if path.exists():
                    shard = torch.load(path,map_location='cpu',weights_only=False)
                    assert shard['offset']==offset and shard['id']==key
                else:
                    loader = DataLoader(Subset(ds,range(offset,min(offset+1024,len(ds)))),batch_size=microbatch,
                                        num_workers=2,pin_memory=True,shuffle=False)
                    feats=[]
                    with torch.inference_mode():
                        for images, _ in loader:
                            images = images.to('cuda:0',non_blocking=True)
                            try:
                                f = model.encode_image(images,project=False).float()
                            except torch.cuda.OutOfMemoryError:
                                # One retry with lower extraction microbatch, preserving deterministic examples.
                                torch.cuda.empty_cache()
                                microbatch=max(1,microbatch//2)
                                f = torch.cat([model.encode_image(z,project=False).float() for z in images.split(microbatch)])
                            if backbone=='hycoclip':
                                f = f*model.visual_alpha.exp()
                            if not reconstruction:
                                native_image = (L.exp_map0(f,model.curv.exp()) if backbone=='hycoclip' else F.normalize(f,dim=-1))
                                direct_image = model.encode_image(images,project=True)
                                torch.testing.assert_close(native_image,direct_image,rtol=1e-5,atol=2e-6)
                                scores = (L.pairwise_inner(native_image,native_text,model.curv.exp()) if backbone=='hycoclip' else native_image@native_text.T)
                                direct_scores = (L.pairwise_inner(direct_image,direct_text,model.curv.exp()) if backbone=='hycoclip' else direct_image@direct_text.T)
                                torch.testing.assert_close(scores,direct_scores,rtol=1e-5,atol=1e-5)
                                native_logits=(-L.pairwise_dist(native_image,native_text,model.curv.exp()) if backbone=='hycoclip' else scores)*model.logit_scale.exp()
                                direct_logits=(-L.pairwise_dist(direct_image,direct_text,model.curv.exp()) if backbone=='hycoclip' else direct_scores)*model.logit_scale.exp()
                                torch.testing.assert_close(native_logits,direct_logits,rtol=1e-5,atol=1e-5)
                                reconstruction={'image_max_abs':float((native_image-direct_image).abs().max()),
                                                'logit_max_abs':float((scores-direct_scores).abs().max()),'native_contrastive_logit_max_abs':float((native_logits-direct_logits).abs().max()),'batch_size':len(images)}
                            feats.append(f.cpu())
                    shard={'id':key,'offset':offset,'features':torch.cat(feats)}
                    assert torch.isfinite(shard['features']).all()
                    save_tensor(path,shard)
                split_features.append(shard['features'])
                if offset%10240==0:
                    print(f'{backbone} {split} {offset}/{len(ds)}',flush=True)
            pieces.append(torch.cat(split_features))
        # If all shards already existed, still validate reconstruction from original pixels.
        if not reconstruction:
            images = torch.stack([CIFAR100(str(ROOT/'datasets'),train=True,transform=transform)[i][0] for i in range(8)]).cuda()
            with torch.inference_mode():
                direct=model.encode_image(images,project=True)
                cached=pieces[0][:8].cuda()
                native=L.exp_map0(cached,model.curv.exp()) if backbone=='hycoclip' else F.normalize(cached,dim=-1)
                torch.testing.assert_close(native,direct,rtol=1e-5,atol=2e-6)
                reconstruction={'image_max_abs':float((native-direct).abs().max()),'resumed':True}
        features = torch.cat(pieces)
        scale = float(features[scale_ids].double().square().sum(-1).mean().rsqrt())
        with torch.inference_mode():
            for f in features.split(512):
                f=f.cuda()
                native_image = L.exp_map0(f,model.curv.exp()) if backbone=='hycoclip' else F.normalize(f,dim=-1)
                scores = L.pairwise_inner(native_image,native_text,model.curv.exp()) if backbone=='hycoclip' else native_image@native_text.T
                native_scores.append(scores.cpu())
        scores = torch.cat(native_scores)
        cache={'id':key,'identity':identity,'images':features,'text':text.cpu(),'native_scores':scores,
               'fine':torch.tensor(dataset['train_fine']+dataset['test_fine']),
               'coarse':torch.tensor(dataset['train_coarse']+dataset['test_coarse']),
               'native_predictions':scores.argmax(-1),
               'scale':scale,'scale_ids_checksum':digest(scale_ids),'scale_n':len(scale_ids),
               'native':{'curvature':float(model.curv.exp()) if backbone=='hycoclip' else None,
                         'visual_alpha':float(model.visual_alpha.exp()) if backbone=='hycoclip' else None,
                         'textual_alpha':float(model.textual_alpha.exp()) if backbone=='hycoclip' else None},
               'reconstruction':reconstruction}
        out=ART/f'cache/{key}.pt'
        save_tensor(out,cache)
        meta={'id':key,'path':str(out.relative_to(ART)),'sha256':sha(out),'identity':identity,
              'scale':scale,'scale_n':len(scale_ids),'native':cache['native'],'reconstruction':reconstruction,
              'missing_keys':list(compatibility.missing_keys),'unexpected_keys':list(compatibility.unexpected_keys),
              'seconds':time.perf_counter()-start,'peak_gpu_mib':torch.cuda.max_memory_allocated()/2**20,
              'test_native_100class_accuracy':100*float((scores[50000:].argmax(-1)==cache['fine'][50000:]).float().mean())}
        write(summary_path,meta)
        del model,cache,features
        torch.cuda.empty_cache()
        progress(f'cached {backbone}', 'checks, tuning, 108 final streams, analysis',f'{meta["seconds"]:.1f} seconds; scale={scale:.8g}')
