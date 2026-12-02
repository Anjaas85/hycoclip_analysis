from __future__ import annotations
import copy
import json
import os
import random
import time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from .common import ART, CONFIG, code_id, digest, read, sha, write
from .features import save_tensor
from .geometry import Adapter, diagnostics, distance2
from .metrics import score_metrics, summarize_events


def deterministic(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False


def sampler(seed,phase,epoch,n):
    # All B phases repeat the same orders, including the exposure control's extra B.
    rng=np.random.default_rng(np.random.SeedSequence([seed,{'A1':1,'B':2,'A2':3}[phase],epoch]))
    return rng.permutation(n)


def rng_state():
    return {'python':random.getstate(),'numpy':np.random.get_state(),'torch':torch.get_rng_state(),
            'cuda':torch.cuda.get_rng_state_all()}


def set_rng(state):
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'].cpu())
    torch.cuda.set_rng_state_all([v.cpu() for v in state['cuda']])


class StreamData:
    def __init__(self,cache,manifest,condition,smoke=False):
        self.manifest=manifest
        self.stream=manifest[condition]
        self.classes=self.stream['vocabulary']
        self.A=manifest['A']
        self.coarse=manifest['class_to_coarse']
        self.text=(cache['text'][self.classes]*cache['scale']).cuda()
        assert not self.text.requires_grad
        # CPU cache remains canonical; transfers are bounded to each requested stream subset.
        lut=torch.full((100,),-1,dtype=torch.long)
        lut[self.classes]=torch.arange(40)
        self.parts={}
        for key in ['A1','B','A2','validation','test']:
            ids=self.stream[key]
            if smoke and key in ['A1','B','A2']:
                # 8/class, retain all classes and all-40 competition.
                ids=[i for f in sorted(set(cache['fine'][ids].tolist())) for i in [j for j in ids if int(cache['fine'][j])==f][:8]]
            x=(cache['images'][ids]*cache['scale']).cuda()
            y=lut[cache['fine'][ids]].cuda()
            self.parts[key]=(x,y)
        self.probe=(cache['images'][sorted(self.stream['A1'])[:128]]*cache['scale']).cuda()

    @torch.no_grad()
    def evaluate(self,model,c,temp,include_test=True):
        out={}
        for split in (['validation','test'] if include_test else ['validation']):
            x,y=self.parts[split]
            logits=torch.cat([-distance2(model(b),self.text,c)/temp for b in x.split(512)])
            assert torch.isfinite(logits).all(), 'Nonfinite evaluation logits'
            out[split]=score_metrics(logits,y,self.classes,self.A,self.coarse)
        return out


def initializer(cache,manifest,c):
    ids=sorted(manifest['related']['A1'])[:1024]
    x=(cache['images'][ids]*cache['scale']).cuda()
    medians=[]
    for condition in CONFIG['conditions']:
        text=(cache['text'][manifest[condition]['vocabulary']]*cache['scale']).cuda()
        with torch.no_grad():
            d=distance2(x,text,c)
            positive=d[d>0]
            medians.append(float(positive.median()) if len(positive) else 1e-8)
    return max(1e-8,float(np.mean(medians)))


def run_stream(cache,manifest,condition,setting,schedule,epochs,path,kind='final',interrupt_after=None):
    """Epoch/event atomic checkpoints; exact resume, no phase checkpoint restoration."""
    path=Path(path)
    path.mkdir(parents=True,exist_ok=True)
    identity={'code':code_id(),'cache':cache['id'],'manifest':manifest['id'],'condition':condition,
              'setting':setting,'schedule':schedule,'epochs':epochs,'kind':kind,'protocol':CONFIG}
    key=digest(identity)
    done=path/'complete.json'
    if done.exists():
        result=read(done)
        steps_per_epoch=2 if kind=='smoke' else 36
        expected_steps=epochs*len(CONFIG['schedules'][schedule])*steps_per_epoch
        if result['id']==key and result['optimizer_steps']==expected_steps:
            for artifact,h in result['artifact_hashes'].items():
                assert sha(path/artifact)==h, f'Invalid completed artifact {path/artifact}'
            return result
        raise RuntimeError(f'Incompatible completed run at {path}; use a new code/config run root')
    deterministic(manifest['seed'])
    torch.cuda.reset_peak_memory_stats()
    model=Adapter(cache['images'].shape[-1],manifest['seed'],CONFIG['width']).cuda()
    initial={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    init_id=digest({k:sha_tensor(v) for k,v in initial.items()})
    data=StreamData(cache,manifest,condition,smoke=kind=='smoke')
    anchors_before=data.text.clone()
    assert all(not x.requires_grad for x,_ in data.parts.values())
    c,temp=setting['c'],setting['temperature']
    lr=setting['lr']
    events=[]
    phases=CONFIG['schedules'][schedule]
    total_steps=0
    cursor={'phase_index':0,'epoch':0,'batch':0,'phase_steps':0,'phase_examples':0,'phase_seconds':0.}
    optimizer=None
    resume=path/'resume.pt'
    phase_records=[]
    if resume.exists():
        state=torch.load(resume,map_location='cpu',weights_only=False)
        assert state['id']==key, 'Resume identity mismatch'
        model.load_state_dict(state['model'])
        optimizer=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=CONFIG['weight_decay'])
        optimizer.load_state_dict(state['optimizer'])
        set_rng(state['rng'])
        events=state['events']; cursor=state['cursor']; total_steps=state['total_steps']; phase_records=state['phase_records']
    write(path/'identity.json',{'id':key,'identity':identity,'initialization_sha':init_id,'pid':os.getpid()})

    def snapshot():
        state={'id':key,'model':model.state_dict(),'optimizer':optimizer.state_dict() if optimizer else {},
               'rng':rng_state(),'events':events,'cursor':dict(cursor),'total_steps':total_steps,
               'phase_records':phase_records,'sampler':{'seed':manifest['seed'],'cursor':dict(cursor),
               'order':sampler(manifest['seed'],phases[min(cursor['phase_index'],len(phases)-1)],cursor['epoch'],len(data.parts[phases[min(cursor['phase_index'],len(phases)-1)]][0]))},
               'initialization_sha':init_id,'setting':setting,'identity':identity}
        save_tensor(resume,state)
        # Rewrite from checkpointed event list, eliminating orphan events after an interrupted write.
        tmp=path/'events.jsonl.tmp'
        with open(tmp,'w') as f:
            for e in events:
                f.write(json.dumps(e,allow_nan=False)+'\n')
        tmp.replace(path/'events.jsonl')
        return state

    def event(label,phase,epoch):
        model.eval()
        with torch.no_grad():
            e={'event':label,'phase':phase,'phase_index':cursor['phase_index'],'epoch':epoch,
               'phase_step':cursor['phase_steps'],'total_step':total_steps,
               'a2_examples':cursor['phase_examples'] if phase=='A2' else 0,
               'phase_examples':cursor['phase_examples'],'phase_seconds':cursor['phase_seconds'],
               **data.evaluate(model,c,temp,include_test=kind=='final')}
            e['diagnostics']=diagnostics(model(data.probe),data.text,c)
        events.append(e)
        model.train()

    if not events:
        event('initialization',phases[0],0)
    for pi in range(cursor['phase_index'],len(phases)):
        phase=phases[pi]
        phase_wall_start=time.perf_counter()
        phase_wall_previous=cursor.get('phase_wall_seconds',0.)
        x,y=data.parts[phase]
        if cursor['epoch']==0 and cursor['batch']==0 and cursor['phase_steps']==0:
            # Every phase resets optimizer, retains the actual final adapter iterate.
            optimizer=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=CONFIG['weight_decay'])
            event('phase_start',phase,0)
            snapshot()
        for epoch in range(cursor['epoch'],epochs):
            order=sampler(manifest['seed'],phase,epoch,len(x))
            batches=list(range(0,len(x),128))
            for bi in range(cursor['batch'],len(batches)):
                torch.cuda.synchronize()
                tick=time.perf_counter()
                idx=order[batches[bi]:batches[bi]+128]
                optimizer.zero_grad(set_to_none=True)
                # Normal path batch=128; OOM halves microbatch and accumulates exactly the same mean loss.
                microbatch=128
                while True:
                    try:
                        optimizer.zero_grad(set_to_none=True)
                        loss_sum=0.
                        for indices in np.array_split(idx,max(1,int(np.ceil(len(idx)/microbatch)))):
                            z=model(x[indices])
                            logits=-distance2(z,data.text,c)/temp
                            assert logits.shape==(len(indices),40), 'Training must compete over all 40 labels'
                            loss=F.cross_entropy(logits,y[indices],reduction='sum')/len(idx)
                            if not torch.isfinite(loss):
                                raise FloatingPointError('Nonfinite training loss')
                            loss.backward()
                            loss_sum+=float(loss.detach())
                        break
                    except torch.cuda.OutOfMemoryError:
                        if microbatch==1:
                            raise
                        microbatch=max(1,microbatch//2)
                        torch.cuda.empty_cache()
                grads=[p.grad for p in model.parameters()]
                if any(g is None or not torch.isfinite(g).all() for g in grads):
                    raise FloatingPointError('Missing/nonfinite adapter gradient')
                gradient_max=max(float(g.abs().max()) for g in grads)
                optimizer.step()
                torch.cuda.synchronize()
                cursor['phase_seconds']+=time.perf_counter()-tick
                cursor['phase_wall_seconds']=phase_wall_previous+time.perf_counter()-phase_wall_start
                total_steps+=1
                cursor['phase_steps']+=1
                cursor['phase_examples']+=len(idx)
                cursor['batch']=bi+1
                cursor['last_train_loss']=loss_sum
                cursor['last_gradient_max']=gradient_max
                early=phase=='A2' and epoch==0 and (cursor['phase_steps'] in [1,5,10] or cursor['phase_steps']%10==0)
                if early:
                    event('early_A2',phase,epoch+(bi+1)/len(batches))
                    events[-1].update({'train_loss':cursor['last_train_loss'],'gradient_max':cursor['last_gradient_max']})
                    snapshot()
                if interrupt_after is not None and total_steps==interrupt_after:
                    snapshot()
                    return {'interrupted':True,'id':key}
            cursor['epoch']=epoch+1
            cursor['batch']=0
            event('phase_end' if epoch+1==epochs else 'epoch',phase,epoch+1)
            events[-1].update({'train_loss':cursor['last_train_loss'],'gradient_max':cursor['last_gradient_max']})
            snapshot()
        if not any(r['index']==pi for r in phase_records):
            phase_records.append({'phase':phase,'index':pi,'seconds':cursor['phase_seconds'],
                                  'steps':cursor['phase_steps'],'examples':cursor['phase_examples'],
                                  'wall_seconds':phase_wall_previous+time.perf_counter()-phase_wall_start})
        # Boundary checkpoint contains complete optimizer/RNG/sampler state for its completed phase.
        state=snapshot()
        save_tensor(path/f'phase{pi}_{phase}.pt',state)
        cursor={'phase_index':pi+1,'epoch':0,'batch':0,'phase_steps':0,'phase_examples':0,'phase_seconds':0.}
        snapshot()
    changed=max(float((v.detach().cpu()-initial[k]).abs().max()) for k,v in model.state_dict().items())
    assert changed>0, 'Adapter did not change'
    assert torch.equal(data.text,anchors_before), 'Frozen text anchors changed'
    summary=(summarize_events(events) if kind=='final' else {'validation_score':float(np.mean([e['validation']['union']['accuracy'] for e in events if e['event']=='phase_end']))})
    result={'id':key,'identity':identity,'initialization_sha':init_id,'summary':summary,
            'optimizer_steps':total_steps,'phase_records':phase_records,'parameter_count':sum(p.numel() for p in model.parameters()),
            'adapter_max_change':changed,'text_anchors_unchanged':True,'peak_gpu_mib':torch.cuda.max_memory_allocated()/2**20,
            'artifact_hashes':{p.name:sha(p) for p in [path/'events.jsonl',*sorted(path.glob('phase*.pt'))]}}
    write(done,result)
    return result


def sha_tensor(tensor):
    import hashlib
    return hashlib.sha256(tensor.numpy().tobytes()).hexdigest()
