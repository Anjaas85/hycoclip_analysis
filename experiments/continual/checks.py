from __future__ import annotations
import copy
import json
import math
import tempfile
import time
import numpy as np
import torch
from torch.nn import functional as F
from .common import ART, CONFIG, code_id, digest, progress, read, write
from .engine import Adapter, StreamData, deterministic, initializer, rng_state, run_stream, sampler, set_rng
from .features import load_cache
from .geometry import diagnostics, distance2, euclidean2, lift, radial_distance2
from .metrics import normalized_auc, recovery, score_metrics
from hycoclip import lorentz as L


def numerical_checks():
    deterministic(0)
    results={}
    x=torch.randn(12,32,device='cuda',dtype=torch.float64)/math.sqrt(32)
    y=torch.randn(9,32,device='cuda',dtype=torch.float64)/math.sqrt(32)
    e=euclidean2(x,y)
    errors={}
    for c in [1.,.1,1e-4,1e-8]:
        h=distance2(x,y,c)
        native=L.pairwise_dist(lift(x,c),lift(y,c),c).square()
        if c>=.1:
            torch.testing.assert_close(h,native,rtol=1e-10,atol=1e-10)
        errors[str(c)]=float(((h-e).abs()/e).max())
        tx=lift(x,c)
        if c>=1e-4:
            torch.testing.assert_close(L.log_map0(tx,c),x,rtol=1e-7,atol=1e-7)
        stable_inverse=torch.asinh(math.sqrt(c)*tx.norm(dim=-1,keepdim=True))*tx/(math.sqrt(c)*tx.norm(dim=-1,keepdim=True))
        torch.testing.assert_close(stable_inverse,x,rtol=1e-10,atol=1e-10)
    assert errors['0.0001']<1e-3 and errors['1e-08']<1e-7
    results['float64_flat_limit_max_relative_errors']=errors
    results['repo_log_map_caveat']='At c=1e-8 the repo acosh(1+eps) floor biases log_map0; stable asinh inverse verified instead. No log map is used in training or feature extraction.'
    # Verify the rescaled large-radius computation against unclipped float64
    # Lorentz embeddings, then compare float32 values and backward gradients.
    high=torch.randn(8,32,device='cuda',dtype=torch.float64)
    high=high/high.norm(dim=-1,keepdim=True)*torch.tensor([0.,.01,1.,4.,5.,12.,30.,100.],device='cuda')[:,None]
    anchors=y[:5].clone()
    def unclipped(z,c):
        r=math.sqrt(c)*z.norm(dim=-1,keepdim=True)
        return torch.where(r>1e-8,torch.sinh(r)/r.clamp_min(1e-8),torch.ones_like(r))*z
    for c in [1.,.1,1e-4]:
        native=L.pairwise_dist(unclipped(high,c),unclipped(anchors,c),c).square()
        stable=radial_distance2(high,anchors,c)
        torch.testing.assert_close(stable,native,rtol=2e-9,atol=1e-8)
        hx=high.float().requires_grad_()
        actual=distance2(hx,anchors.float(),c)
        torch.testing.assert_close(actual.double(),native,rtol=5e-5,atol=2e-5)
        actual.sum().backward()
        assert torch.isfinite(hx.grad).all()
        hd=high.clone().requires_grad_()
        reference=L.pairwise_dist(unclipped(hd,c),unclipped(anchors,c),c).square().sum()
        reference.backward()
        # Origin differentiation of the explicit reference lift is singular;
        # compare nonzero rows and separately test zero gradients below.
        torch.testing.assert_close(hx.grad[1:].double(),hd.grad[1:],rtol=2e-3,atol=2e-3)
    results['large_radius_float64_value_and_float32_gradient_checks']=True
    for c in [0.,.1,1.,1e-4]:
        for base in [torch.zeros(3,32,device='cuda'),torch.randn(3,32,device='cuda')*.1]:
            z=base.clone().requires_grad_()
            d=distance2(z,base,c)
            assert torch.isfinite(d).all()
            d.sum().backward()
            assert torch.isfinite(z.grad).all()
            assert float(d.detach().diag().abs().max())<1e-5
    results['zero_nearzero_finite_backward']=True
    curve=[{'step':0,'examples':0,'accuracy':20.},{'step':1,'examples':128,'accuracy':50.},
           {'step':5,'examples':640,'accuracy':60.}]
    assert recovery(curve,10)['step']==0 and recovery(curve,10)['retention']
    assert recovery(curve,55)['censored']  # final observation alone does not confirm
    assert recovery(curve,45)['step']==1
    assert recovery(curve,90)['step'] is None
    assert abs(normalized_auc(curve)-51.)<1e-12
    results['auc_and_censoring']=True
    # Same 40-way logits, coarse probability sums (not class-argmax ancestor).
    logits=torch.full((40,40),-10.,device='cuda')
    logits[torch.arange(40),torch.arange(40)]=10
    labels=torch.arange(40,device='cuda')
    m=score_metrics(logits,labels,list(range(40)),list(range(20)),{str(i):i//2 for i in range(40)})
    assert m['union']['accuracy']==100 and m['union']['coarse_accuracy']==100
    # Fine argmax is class 0, but the summed mass of classes 2+3 selects coarse 1.
    unequal=torch.tensor([.4,.001,.3,.299]+[1e-9]*36,device='cuda').log().repeat(40,1)
    cm=score_metrics(unequal,labels,list(range(40)),list(range(2,22)),{str(i):i//2 for i in range(40)})
    assert cm['A']['accuracy']==0 and abs(cm['A']['coarse_accuracy']-10)<1e-4
    results['coarse_probability_sum_differs_from_fine_argmax_ancestor']=True
    a,b=Adapter(32,0).cuda(),Adapter(32,0).cuda()
    assert all(torch.equal(a.state_dict()[k],b.state_dict()[k]) for k in a.state_dict())
    assert torch.equal(a(x.float()),x.float())
    state=rng_state()
    expected=(torch.rand(4),torch.rand(4,device='cuda'),np.random.rand(4))
    set_rng(state)
    actual=(torch.rand(4),torch.rand(4,device='cuda'),np.random.rand(4))
    assert torch.equal(expected[0],actual[0]) and torch.equal(expected[1],actual[1]) and np.array_equal(expected[2],actual[2])
    results['paired_initialization_rng_restore']=True
    write(ART/'checks/numerical.json',results)
    return results


def smoke():
    progress('numerical and smoke checks','tuning, 108 final streams, analysis')
    results=numerical_checks()
    manifest=read(ART/'manifests/seed0.json')
    smoke_results=[]
    start=time.perf_counter()
    for backbone in CONFIG['backbones']:
        cache=load_cache(backbone)
        assert cache['images'].shape==(60000,512) and cache['text'].shape==(100,512)
        for geometry,c in [('euclidean',0.),('hyperbolic',.1),('nearflat',1e-4)]:
            setting={'lr':.001,'c':c,'temperature':initializer(cache,manifest,c)*.5,'name':geometry}
            path=ART/f'smoke/{code_id()}/{backbone}-{geometry}'
            r=run_stream(cache,manifest,'related',setting,'history',2,path,kind='smoke')
            assert r['optimizer_steps']==12
            smoke_results.append({'backbone':backbone,'geometry':geometry,'steps':r['optimizer_steps'],
                                  'seconds':sum(p['seconds'] for p in r['phase_records']),
                                  'seconds_per_smoke_epoch':sum(p['seconds'] for p in r['phase_records'])/6,
                                  'peak_gpu_mib':r['peak_gpu_mib']})
        # Flat-limit verification on actual common coordinates, not random features alone.
        probe=(cache['images'][sorted(manifest['related']['A1'])[:128]]*cache['scale']).cuda()
        text=(cache['text'][manifest['related']['vocabulary']]*cache['scale']).cuda()
        results[f'{backbone}_nearflat']=diagnostics(probe,text,1e-4)
        assert results[f'{backbone}_nearflat']['distance_relative_difference_mean']<.01
        # Exact interrupted-vs-uninterrupted run, actual cached features and Adam state.
        setting={'lr':.001,'c':.1,'temperature':initializer(cache,manifest,.1),'name':'resume_check'}
        base=ART/f'checks/resume/{code_id()}/{backbone}'
        full=run_stream(cache,manifest,'related',setting,'history',2,base/'full',kind='smoke')
        if not (base/'resumed/complete.json').exists():
            run_stream(cache,manifest,'related',setting,'history',2,base/'resumed',kind='smoke',interrupt_after=2)
        resumed=run_stream(cache,manifest,'related',setting,'history',2,base/'resumed',kind='smoke')
        f=torch.load(base/'full/resume.pt',map_location='cpu',weights_only=False)
        r=torch.load(base/'resumed/resume.pt',map_location='cpu',weights_only=False)
        diff=max(float((f['model'][k]-r['model'][k]).abs().max()) for k in f['model'])
        assert diff==0., diff
        assert full['optimizer_steps']==resumed['optimizer_steps']
        assert len(f['events'])==len(r['events'])
        for ef,er in zip(f['events'],r['events']):
            assert ef['validation']==er['validation']
        results[f'{backbone}_resume_max_absolute_difference']=diff
        # Short overfit check: all-40 competition, 160 examples containing all A classes.
        deterministic(0)
        data=StreamData(cache,manifest,'related',smoke=True)
        model=Adapter(512,0).cuda()
        optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=1e-4)
        x,y=data.parts['A1']
        temp=initializer(cache,manifest,0)*.5
        with torch.no_grad():
            before=float(F.cross_entropy(-distance2(model(x),data.text,0)/temp,y))
        tick=time.perf_counter()
        for step in range(200):
            idx=sampler(0,'A1',step,len(x))[:128]
            optimizer.zero_grad()
            loss=F.cross_entropy(-distance2(model(x[idx]),data.text,0)/temp,y[idx])
            assert torch.isfinite(loss)
            loss.backward(); optimizer.step()
        torch.cuda.synchronize()
        with torch.no_grad():
            after=float(F.cross_entropy(-distance2(model(x),data.text,0)/temp,y))
            acc=100*float((-distance2(model(x),data.text,0)).argmax(-1).eq(y).float().mean())
        assert after<before*.9 and acc>25., (before,after,acc)
        results[f'{backbone}_overfit']={'initial_loss':before,'final_loss':after,'training_accuracy':acc,
                                      'seconds_per_update':(time.perf_counter()-tick)/200}
    results['smoke']=smoke_results
    results['wall_seconds']=time.perf_counter()-start
    # Projection from actual 128-example adapter updates; tuning and full evaluation overhead are separate.
    seconds_per_step=np.mean([r['seconds']/r['steps'] for r in smoke_results])
    total_final_steps=6*2*3*(90+60+90)*36
    results['projection']={'final_optimizer_steps':total_final_steps,
                           'measured_seconds_per_update':float(seconds_per_step),
                           'projected_seconds_per_full_epoch':float(seconds_per_step*36),
                           'projected_final_training_seconds_excluding_evaluation_io':float(seconds_per_step*total_final_steps)}
    results['code']=code_id()
    write(ART/'checks/smoke.json',results)
    progress('smoke passed','bounded tuning and 108 final streams, analysis',json.dumps(results['projection']))
