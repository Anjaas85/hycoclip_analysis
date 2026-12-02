from __future__ import annotations
import numpy as np
import torch
from torch.nn import functional as F


def score_metrics(logits, labels, classes, A, class_to_coarse):
    assert logits.shape[1]==40 and len(classes)==40, 'Phase-mask/task-ID leakage'
    probs=logits.softmax(-1)
    pred=logits.argmax(-1)
    fine=torch.tensor(classes,device=labels.device)
    target_coarse=torch.tensor([class_to_coarse[str(int(f))] for f in classes],device=labels.device)
    represented=torch.unique(target_coarse,sorted=True)
    coarse_probs=torch.stack([probs[:,target_coarse==c].sum(-1) for c in represented],-1)
    coarse_pred=represented[coarse_probs.argmax(-1)]
    true_coarse=target_coarse[labels]
    losses=F.cross_entropy(logits,labels,reduction='none')
    is_a=torch.isin(fine[labels],torch.tensor(A,device=labels.device))
    result={}
    for group,mask in [('A',is_a),('B',~is_a),('union',torch.ones_like(is_a))]:
        result[group]={'accuracy':100*float((pred[mask]==labels[mask]).float().mean()),
                       'cross_entropy':float(losses[mask].mean()),
                       'coarse_accuracy':100*float((coarse_pred[mask]==true_coarse[mask]).float().mean()),
                       'n':int(mask.sum())}
    result['per_class']={str(f):100*float((pred[labels==j]==j).float().mean()) for j,f in enumerate(classes)}
    return result


def normalized_auc(observations, xmax=None, axis='examples', key='accuracy'):
    points={int(o[axis]):float(o[key]) for o in observations}
    xs=np.array(sorted(points),dtype=float)
    ys=np.array([points[int(x)] for x in xs])
    if xmax is not None:
        assert xs[0]<=xmax<=xs[-1]
        ys=np.r_[ys[xs<xmax],np.interp(xmax,xs,ys)]
        xs=np.r_[xs[xs<xmax],xmax]
    if len(xs)<2 or xs[-1]==xs[0]:
        return float(ys[0])
    return float(np.trapezoid(ys,xs)/(xs[-1]-xs[0]))


def recovery(observations, target):
    # Already met before any update is retention, independent of future behavior.
    if observations[0]['accuracy']>=target:
        return {'target':target,'step':0,'examples':0,'retention':True,'censored':False}
    for a,b in zip(observations,observations[1:]):
        if a['accuracy']>=target and b['accuracy']>=target:
            return {'target':target,'step':a['step'],'examples':a['examples'],'confirmation_step':b['step'],
                    'retention':False,'censored':False}
    return {'target':target,'step':None,'examples':None,'retention':False,'censored':True,
            'censor_step':observations[-1]['step'],'censor_examples':observations[-1]['examples']}


def summarize_events(events):
    endpoints=[e for e in events if e['event']=='phase_end']
    a1=next((e for e in endpoints if e['phase']=='A1'),None)
    before=next(e for e in events if e['phase']=='A2' and e['event']=='phase_start')
    after=endpoints[-1]
    b_end=[e for e in endpoints if e['phase']=='B'][-1]
    b_start=[e for e in events if e['phase']=='B' and e['event']=='phase_start'][-1]
    result={}
    for split in ['validation','test']:
        curve=[{'step':e['phase_step'],'examples':e['a2_examples'],'accuracy':e[split]['A']['accuracy']}
               for e in events if e['phase']=='A2']
        result[split]={'A2_start':before[split]['A']['accuracy'],
                       'A2_end':after[split]['A']['accuracy'],'B_end':after[split]['B']['accuracy'],
                       'union_end':after[split]['union']['accuracy'],
                       'A2_auc_first_epoch':normalized_auc(curve,xmax=4500),
                       'A2_auc_whole':normalized_auc(curve),
                       'B_learning_gain':b_end[split]['B']['accuracy']-events[0][split]['B']['accuracy'],
                       'B_gain_during_last_B_phase':b_end[split]['B']['accuracy']-b_start[split]['B']['accuracy'],
                       'B_forgetting_after_return':b_end[split]['B']['accuracy']-after[split]['B']['accuracy']}
        if a1:
            result[split]['A1_end']=a1[split]['A']['accuracy']
            result[split]['A_forgetting']=a1[split]['A']['accuracy']-before[split]['A']['accuracy']
        else:
            result[split]['A1_end']=None
            result[split]['A_forgetting']=None
    # Threshold targets are defined ONLY by this run's own A1 validation endpoint.
    result['recovery_validation']={}
    if a1:
        curve=[{'step':e['phase_step'],'examples':e['a2_examples'],'accuracy':e['validation']['A']['accuracy']}
               for e in events if e['phase']=='A2']
        result['recovery_validation']={str(q):recovery(curve,q*a1['validation']['A']['accuracy']) for q in [.9,.95,1.]}
    return result
