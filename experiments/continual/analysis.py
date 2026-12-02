from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .common import ART, CONFIG, REPORTS, code_id, progress, read, sha, write
from .features import load_cache
from .metrics import recovery, score_metrics

OUT=REPORTS/'continual_hycoclip'
COLORS={'euclidean':'#2878b5','hyperbolic':'#cf4e35','nearflat':'#6b9254'}


def table(df,decimals=3):
    df=df.copy()
    for c in df.columns:
        if pd.api.types.is_float_dtype(df[c]):
            df[c]=df[c].map(lambda x: '' if pd.isna(x) else f'{x:.{decimals}f}')
    lines=['| '+' | '.join(map(str,df.columns))+' |','| '+' | '.join(['---']*len(df.columns))+' |']
    lines+=['| '+' | '.join(str(x).replace('|','/') for x in row)+' |' for row in df.itertuples(index=False,name=None)]
    return '\n'.join(lines)


def savefig(name):
    plt.tight_layout()
    plt.savefig(OUT/f'{name}.png',dpi=170,bbox_inches='tight')
    plt.close()


def band(ax,frame,x,y,label,color):
    grouped=frame.groupby(x)[y].agg(['mean','std']).sort_index()
    ax.plot(grouped.index,grouped['mean'],label=label,color=color)
    ax.fill_between(grouped.index,grouped['mean']-grouped['std'].fillna(0),grouped['mean']+grouped['std'].fillna(0),alpha=.15,color=color)


def summarize():
    OUT.mkdir(exist_ok=True,parents=True)
    queue=read(ART/'queue.json')
    assert queue['code']==code_id(), 'Report code must match final run code'
    selected=read(ART/'selected.json') if (ART/'selected.json').exists() else {}
    summary_rows=[]; event_rows=[]; per_class=[]; diag_rows=[]; recovery_rows=[]
    events_by_run={}
    status=[]
    for name,task in queue['tasks'].items():
        status.append({'run':name,**task})
        if task['status']!='completed':
            continue
        path=ART/task['path']
        assert sha(path/'complete.json')==task['complete_sha256']
        result=read(path/'complete.json')
        assert result['id']==task['id']
        for f,h in result['artifact_hashes'].items():
            assert sha(path/f)==h
        info={k:task[k] for k in ['backbone','geometry','condition','seed','schedule']}
        events=[json.loads(line) for line in (path/'events.jsonl').read_text().splitlines()]
        events_by_run[name]=events
        for split in ['validation','test']:
            row={'run':name,**info,'split':split,**result['summary'][split],
                 'optimizer_steps':result['optimizer_steps'],'parameter_count':result['parameter_count'],
                 'peak_gpu_mib':result['peak_gpu_mib'],'training_seconds':sum(p['seconds'] for p in result['phase_records']),
                 'phase_wall_seconds':sum(p['wall_seconds'] for p in result['phase_records']),
                 'run_id':result['id'],'initialization_sha':result['initialization_sha']}
            summary_rows.append(row)
        for q,v in result['summary']['recovery_validation'].items():
            recovery_rows.append({'run':name,**info,'fraction':q,**v})
        for e in events:
            base={'run':name,**info,**{k:e[k] for k in ['event','phase','phase_index','epoch','phase_step','total_step','a2_examples','phase_examples','phase_seconds']}}
            for split in ['validation','test']:
                for group in ['A','B','union']:
                    event_rows.append({**base,'split':split,'group':group,**e[split][group]})
                for f,acc in e[split]['per_class'].items():
                    per_class.append({**base,'split':split,'fine_class':f,'accuracy':acc})
            d=e['diagnostics']
            diag_rows.append({**base,**{k:v for k,v in d.items() if not isinstance(v,list)},
                              **{f'tangent_radius_q{i}':v for i,v in enumerate(d['tangent_radius_quantiles'])},
                              **{f'sqrt_c_radius_q{i}':v for i,v in enumerate(d.get('sqrt_c_radius_quantiles',[]))}})
    sdf=pd.DataFrame(summary_rows); edf=pd.DataFrame(event_rows); ddf=pd.DataFrame(diag_rows)
    pd.DataFrame(status).to_csv(OUT/'run_status.csv',index=False)
    if sdf.empty:
        (REPORTS/'continual_hycoclip_pilot.md').write_text('# Continual HyCoCLIP pilot — incomplete\n\nNo final stream completed. See progress report and queue.\n')
        return
    assert sdf.groupby(['backbone','seed']).initialization_sha.nunique().max()==1, 'Paired initializations differ'
    sdf.to_csv(OUT/'per_seed.csv',index=False)
    edf.to_csv(OUT/'events.csv',index=False)
    pd.DataFrame(per_class).to_csv(OUT/'per_class.csv',index=False)
    ddf.to_csv(OUT/'curvature_diagnostics.csv',index=False)
    rdf=pd.DataFrame(recovery_rows)
    rdf.to_csv(OUT/'validation_recovery_thresholds.csv',index=False)
    metrics=['A1_end','A_forgetting','B_learning_gain','B_gain_during_last_B_phase','B_forgetting_after_return','A2_start','A2_end','B_end','union_end','A2_auc_first_epoch','A2_auc_whole']
    group=['backbone','geometry','condition','schedule','split']
    agg=sdf.groupby(group)[metrics].agg(['mean','std','count'])
    agg.columns=['_'.join(x) for x in agg.columns]
    agg.reset_index().to_csv(OUT/'aggregate.csv',index=False)
    # Paired geometry effects at each seed; core contrasts hold the pretrained system fixed.
    paired=[]
    for backbone,condition,schedule,split in sdf[['backbone','condition','schedule','split']].drop_duplicates().itertuples(index=False,name=None):
        subset=sdf[(sdf.backbone==backbone)&(sdf.condition==condition)&(sdf.schedule==schedule)&(sdf.split==split)]
        e=subset[subset.geometry=='euclidean'].set_index('seed')
        for geometry in ['hyperbolic','nearflat']:
            h=subset[subset.geometry==geometry].set_index('seed')
            for seed in sorted(set(e.index)&set(h.index)):
                paired.append({'backbone':backbone,'condition':condition,'schedule':schedule,'split':split,'geometry':geometry,'seed':seed,
                               **{m:float(h.loc[seed,m]-e.loc[seed,m]) for m in metrics}})
    pdf=pd.DataFrame(paired)
    pdf.to_csv(OUT/'paired_geometry_differences.csv',index=False)
    interaction=[]
    for (backbone,geometry,schedule,split,seed),g in pdf.groupby(['backbone','geometry','schedule','split','seed']):
        if len(g)==2:
            g=g.set_index('condition')
            interaction.append({'backbone':backbone,'geometry':geometry,'schedule':schedule,'split':split,'seed':seed,
                                **{m:float(g.loc['related',m]-g.loc['unrelated',m]) for m in metrics}})
    idf=pd.DataFrame(interaction)
    idf.to_csv(OUT/'paired_overlap_interactions.csv',index=False)
    # Equal-A2-exposure controls and descriptive common-start remaining budgets.
    controls=[]; remaining=[]
    for (backbone,geometry,condition,seed,split),g in sdf.groupby(['backbone','geometry','condition','seed','split']):
        g=g.set_index('schedule')
        if 'history' not in g.index:
            continue
        hist=g.loc['history']
        for control in ['no_history','exposure_matched']:
            if control not in g.index:
                continue
            other=g.loc[control]
            info={'backbone':backbone,'geometry':geometry,'condition':condition,'seed':seed,'split':split,'control':control}
            controls.append({**info,**{m:float(hist[m]-other[m]) for m in ['A2_start','A2_end','A2_auc_first_epoch','A2_auc_whole']}})
            if split!='validation':
                continue
            he=events_by_run[hist['run']]; ce=events_by_run[other['run']]
            curves=[[{'step':e['phase_step'],'examples':e['a2_examples'],'accuracy':e['validation']['A']['accuracy']} for e in es if e['phase']=='A2'] for es in [he,ce]]
            common_start=max(curves[0][0]['accuracy'],curves[1][0]['accuracy'])
            common_target=hist['A1_end']
            for label,curve in zip(['history',control],curves):
                start=recovery(curve,common_start)
                target=recovery(curve,common_target)
                remaining.append({**info,'schedule':label,'common_start_accuracy':common_start,'common_target_accuracy':common_target,
                                  'overlapping_start_reached':not start['censored'],
                                  'remaining_examples':max(0,target['examples']-start['examples']) if not start['censored'] and not target['censored'] else None,
                                  'censored':start['censored'] or target['censored'],
                                  'interpretation':'descriptive crossing budgets; not a controlled starting-state match'})
    cdf=pd.DataFrame(controls)
    cdf.to_csv(OUT/'paired_history_advantages.csv',index=False)
    pd.DataFrame(remaining).to_csv(OUT/'overlap_remaining_budgets.csv',index=False)
    # Native frozen references, using the same all-40 vocabularies.
    native=[]
    for backbone in CONFIG['backbones']:
        cache=load_cache(backbone)
        for seed in CONFIG['seeds']:
            m=read(ART/f'manifests/seed{seed}.json')
            for condition in CONFIG['conditions']:
                classes=m[condition]['vocabulary']
                lut={f:j for j,f in enumerate(classes)}
                for split in ['validation','test']:
                    ids=m[condition][split]
                    import torch
                    labels=torch.tensor([lut[int(cache['fine'][i])] for i in ids])
                    values=score_metrics(cache['native_scores'][ids][:,classes],labels,classes,m['A'],m['class_to_coarse'])
                    native.append({'backbone':backbone,'seed':seed,'condition':condition,'split':split,
                                   **{f'{group}_{k}':v for group in ['A','B','union'] for k,v in values[group].items()}})
    pd.DataFrame(native).to_csv(OUT/'native_frozen_references.csv',index=False)
    if (ART/f'tuning/{code_id()}/sweep.json').exists():
        pd.DataFrame(read(ART/f'tuning/{code_id()}/sweep.json')).to_csv(OUT/'tuning_sweep.csv',index=False)
    make_plots(sdf,edf,ddf,pdf,idf,cdf)
    complete=sum(t['status']=='completed' for t in queue['tasks'].values())
    failed=sum(t['status']=='failed' for t in queue['tasks'].values())
    report(sdf,ddf,pdf,idf,cdf,rdf,selected,complete,failed)
    write(OUT/'analysis_manifest.json',{'code':code_id(),'completed':complete,'failed':failed,
                                       'outputs':{p.name:sha(p) for p in OUT.iterdir() if p.suffix in ['.csv','.png']}})
    progress('complete' if complete==108 else f'partial analysis {complete}/108',
             'none' if complete==108 else f'{108-complete} final streams',
             str(REPORTS/'continual_hycoclip_pilot.md'))


def make_plots(sdf,edf,ddf,pdf,idf,cdf):
    plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(2,2,figsize=(13,8),sharey=True)
    for ai,backbone in enumerate(CONFIG['backbones']):
        for bi,condition in enumerate(CONFIG['conditions']):
            ax=axes[ai,bi]
            for geom in COLORS:
                for group,style in [('A','-'),('B','--')]:
                    frame=edf[(edf.backbone==backbone)&(edf.condition==condition)&(edf.geometry==geom)&(edf.schedule=='history')&(edf.split=='test')&(edf.group==group)&(edf.event.isin(['initialization','epoch','phase_end']))].copy()
                    frame['stream_epoch']=frame.phase_index*30+frame.epoch
                    band(ax,frame,'stream_epoch','accuracy',f'{geom} {group}',COLORS[geom])
                    ax.lines[-1].set_linestyle(style)
            ax.axvline(30,color='gray',ls=':'); ax.axvline(60,color='gray',ls=':')
            ax.set(title=f'{backbone} / {condition}',xlabel='Stream epoch (A1 → B → A2)',ylabel='Test accuracy (%)')
    axes[0,0].legend(ncol=2,fontsize=7)
    savefig('stream_A_B')
    for split in ['validation','test']:
        fig,axes=plt.subplots(2,3,figsize=(16,8),sharey=True)
        for ai,backbone in enumerate(CONFIG['backbones']):
            for bi,geom in enumerate(COLORS):
                ax=axes[ai,bi]
                for ci,condition in enumerate(CONFIG['conditions']):
                    for si,schedule in enumerate(CONFIG['schedules']):
                        frame=edf[(edf.backbone==backbone)&(edf.condition==condition)&(edf.geometry==geom)&(edf.schedule==schedule)&(edf.split==split)&(edf.group=='A')&(edf.phase=='A2')]
                        band(ax,frame,'a2_examples','accuracy',f'{condition}/{schedule}',plt.cm.tab10(ci*3+si))
                        ax.lines[-1].set_linestyle(['-','--',':'][si])
                ax.set(title=f'{backbone} / {geom}',xlabel='Cumulative A2 examples presented',ylabel=f'{split} A accuracy (%)')
                # Exact piecewise mapping: 35 full batches and one 20-example batch per epoch.
                sec=ax.secondary_xaxis('top',functions=(lambda x:np.floor(x/4500)*36+np.minimum(np.mod(x,4500)/128,35)+np.maximum(np.mod(x,4500)-4480,0)/20,lambda s:np.floor(s/36)*4500+np.minimum(np.mod(s,36),35)*128+np.maximum(np.mod(s,36)-35,0)*20))
                sec.set_xlabel('A2 optimizer steps')
        axes[0,0].legend(fontsize=6)
        savefig(f'A2_recovery_{split}')
    fig,axes=plt.subplots(2,3,figsize=(14,8))
    for ai,backbone in enumerate(CONFIG['backbones']):
        for bi,metric in enumerate(['A_forgetting','A2_auc_first_epoch','A2_auc_whole']):
            ax=axes[ai,bi]
            for gi,geom in enumerate(['hyperbolic','nearflat']):
                for ci,condition in enumerate(CONFIG['conditions']):
                    frame=pdf[(pdf.backbone==backbone)&(pdf.geometry==geom)&(pdf.condition==condition)&(pdf.schedule=='history')&(pdf.split=='test')]
                    xp=gi*2+ci
                    ax.scatter(xp+np.linspace(-.12,.12,len(frame)),frame[metric],color=COLORS[geom])
                    if len(frame):
                        ax.errorbar(xp,frame[metric].mean(),yerr=frame[metric].std(),color='black',fmt='_',capsize=3)
            ax.axhline(0,color='gray',lw=1)
            ax.set(title=f'{backbone}: {metric}',ylabel='Geometry − tuned Euclidean (pp)',xticks=range(4),xticklabels=['H related','H unrelated','flat related','flat unrelated'])
            ax.tick_params(axis='x',rotation=25)
    savefig('paired_geometry_effects')
    fig,axes=plt.subplots(1,3,figsize=(14,4))
    for ax,metric in zip(axes,['A_forgetting','A2_auc_first_epoch','A2_auc_whole']):
        labels=[]
        for i,(backbone,geometry) in enumerate([(b,g) for b in CONFIG['backbones'] for g in ['hyperbolic','nearflat']]):
            f=idf[(idf.backbone==backbone)&(idf.geometry==geometry)&(idf.schedule=='history')&(idf.split=='test')]
            labels.append(f'{backbone}\n{geometry}')
            ax.scatter(i+np.linspace(-.12,.12,len(f)),f[metric],color=COLORS[geometry])
            if len(f):
                ax.errorbar(i,f[metric].mean(),yerr=f[metric].std(),fmt='_',color='black',capsize=3)
        ax.axhline(0,color='gray',lw=1)
        ax.set(title=metric,xticks=range(4),xticklabels=labels,ylabel='(H−E related) − (H−E unrelated), pp')
    savefig('related_unrelated_interaction')
    fig,axes=plt.subplots(2,2,figsize=(12,8))
    for ai,backbone in enumerate(CONFIG['backbones']):
        for geom in ['hyperbolic','nearflat']:
            f=ddf[(ddf.backbone==backbone)&(ddf.geometry==geom)&(ddf.schedule=='history')&(ddf.event.isin(['epoch','phase_end']))].copy()
            f['stream_epoch']=f.phase_index*30+f.epoch
            band(axes[ai,0],f,'stream_epoch','sqrt_c_radius_q2',geom,COLORS[geom])
            band(axes[ai,1],f,'stream_epoch','distance_relative_difference_mean',geom,COLORS[geom])
        axes[ai,0].set(title=f'{backbone}: median sqrt(c) ||v||',xlabel='Stream epoch')
        axes[ai,1].set(title=f'{backbone}: mean |dH²−dE²|/dE²',xlabel='Stream epoch')
        for ax in axes[ai]:
            ax.axvline(30,color='gray',ls=':'); ax.axvline(60,color='gray',ls=':'); ax.legend()
    savefig('curvature_nearflat_diagnostics')


def report(sdf,ddf,pdf,idf,cdf,rdf,selected,completed,failed):
    lines=['# Controlled CLIP / HyCoCLIP continual-learning pilot','',
           f'**Actual execution: {completed}/108 final streams completed; {failed} failed.** '
           'Smoke and tuning runs are separate. All reported final runs use 30 epochs per phase.','',
           'This pilot tests a shared image-feature residual adapter above frozen image and text encoders. '
           'It cannot establish encoder-level forgetting or acquisition of new concepts from scratch; pretrained encoders may already know CIFAR-100 categories.','',
           '## Protocol and reproducibility','',
           'Official CIFAR-100 train/test separation; seeds 0, 1, 2; 20 A classes and 20 disjoint B classes per stream. '
           'Related B shares A’s ten superclasses; unrelated B uses the other ten. Each class reserves 50 official training images for validation. '
           'A1/A2 have disjoint 225-image sets per class; each B uses 225 and leaves 225 unused. Every phase trains 4,500 examples. '
           'All predictions always compete over the same known 40-label union, including A1. Superclasses never enter training or selection.','',
           'Schedules are A1→B→A2, B→A2 (no history), and B→B→A2 (exposure matched). The last replaces prior A exposure with extra B exposure and is consequently an imperfect exposure control. '
           'The adapter is x+W2(GELU(W1(x))), width 64, bias free, W2 initially zero, and 65,536 trainable parameters. '
           'Both geometry arms of each backbone receive identical full-dimensional raw features and paired W1 initialization. '
           'AdamW uses batch 128 (last batch 20), weight decay 1e-4, constant selected LR, and resets its state at every boundary while retaining final adapter weights. '
           'There are 36 updates/epoch; history/exposure schedules have 3,240 updates, no-history 2,160. No prefixes were reused.','',
           f'Code/config SHA256: `{code_id()}`. Full source, manifests, raw events, phase checkpoints, optimizer/RNG/sampler states, hashes and queue are local under `artifacts/continual/`. '
           'Resolved dependencies and commands are in `experiments/continual/`. Cache and checkpoint binaries are gitignored.','']
    gpu=read(ART/'gpu.json')
    lines+=['GPU: '+json.dumps(gpu['selected'])+'; selected by UUID before Python imports torch, mapped to cuda:0.','']
    meta=read(ART/'checkpoints.json')
    lines += [f"Official source: `avik-pal/hycoclip`, revision `{meta['revision']}`. Native HyCoCLIP scoring follows the repo evaluation’s Lorentz inner product; native CLIP uses cosine. They are frozen sanity references, not the matched squared-distance training arms.",'']
    for backbone in CONFIG['backbones']:
        ck=meta['models'][backbone]; cm=read(ART/f'cache/{backbone}.json')
        lines += [f"- **{backbone}**: `{ck['config']}`; checkpoint SHA256 `{ck['sha256']}`; cache `{cm['id']}`. Strict loading: missing={cm['missing_keys']}, unexpected={cm['unexpected_keys']}. "
                  f"Training-only scale={cm['scale']:.9g} from {cm['scale_n']} images; extraction {cm['seconds']:.1f}s, peak {cm['peak_gpu_mib']:.1f} MiB; native 100-class test accuracy {cm['test_native_100class_accuracy']:.2f}%."]
    lines+=['','CLIP cache contains genuine projected features before normalization. HyCoCLIP contains those projected features multiplied by the learned image/text alpha **before** exp_map0. '
            'Native embedding/logit reconstruction is checked against the actual forward path. A common scalar, inverse RMS image-vector norm over official training images excluding all seeds’ validation IDs, '
            'is applied to images and text alike. No individual-vector normalization removes radial variation. This adapted coordinate system intentionally differs from the native HyCoCLIP operating point.','',
            '## Tuning and numerical checks','',
            'Seed-0 validation only: eight trials per backbone/geometry, each five epochs per phase in both B conditions. '
            'Selection averages union accuracy over all three endpoints and both streams. LR {1e-4,1e-3}; Euclidean temperature multipliers {0.5,2,1,4}; '
            'hyperbolic multipliers {0.5,2} and c {0.1,1}. Temperature is the average over the two unions of median positive image-to-anchor squared distances '
            'for the first 1,024 sorted seed-0 A1 training IDs, floored at 1e-8, times its multiplier. Temperatures stay fixed during training. '
            'Near-flat c=1e-4 inherits the selected hyperbolic LR/temperature without retuning; its comparison with tuned Euclidean therefore includes different hyperparameters. '
            'No test trajectories were evaluated in tuning. [Full sweep](continual_hycoclip/tuning_sweep.csv).','']
    settings=[]
    for b,v in selected.get('backbones',{}).items():
        for g,r in v.items():
            s=r['setting']
            settings.append({'backbone':b,'geometry':g,'LR':s['lr'],'temperature':s['temperature'],'sectional_curvature':-s['c'],
                             'validation_selection_score':r.get('validation_score',np.nan)})
    lines += [table(pd.DataFrame(settings),6),'']
    checks=read(ART/'checks/smoke.json')
    lines += ['Numerical and protocol checks passed: split leakage/class overlap, fixed 40-way logits, frozen encoders/anchors, changed shared adapter, paired initialization, '
              'strict checkpoints and reconstructed native features/logits, zero/near-zero distances and finite gradients, native Lorentz distance agreement, '
              'float64 Euclidean limit, actual-feature near-flat distances/predictions, exact interrupted/resumed adapter weights and validation metrics, '
              'AUC and retention/censoring edge cases, subset learning, and all six A→B→A smoke arms. '
              'The repo stores Lorentz spatial coordinates and uses exp0(v)=sinh(sqrt(c)||v||)v/(sqrt(c)||v||). '
              'The squared-distance implementation uses the equivalent asinh identity and a documented small-delta series to avoid acosh singularities and flat-limit cancellation; '
              'it does not change metrics. At dimensionless radius above 4 it evaluates the exact Lorentz cosh law with exponential rescaling and logs, avoiding ambient cancellation and the repo cap. Float32 distances/gradients were checked against float64 unclipped Lorentz computations through radius 100. The repo log_map0 epsilon floor is biased at the tiny verification curvature c=1e-8; '
              'a stable asinh inverse verifies that case. No log map is used in training/extraction. Nonfinite values raise errors. The initial sweep stopped at the native exp-map cap; after this implementation fix all 64 bounded tuning streams were rerun under the new code hash, with the same grid and no old scores used for selection. The historical failure is preserved in artifacts/continual/initial_geometry_failure.json.','',
              'Measured smoke training projection (excludes evaluation/checkpoint overhead): `'+json.dumps(checks['projection'])+'`. '
              f"Final phase training runtime summed across all completed streams: {sdf[sdf.split=='test'].training_seconds.sum()/3600:.3f} hours. "
              f"Largest recorded training memory: {sdf.peak_gpu_mib.max():.1f} MiB. "
              'Raw phase runtimes, actual optimizer counts and peak memory are in per-run complete.json and per_seed.csv.','',
              '## Results','',
              'Values below are **mean ± sample standard deviation across three paired seeds**, in percentage points. '
              'Three seeds are a pilot, and partitions change B composition and the candidate union along with semantic overlap. '
              'There is no perfectly isolated causal semantic-overlap effect here. Positive geometry differences indicate higher values; lower A forgetting is preferable.','']
    def compact(frame,cols,groups):
        rows=[]
        for key,g in frame.groupby(groups):
            if not isinstance(key,tuple): key=(key,)
            row=dict(zip(groups,key))
            for c in cols:
                vals=g[c].dropna()
                fmt='.2e' if c in ['distance_relative_difference_mean','manifold_max_relative_error_float64'] else '.2f'
                row[c]=(format(vals.mean(),fmt)+' ± '+format(vals.std(ddof=1),fmt)) if len(vals)>1 else format(vals.mean(),fmt)
            rows.append(row)
        return table(pd.DataFrame(rows),2)
    hist=sdf[(sdf.schedule=='history')&(sdf.split=='test')]
    lines += [compact(hist,['A1_end','A_forgetting','A2_start','A2_auc_first_epoch','A2_auc_whole','A2_end','B_end'],['backbone','geometry','condition']),'',
              'Within-backbone paired hyperbolic-minus-Euclidean test differences:','',
              compact(pdf[(pdf.schedule=='history')&(pdf.split=='test')&(pdf.geometry=='hyperbolic')],['A_forgetting','A2_auc_first_epoch','A2_auc_whole','A2_end'],['backbone','condition']),'',
              'Related-minus-unrelated interaction in those paired geometry differences:','',
              compact(idf[(idf.schedule=='history')&(idf.split=='test')&(idf.geometry=='hyperbolic')],['A_forgetting','A2_auc_first_epoch','A2_auc_whole'],['backbone']),'',
              'History-minus-control differences at identical A2 exposure; start advantages are retention:','',
              compact(cdf[cdf.split=='test'],['A2_start','A2_auc_first_epoch','A2_auc_whole','A2_end'],['backbone','geometry','condition','control']),'']
    lines += ['All per-seed validation/test results, B learning gain and B forgetting, union/coarse metrics and per-class trajectories are in '
              '[per_seed.csv](continual_hycoclip/per_seed.csv), [aggregate.csv](continual_hycoclip/aggregate.csv), '
              '[events.csv](continual_hycoclip/events.csv) and [per_class.csv](continual_hycoclip/per_class.csv). '
              '[Native frozen 40-class references](continual_hycoclip/native_frozen_references.csv) use each stream’s exact vocabulary.','',
              'Recovery thresholds are 90%, 95%, and 100% of each history run’s **own end-A1 validation accuracy**; target values and '
              'two-observation confirmation steps are retained in [validation_recovery_thresholds.csv](continual_hycoclip/validation_recovery_thresholds.csv). '
              'Pre-A2 targets already met are step-zero retention. Unreached/unconfirmed targets are censored with blank step/example fields. '
              'Different methods have different targets, so threshold times alone cannot rank them fairly. Test trajectories and test AUC are descriptive after selection.','']
    if len(rdf):
        counts=rdf.groupby(['backbone','geometry','fraction']).agg(total=('censored','size'),censored=('censored','sum'),retention=('retention','sum')).reset_index()
        lines += [table(counts,0),'']
    lines += ['[Descriptive remaining recovery budgets](continual_hycoclip/overlap_remaining_budgets.csv) compare crossings within overlapping starting-accuracy ranges. '
              'They are sparse-observation budgets with censoring, not a controlled match of hidden states. '
              'Higher starting accuracy is retention; subsequent history advantages are recovery/savings evidence subject to starting-performance and exposure confounds. '
              'Threshold times alone do not establish a distinct faster-relearning mechanism.','',
              '## Curvature and interpretation','']
    end=ddf[(ddf.schedule=='history')&(ddf.event=='phase_end')&(ddf.phase=='A2')]
    lines += [compact(end,['tangent_radius_q2','sqrt_c_radius_q2','distance_relative_difference_mean','distance_prediction_agreement_euclidean','manifold_max_relative_error_float64','above_native_exp_cap_fraction'],['backbone','geometry']),'',
              'Large Lorentz ambient coordinates are ill-conditioned even in float64; both absolute and relative manifold residuals are retained in raw diagnostics, while training evaluates the equivalent stable metric. These are adapter image radii and distance differences on a fixed training-only probe; they help distinguish curved operation from an effectively flat regime. '
              'Radius alone does not demonstrate abstraction. Coarse accuracy sums the 40-way fine probabilities within each represented superclass before argmax; '
              'it is a hierarchical prediction diagnostic. Frozen text-anchor relations cannot drift, and their constancy provides no evidence of learned hierarchy preservation.','']
    effects=pdf[(pdf.schedule=='history')&(pdf.split=='test')&(pdf.geometry=='hyperbolic')].groupby('backbone').A2_auc_whole.mean()
    lines += ['Observed whole-A2 test AUC differences (hyperbolic minus tuned Euclidean), averaged over conditions: '
              +'; '.join(f'{b}: {v:+.3f} pp' for b,v in effects.items())+'. '
              'These descriptive pilot estimates must be considered together with the paired seed dots, retention, B learning/forgetting, near-flat controls and validation selection. '
              'HyCoCLIP-versus-CLIP differences mix pretraining objectives and representation properties and cannot isolate curvature.','',
              'Further investigation should use additional prespecified partitions/seeds and report B learning as well as A recovery. '
              'If the geometry contrast remains consistent within a backbone and departs from its inherited-hyperparameter near-flat control, '
              'a larger frozen-representation experiment is justified; mixed or small differences support a null/inconclusive pilot rather than a geometry-win claim. '
              'A useful next experiment is a larger paired partition study with prespecified starting-performance strata and matched hyperparameter controls, '
              'before considering encoder adaptation.','',
              '## Plots','',
              'Bands show sample standard deviations across seeds (the curvature diagnostic plot also pools the two conditions). Paired dots retain individual seeds.','',
              '![A/B stream trajectories](continual_hycoclip/stream_A_B.png)','',
              '![A2 recovery](continual_hycoclip/A2_recovery_test.png)','',
              '![Paired geometry effects](continual_hycoclip/paired_geometry_effects.png)','',
              '![Semantic overlap interaction](continual_hycoclip/related_unrelated_interaction.png)','',
              '![Curvature diagnostics](continual_hycoclip/curvature_nearflat_diagnostics.png)','',
              '[Validation recovery plot](continual_hycoclip/A2_recovery_validation.png). '
              'No publication, push, GRIT/ImageNet download or encoder training was performed.']
    (REPORTS/'continual_hycoclip_pilot.md').write_text('\n'.join(lines)+'\n')
