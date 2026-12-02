"""Add paired fixed-hyperparameter curvature contrasts to the completed pilot.

Pure postprocessing: no training, tuning, or threshold selection. Run after the
main summarize stage. Analysis source receives its own hash and does not alter
training identities. Idempotently replaces its section in the main report.
"""
from pathlib import Path
import hashlib
import json
import os
import re
import sys
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'reports/continual_hycoclip'
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'artifacts/continual/matplotlib'))
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    df=pd.read_csv(OUT/'per_seed.csv')
    selected=json.loads((ROOT/'artifacts/continual/selected.json').read_text())
    for backbone,config in selected['backbones'].items():
        h,f=config['hyperbolic']['setting'],config['nearflat']['setting']
        assert h['lr']==f['lr'] and h['temperature']==f['temperature']
        assert f['c']==1e-4
    metrics=['A1_end','A_forgetting','A2_start','A2_end','B_end','union_end','A2_auc_first_epoch','A2_auc_whole','B_learning_gain','B_forgetting_after_return']
    keys=['backbone','condition','seed','schedule','split']
    h=df[df.geometry=='hyperbolic'].set_index(keys)
    f=df[df.geometry=='nearflat'].set_index(keys)
    assert set(h.index)==set(f.index)
    paired=(h[metrics]-f[metrics]).reset_index()
    paired.to_csv(OUT/'paired_curved_minus_nearflat.csv',index=False)
    groups=['backbone','condition','schedule','split']
    aggregate=paired.groupby(groups)[metrics].agg(['mean','std','count'])
    aggregate.columns=['_'.join(c) for c in aggregate.columns]
    aggregate.reset_index().to_csv(OUT/'aggregate_curved_minus_nearflat.csv',index=False)
    hist=paired[(paired.schedule=='history')&(paired.split=='test')]
    fig,axes=plt.subplots(2,3,figsize=(13,7))
    for ai,backbone in enumerate(['clip','hycoclip']):
        for bi,metric in enumerate(['A_forgetting','A2_auc_first_epoch','A2_auc_whole']):
            ax=axes[ai,bi]
            for ci,condition in enumerate(['related','unrelated']):
                g=hist[(hist.backbone==backbone)&(hist.condition==condition)].sort_values('seed')
                for j,row in enumerate(g.itertuples(index=False)):
                    ax.scatter(ci+(j-1)*.1,getattr(row,metric),label=f'seed {row.seed}' if ci==0 else None,
                               color=['#2878b5','#d66a28','#59934b'][j])
                ax.errorbar(ci,g[metric].mean(),yerr=g[metric].std(ddof=1),fmt='_',color='black',capsize=4)
            ax.axhline(0,color='gray',lw=1)
            ax.set(title=f'{backbone}: {metric}',xticks=[0,1],xticklabels=['related','unrelated'],ylabel='Curved − near-flat, pp')
            if ai==0 and bi==0: ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT/'paired_curvature_ablation.png',dpi=170,bbox_inches='tight')
    plt.close(fig)
    # Explicit retention/curve comparison, preserving three seeds rather than
    # interpreting faster threshold crossing as a distinct relearning mechanism.
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    control=pd.read_csv(OUT/'paired_history_advantages.csv')
    control=control[control.split=='test']
    for ax,b in zip(axes,['clip','hycoclip']):
        for gi,geometry in enumerate(['euclidean','hyperbolic','nearflat']):
            for ci,ctl in enumerate(['no_history','exposure_matched']):
                g=control[(control.backbone==b)&(control.geometry==geometry)&(control.control==ctl)]
                ax.scatter(g.A2_start,g.A2_auc_whole,label=f'{geometry}/{ctl}',marker=['o','x'][ci],
                           color=['#2878b5','#cf4e35','#6b9254'][gi],alpha=.8)
        ax.axhline(0,color='gray',lw=.7); ax.axvline(0,color='gray',lw=.7)
        ax.set(title=b,xlabel='History − control starting A2 accuracy, pp',ylabel='History − control whole-A2 AUC, pp')
    axes[0].legend(fontsize=6)
    fig.tight_layout(); fig.savefig(OUT/'retention_and_history_AUC.png',dpi=170,bbox_inches='tight'); plt.close(fig)
    events=pd.read_csv(OUT/'events.csv')
    # Resolve the short initial return period instead of compressing it into
    # the first few pixels of the full 30-epoch plot.
    fig,axes=plt.subplots(2,3,figsize=(15,8),sharey=True)
    for ai,b in enumerate(['clip','hycoclip']):
        for gi,geometry in enumerate(['euclidean','hyperbolic','nearflat']):
            ax=axes[ai,gi]
            for ci,condition in enumerate(['related','unrelated']):
                for si,schedule in enumerate(['history','no_history','exposure_matched']):
                    g=events[(events.backbone==b)&(events.geometry==geometry)&(events.condition==condition)&(events.schedule==schedule)&(events.split=='test')&(events.group=='A')&(events.phase=='A2')&(events.a2_examples<=4500)]
                    v=g.groupby('a2_examples').accuracy.agg(['mean','std'])
                    color=plt.cm.tab10(ci*3+si)
                    ax.plot(v.index,v['mean'],color=color,ls=['-','--',':'][si],label=f'{condition}/{schedule}',marker='.',markersize=4)
                    ax.fill_between(v.index,v['mean']-v['std'],v['mean']+v['std'],color=color,alpha=.13)
            ax.set(title=f'{b} / {geometry}',xlabel='Presented A2 examples (first epoch)',ylabel='A test accuracy (%)',xlim=(0,4500))
            sec=ax.secondary_xaxis('top',functions=(lambda x:np.minimum(x/128,35)+np.maximum(x-4480,0)/20,lambda st:np.minimum(st,35)*128+np.maximum(st-35,0)*20))
            sec.set_xlabel('A2 optimizer steps')
    axes[0,0].legend(fontsize=6)
    fig.tight_layout(); fig.savefig(OUT/'A2_first_epoch_test.png',dpi=170,bbox_inches='tight'); plt.close(fig)
    coarse=events[events.event=='phase_end'].copy()
    coarse.to_csv(OUT/'coarse_phase_endpoints.csv',index=False)
    ck=['backbone','geometry','condition','schedule','split','phase_index','phase','group']
    cg=coarse.groupby(ck)[['coarse_accuracy','accuracy']].agg(['mean','std','count'])
    cg.columns=['_'.join(c) for c in cg.columns]
    cg.reset_index().to_csv(OUT/'coarse_aggregate.csv',index=False)
    report=ROOT/'reports/continual_hycoclip_pilot.md'
    text=report.read_text().split('\n## Fixed-hyperparameter curvature ablation\n')[0]
    text=text.replace('nan ± nan','n/a')
    text=re.sub(r'(?<=\| )nan(?= \|)','n/a',text)
    lines=['','## Fixed-hyperparameter curvature ablation','',
           'In the diagnostic table, n/a denotes a quantity undefined for the Euclidean arm. The following comparison changes only c from the selected curved setting to 1e-4, with identical LR, temperature, initialization, examples and orders. '
           'It more directly tests adaptation curvature than comparing independently tuned arms. The near-flat approximation was numerically verified; '
           'actual adapted radii/distance differences are reported above. Positive AUC differences favor the curved arm; negative forgetting differences favor it.','',
           '| Backbone | B condition | A forgetting difference | First-epoch A2 AUC difference | Whole-A2 AUC difference | Starting A2 accuracy difference |',
           '| --- | --- | --- | --- | --- | --- |']
    for (b,condition),g in hist.groupby(['backbone','condition']):
        cols=['A_forgetting','A2_auc_first_epoch','A2_auc_whole','A2_start']
        vals=[f'{g[c].mean():+.3f} ± {g[c].std(ddof=1):.3f}' for c in cols]
        lines.append('| '+ ' | '.join([b,condition,*vals])+' |')
    lines+=['','Values are mean ± sample SD over three paired seeds. Seed-level values for every schedule are in '
            '[paired_curved_minus_nearflat.csv](continual_hycoclip/paired_curved_minus_nearflat.csv).','',
            '![Fixed-hyperparameter curvature contrast](continual_hycoclip/paired_curvature_ablation.png)','',
            '![Retention and A2 history advantages](continual_hycoclip/retention_and_history_AUC.png)','',
            '![First-epoch A2 recovery](continual_hycoclip/A2_first_epoch_test.png)','',
            'The retention plot shows why history-related AUC advantages cannot automatically be called faster relearning: starting performance also differs. '
            'Coarse diagnostic comparisons across conditions additionally have different candidate counts: 10 represented superclasses for related B and 20 for unrelated B.','']
    lines+=['Coarse prediction at the A2 endpoint of history streams is reported below as a diagnostic. '
            'All underlying per-seed endpoints and both validation/test splits are in '
            '[coarse_phase_endpoints.csv](continual_hycoclip/coarse_phase_endpoints.csv) and '
            '[coarse_aggregate.csv](continual_hycoclip/coarse_aggregate.csv).','',
            '| Backbone | Geometry | B condition | Coarse union test accuracy (%) | Fine union test accuracy (%) |',
            '| --- | --- | --- | --- | --- |']
    ce=coarse[(coarse.schedule=='history')&(coarse.split=='test')&(coarse.phase=='A2')&(coarse.group=='union')]
    for (b,geometry,condition),g in ce.groupby(['backbone','geometry','condition']):
        vals=[f'{g[c].mean():.2f} ± {g[c].std(ddof=1):.2f}' for c in ['coarse_accuracy','accuracy']]
        lines.append('| '+' | '.join([b,geometry,condition,*vals])+' |')
    lines+=['']
    for b,g in hist.groupby('backbone'):
        by_seed=g.groupby('seed').A2_auc_whole.mean()
        pos=int((g.A2_auc_whole>0).sum())
        lines.append(f'For {b}, curved-minus-near-flat whole-A2 test AUC averaged across the two conditions is '
                     f'{by_seed.mean():+.3f} ± {by_seed.std(ddof=1):.3f} pp across seeds; '
                     f'{pos}/{len(g)} individual seed/condition contrasts are positive. '
                     'This is a descriptive pilot estimate, not a significance test.')
        lines.append('')
    # Describe general adaptation versus A-history-specific advantages, retaining
    # seed pairing while averaging the two conditions within each seed.
    lines+=['', '| Backbone | Schedule | Curved−flat first-epoch AUC (pp) | Curved−flat whole-A2 AUC (pp) |',
            '| --- | --- | --- | --- |']
    for (b,schedule),g in paired[paired.split=='test'].groupby(['backbone','schedule']):
        seed_mean=g.groupby('seed')[['A2_auc_first_epoch','A2_auc_whole']].mean()
        vals=[f'{seed_mean[c].mean():+.3f} ± {seed_mean[c].std(ddof=1):.3f}' for c in seed_mean.columns]
        lines.append('| '+' | '.join([b,schedule,*vals])+' |')
    lines+=['','Curved advantages also occur without prior A training. They therefore include a general adaptation effect and cannot all be attributed to A-history-specific relearning savings. '
            'The table averages conditions within each seed, then reports mean ± sample SD over three seeds.','',
            '## Main limitations and unsuccessful outcomes','',
            'Every arm shows severe task overwrite. B was learned when active, then most B accuracy was lost on return to A. '
            'The final A accuracies are similar across geometries; the more visible curved-arm difference is in early A2 trajectories. '
            'Semantic-overlap interactions are small for whole-A2 AUC and differ by metric, so this pilot does not establish a reliable overlap-dependent geometry advantage.','']
    # Matched initialized scoring is separate from the pretrained native scoring
    # reference; CLIP's unnormalized distance operating point differs markedly.
    initial=events[(events.event=='initialization')&(events.split=='test')&(events.group=='union')][['run','accuracy']].rename(columns={'accuracy':'matched_initial_union'})
    baseline=pd.read_csv(OUT/'native_frozen_references.csv')
    baseline=baseline[baseline.split=='test'][['backbone','condition','seed','union_accuracy']].rename(columns={'union_accuracy':'native_frozen_union'})
    context=df[df.split=='test'].merge(initial,on='run',validate='one_to_one').merge(baseline,on=['backbone','condition','seed'],validate='many_to_one')
    context['final_minus_matched_initial']=context.union_end-context.matched_initial_union
    context['final_minus_native_reference']=context.union_end-context.native_frozen_union
    context.to_csv(OUT/'frozen_and_initialized_reference_comparison.csv',index=False)
    lines+=['| Backbone | Geometry | B condition | Matched initial union (%) | Final union (%) | Native frozen reference (%) | B forgetting after A2 (pp) |',
            '| --- | --- | --- | --- | --- | --- | --- |']
    for (b,geometry,condition),g in context[context.schedule=='history'].groupby(['backbone','geometry','condition']):
        cols=['matched_initial_union','union_end','native_frozen_union','B_forgetting_after_return']
        vals=[f'{g[c].mean():.2f} ± {g[c].std(ddof=1):.2f}' for c in cols]
        lines.append('| '+' | '.join([b,geometry,condition,*vals])+' |')
    lines+=['','The native reference uses cosine (CLIP) or native Lorentz inner-product scoring (HyCoCLIP), while initialized arms use the matched squared-distance metric. '
            'These different scoring systems must not be conflated. CLIP has a substantially lower matched-distance initialization than its native cosine reference; '
            'its adapter improves that matched initialization but remains below native balanced-union accuracy. HyCoCLIP adaptation reduces balanced-union accuracy even relative to its matched initialization. '
            'Thus the early curvature signal is promising, but this unregularized adapter protocol is not a successful solution to continual retention. '
            '[All seed-level reference comparisons](continual_hycoclip/frozen_and_initialized_reference_comparison.csv).','']
    lines+=['Further investigation is supported as a larger paired partition/seed study if these curvature contrasts are useful at the observed effect sizes. '
            'The present evidence does not establish a universal hyperbolic advantage or a distinct faster-relearning mechanism. '
            'Prioritize the backbone/condition contrasts that remain consistent after accounting for retention and the near-flat control, '
            'and keep B learning and forgetting as co-primary diagnostics.','',
            'Resolved pre-final implementation failures, environment changes and rerun provenance are documented in [implementation notes](continual_hycoclip/implementation_notes.md). Original failed states/logs remain local; old sweep attempts are excluded from selection and final aggregates. No search settings were added.','',
            'Postprocessing source: `scripts/summarize_continual_curvature.py`; SHA256 `'+hashlib.sha256(Path(__file__).read_bytes()).hexdigest()+'`.']
    # Keep a concise outcome near the start, with explicit pilot limitations.
    text=re.sub(r'<!-- PILOT_FINDINGS_START -->.*?<!-- PILOT_FINDINGS_END -->\n*','',text,flags=re.S)
    outcome=['<!-- PILOT_FINDINGS_START -->','The curved arms show a consistent early-return AUC signal in this pilot. ']
    for b,g in hist.groupby('backbone'):
        means=g.groupby('seed')[['A2_auc_first_epoch','A2_auc_whole']].mean()
        outcome.append(f'For {b}, curved-minus-near-flat test AUC differences averaged across conditions are '
                       f'{means.A2_auc_first_epoch.mean():+.2f} pp over the first epoch and '
                       f'{means.A2_auc_whole.mean():+.2f} pp over the whole A2 phase. ')
    outcome+=['Final A accuracies change little and all methods show severe forgetting of the inactive task. '
              'These three seeds support a larger paired study, not a universal geometry-win claim or a distinct faster-relearning mechanism. '
              'The semantic-overlap interaction remains inconclusive.','<!-- PILOT_FINDINGS_END -->','']
    text=text.replace('## Protocol and reproducibility','\n'.join(outcome)+'\n## Protocol and reproducibility',1)
    report.write_text(text+'\n'.join(lines)+'\n')
    # Extend the output manifest to cover added analyses, plots, report and source.
    manifest_path=OUT/'analysis_manifest.json'
    manifest=json.loads(manifest_path.read_text())
    manifest['curvature_postprocessor_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    for p in [OUT/'paired_curved_minus_nearflat.csv',OUT/'aggregate_curved_minus_nearflat.csv',OUT/'paired_curvature_ablation.png',OUT/'retention_and_history_AUC.png',OUT/'A2_first_epoch_test.png',OUT/'coarse_phase_endpoints.csv',OUT/'coarse_aggregate.csv',OUT/'frozen_and_initialized_reference_comparison.csv',report]:
        manifest['outputs'][str(p.relative_to(ROOT/'reports'))]=hashlib.sha256(p.read_bytes()).hexdigest()
    manifest_path.write_text(json.dumps(manifest,indent=2,sort_keys=True)+'\n')
    print(hist.groupby(['backbone','condition'])[['A_forgetting','A2_auc_first_epoch','A2_auc_whole','A2_start']].agg(['mean','std']).to_string())


if __name__=='__main__': main()
