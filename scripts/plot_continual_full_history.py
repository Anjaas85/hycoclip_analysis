"""Plot the complete A1 -> B -> A2 stream from existing metrics; no training."""
from pathlib import Path
import hashlib
import json
import os
import re
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'reports/continual_hycoclip'
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'artifacts/continual/matplotlib'))
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

COLORS={'euclidean':'#2878b5','hyperbolic':'#cf4e35','nearflat':'#6b9254'}
LABELS={'euclidean':'Euclidean','hyperbolic':'Curved (c=1)','nearflat':'Near-flat (c=0.0001)'}


def phases(ax):
    for lo,hi,label,color in [(0,30,'Train A1','#2878b5'),(30,60,'Train B','#e0a62e'),(60,90,'Return to A2','#59934b')]:
        ax.axvspan(lo,hi,color=color,alpha=.055,zorder=0)
        ax.text((lo+hi)/2,.975,label,transform=ax.get_xaxis_transform(),ha='center',va='top',fontsize=9)
    for boundary in [30,60]:
        ax.axvline(boundary,color='#555555',ls=':',lw=1.3,zorder=1)
    ax.set(xlim=(0,90),ylim=(-2,101),xticks=[0,15,30,45,60,75,90],xlabel='Cumulative training epoch')
    ax.grid(axis='y',alpha=.15)
    ax.spines[['top','right']].set_visible(False)


def trajectories(ax,frame,group,endpoints=False):
    for geometry,color in COLORS.items():
        g=frame[(frame.geometry==geometry)&(frame.group==group)]
        stats=g.groupby('total_step').accuracy.agg(['mean','std','count']).sort_index()
        assert stats['count'].eq(3).all(), 'Each observation must contain all three seeds'
        x=stats.index.to_numpy()/36
        ax.plot(x,stats['mean'],color=color,label=LABELS[geometry],lw=1.8)
        ax.fill_between(x,stats['mean']-stats['std'],stats['mean']+stats['std'],color=color,alpha=.13)
        if endpoints:
            for epoch in [30,60,90]:
                row=stats.loc[epoch*36]
                ax.errorbar(epoch,row['mean'],yerr=row['std'],fmt='o',color=color,ms=4,capsize=3,zorder=4)
    phases(ax)


def main():
    events=pd.read_csv(OUT/'events.csv')
    data=events[events.schedule=='history'].copy()
    # Phase end/start duplicates have identical predictions and zero intervening updates.
    data=data.sort_values(['run','split','group','total_step','phase_index','epoch'])
    data=data.drop_duplicates(['run','split','group','total_step'],keep='last')
    assert data.run.nunique()==36
    for split in ['test','validation']:
        fig,axes=plt.subplots(2,2,figsize=(13,8),sharex=True,sharey=True)
        for ri,b in enumerate(['clip','hycoclip']):
            for ci,condition in enumerate(['related','unrelated']):
                ax=axes[ri,ci]
                g=data[(data.backbone==b)&(data.condition==condition)&(data.split==split)]
                trajectories(ax,g,'A',endpoints=True)
                ax.set(title=f'{b.upper()} | {condition} B',ylabel=f'A {split} accuracy (%)')
                ax.axvspan(30,60,color='#e0a62e',alpha=.045,zorder=0)
        fig.legend(*axes[0,0].get_legend_handles_labels(),loc='lower center',ncol=3,frameon=False)
        fig.suptitle('Retention of A across the complete A1 → B → A2 stream',fontsize=15)
        fig.text(.5,.037,'Shading/error bars: sample SD across 3 seeds. All predictions compete over the same 40 classes.',ha='center',fontsize=9)
        fig.tight_layout(rect=(0,.065,1,.955))
        fig.savefig(OUT/f'full_history_A_retention_{split}.png',dpi=180,bbox_inches='tight')
        plt.close(fig)
    fig,axes=plt.subplots(4,3,figsize=(15,14),sharex=True,sharey=True)
    for ri,(b,condition) in enumerate([(b,c) for b in ['clip','hycoclip'] for c in ['related','unrelated']]):
        g=data[(data.backbone==b)&(data.condition==condition)&(data.split=='test')]
        for ci,group in enumerate(['A','B','union']):
            ax=axes[ri,ci]
            trajectories(ax,g,group)
            ax.set(title=f'{b.upper()} | {condition} B | '+{'A':'A accuracy','B':'B accuracy','union':'Balanced 40-class union'}[group],ylabel='Test accuracy (%)')
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc='lower center',ncol=3,frameon=False)
    fig.suptitle('Full training history: A retention, B learning/forgetting, and balanced union',fontsize=15)
    fig.tight_layout(rect=(0,.035,1,.975))
    fig.savefig(OUT/'full_history_A_B_union_test.png',dpi=170,bbox_inches='tight'); plt.close(fig)
    # Endpoint values retain pairing and include the actual end-B score (pre-A2 update).
    summary=pd.read_csv(OUT/'per_seed.csv')
    summary=summary[(summary.schedule=='history')&(summary.split=='test')]
    keys=['backbone','geometry','condition','seed','run']
    endpoint=summary[keys+['A1_end','A2_start','A2_end','A_forgetting']].rename(columns={'A1_end':'A_after_A1','A2_start':'A_after_B','A2_end':'A_after_A2','A_forgetting':'A_forgetting_pp'})
    actual=data[(data.split=='test')&(data.group=='A')&(data.total_step==2160)][['run','accuracy']]
    check=endpoint.merge(actual,on='run',validate='one_to_one')
    assert np.allclose(check.A_after_B,check.accuracy,atol=1e-5)
    assert np.allclose(endpoint.A_after_A1-endpoint.A_after_B,endpoint.A_forgetting_pp,atol=1e-5)
    endpoint.to_csv(OUT/'full_history_retention_per_seed.csv',index=False)
    cols=['A_after_A1','A_after_B','A_after_A2','A_forgetting_pp']
    agg=endpoint.groupby(['backbone','geometry','condition'])[cols].agg(['mean','std','count'])
    agg.columns=['_'.join(c) for c in agg.columns]
    agg.reset_index().to_csv(OUT/'full_history_retention_aggregate.csv',index=False)
    report=ROOT/'reports/continual_hycoclip_pilot.md'
    text=report.read_text().split('\n## Final output verification\n')[0]
    text=re.sub(r'\n<!-- FULL_HISTORY_START -->.*?<!-- FULL_HISTORY_END -->\n*','\n',text,flags=re.S)
    lines=['','<!-- FULL_HISTORY_START -->','## Full-stream retention after B','',
           'The following plots show every phase of the primary A1 → B → A2 stream. '
           'The shaded B interval (epochs 30–60) shows how much A performance is lost while learning B. '
           'Points at epochs 30, 60 and 90 are the phase endpoints; bands/error bars are sample SD across three seeds. '
           'Predictions always compete against all 40 classes.','',
           '![A retention across the full history](continual_hycoclip/full_history_A_retention_test.png)','',
           '[Full A/B/union trajectories](continual_hycoclip/full_history_A_B_union_test.png) · '
           '[Validation A-retention trajectories](continual_hycoclip/full_history_A_retention_validation.png).','',
           '| Backbone | Geometry | B condition | A after A1 (%) | A after B (%) | A after A2 (%) | A forgetting after B (pp) |',
           '| --- | --- | --- | --- | --- | --- | --- |']
    for (b,geometry,condition),g in endpoint.groupby(['backbone','geometry','condition']):
        vals=[f'{g[c].mean():.2f} ± {g[c].std(ddof=1):.2f}' for c in cols]
        lines.append('| '+' | '.join([b,geometry,condition,*vals])+' |')
    lines+=['','Retention after B is poor in every arm. Curved arms retain somewhat more A accuracy, '
            'but most of the end-A1 performance is lost during B; high accuracy after A2 is recovery following additional A training. '
            '[Seed-level values](continual_hycoclip/full_history_retention_per_seed.csv) and '
            '[aggregate values](continual_hycoclip/full_history_retention_aggregate.csv).','',
            'Generated solely from completed-run metrics by `scripts/plot_continual_full_history.py`. No model training was rerun.',
            '<!-- FULL_HISTORY_END -->','']
    report.write_text(text+'\n'.join(lines))
    manifest_path=OUT/'analysis_manifest.json'
    manifest=json.loads(manifest_path.read_text())
    manifest['full_history_postprocessor_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    for path in [*OUT.glob('full_history_*.png'),OUT/'full_history_retention_per_seed.csv',OUT/'full_history_retention_aggregate.csv',report]:
        manifest['outputs'][str(path.relative_to(ROOT/'reports'))]=hashlib.sha256(path.read_bytes()).hexdigest()
    manifest_path.write_text(json.dumps(manifest,indent=2,sort_keys=True)+'\n')
    print(endpoint.groupby(['backbone','geometry','condition'])[cols].mean().to_string())


if __name__=='__main__': main()
