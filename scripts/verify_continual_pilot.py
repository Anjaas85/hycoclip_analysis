"""Verify the complete final matrix and scientific logging invariants on disk."""
from pathlib import Path
import collections
import hashlib
import json
import math
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from experiments.continual.common import ART, CONFIG, code_id, read, sha, write


def main():
    queue=read(ART/'queue.json')
    assert queue['code']==code_id()
    assert len(queue['tasks'])==108
    assert all(t['status']=='completed' for t in queue['tasks'].values())
    counts=collections.Counter()
    total_steps=0
    init=collections.defaultdict(set)
    max_gradient=0.
    manifold_relative=0.
    max_radius=collections.defaultdict(float)
    early_steps=[0,1,5,10,20,30,36]
    early_examples=[0,128,640,1280,2560,3840,4500]
    for name,task in queue['tasks'].items():
        path=ART/task['path']
        complete=read(path/'complete.json')
        assert sha(path/'complete.json')==task['complete_sha256']
        assert complete['identity']['code']==queue['code']
        assert complete['parameter_count']==65536
        assert complete['text_anchors_unchanged'] and complete['adapter_max_change']>0
        expected_phases=CONFIG['schedules'][task['schedule']]
        assert [p['phase'] for p in complete['phase_records']]==expected_phases
        assert all(p['steps']==1080 and p['examples']==135000 for p in complete['phase_records'])
        assert complete['optimizer_steps']==1080*len(expected_phases)
        total_steps+=complete['optimizer_steps']
        init[task['seed']].add(complete['initialization_sha'])
        for file,h in complete['artifact_hashes'].items():
            assert sha(path/file)==h
        m=read(ART/f'manifests/seed{task["seed"]}.json')
        vocab=set(map(str,m[task['condition']]['vocabulary']))
        events=[json.loads(line) for line in (path/'events.jsonl').read_text().splitlines()]
        assert len(events)==(99 if len(expected_phases)==3 else 68)
        a2=[e for e in events if e['phase']=='A2']
        assert len(a2)==36
        first=[e for e in a2 if e['phase_step']<=36]
        assert [e['phase_step'] for e in first]==early_steps
        assert [e['a2_examples'] for e in first]==early_examples
        assert a2[-1]['phase_step']==1080 and a2[-1]['a2_examples']==135000
        assert len({e['phase_step'] for e in a2})==len(a2)
        for e in events:
            for split in ['validation','test']:
                assert set(e[split]['per_class'])==vocab
                a,b,u=(e[split][g] for g in ['A','B','union'])
                assert [a['n'],b['n'],u['n']]==([1000,1000,2000] if split=='validation' else [2000,2000,4000])
                assert abs(u['accuracy']-(a['accuracy']+b['accuracy'])/2)<1e-3
                for group in [a,b,u]:
                    assert all(math.isfinite(group[k]) for k in ['accuracy','coarse_accuracy','cross_entropy'])
                    assert 0<=group['accuracy']<=100 and 0<=group['coarse_accuracy']<=100
            if 'gradient_max' in e:
                assert math.isfinite(e['gradient_max'])
                max_gradient=max(max_gradient,e['gradient_max'])
            d=e['diagnostics']
            assert d['finite']
            manifold_relative=max(manifold_relative,d.get('manifold_max_relative_error_float64',0))
            if 'sqrt_c_radius_quantiles' in d:
                max_radius[task['backbone']+'/'+task['geometry']]=max(max_radius[task['backbone']+'/'+task['geometry']],d['sqrt_c_radius_quantiles'][-1])
        for split in ['validation','test']:
            values=[e[split]['A']['accuracy'] for e in a2]
            for field in ['A2_auc_first_epoch','A2_auc_whole']:
                assert min(values)-1e-5<=complete['summary'][split][field]<=max(values)+1e-5
        for fraction,target in complete['summary']['recovery_validation'].items():
            assert abs(target['target']-float(fraction)*complete['summary']['validation']['A1_end'])<1e-8
            if target['censored']:
                assert target['step'] is None and target['examples'] is None
            elif target['retention']:
                assert target['step']==0 and a2[0]['validation']['A']['accuracy']>=target['target']
            else:
                ix=next(i for i,e in enumerate(a2) if e['phase_step']==target['step'])
                assert ix+1<len(a2)
                assert all(e['validation']['A']['accuracy']>=target['target'] for e in a2[ix:ix+2])
        counts[(task['backbone'],task['geometry'],task['condition'])]+=1
    assert total_steps==311040
    assert all(len(v)==1 for v in init.values())
    assert len(counts)==12 and all(v==9 for v in counts.values())
    assert manifold_relative<1e-10
    selection=read(ART/'checks/selection_audit.json')
    assert selection['code']==queue['code'] and selection['winning_slots_and_scores_verified']
    analysis=read(ROOT/'reports/continual_hycoclip/analysis_manifest.json')
    for filename,h in analysis['outputs'].items():
        target=(ROOT/'reports'/filename) if '/' in filename or filename=='continual_hycoclip_pilot.md' else ROOT/'reports/continual_hycoclip'/filename
        assert sha(target)==h, f'Analysis output hash mismatch: {target}'
    result={'complete_final_streams':108,'optimizer_steps':total_steps,'raw_events':9576,
            'streams_per_backbone_geometry_condition':9,'paired_initializations_match':True,
            'all_checkpoint_and_event_hashes_valid':True,'all_analysis_output_hashes_valid':True,
            'validation_only_selection_audited':True,'used_environment_lock_sha256':sha(ROOT/'experiments/continual/requirements-pilot.txt'),'all_40_class_metrics_present':True,
            'A2_observation_steps_first_epoch':early_steps,'A2_example_budgets_first_epoch':early_examples,
            'two_observation_recovery_and_censoring_valid':True,'max_recorded_absolute_gradient':max_gradient,
            'max_relative_float64_manifold_residual':manifold_relative,
            'max_recorded_dimensionless_probe_radius':dict(max_radius),
            'training_code_config_sha256':queue['code'],'verification_source_sha256':sha(__file__)}
    out=ROOT/'reports/continual_hycoclip/final_verification.json'
    write(out,result)
    report=ROOT/'reports/continual_hycoclip_pilot.md'
    text=report.read_text().split('\n## Final output verification\n')[0]
    text+='\n## Final output verification\n\n'
    text+='An independent output audit verified **108 completed streams, 311,040 optimizer updates, and 9,576 raw metric events**. '
    text+='All expected phase/sample counts, 40-class metric vocabularies, paired initializations, artifact hashes, finite recorded gradients, A2 example budgets, '
    text+='two-observation recovery targets and censoring passed. '
    text+='[Verification details](continual_hycoclip/final_verification.json).\n'
    report.write_text(text)
    manifest=read(ROOT/'reports/continual_hycoclip/analysis_manifest.json')
    manifest['outputs']['continual_hycoclip/final_verification.json']=sha(out)
    manifest['outputs']['continual_hycoclip_pilot.md']=sha(report)
    write(ROOT/'reports/continual_hycoclip/analysis_manifest.json',manifest)
    print(json.dumps(result,indent=2))


if __name__=='__main__': main()
