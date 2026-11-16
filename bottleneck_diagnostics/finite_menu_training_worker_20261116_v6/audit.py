"""Post-run evidence-only verification; no Torch or model imports."""
import ast
import json
import math
import random
from fm_common import B, ROOT, ASSETS, read, save, sha, verify, digest, CAPS
from coverage_policy import sample_g4, coefficients

def main():
    pins=verify()
    old=B.parent/'finite_menu_training_worker_20261116_v5'
    manifest=read(old/'PUBLICATION_MANIFEST.json')
    # Accommodate the original full-evidence manifest format, fail closed otherwise.
    records=manifest if isinstance(manifest,list) else manifest['files']
    for item in records:
        assert sha(ROOT/item['path']) == item['sha256'], item['path']
    o=B/'real_execution'; sup=read(B/'real_supervision/supervisor.json')
    assert sup['cleanup']['confirmed_no_live_owned']
    rng=random.Random(42); steps=[]; parameter=None; zero=0; covered=set()
    for path in sorted(o.glob('behavior_*.json')):
        row=read(path); actions,proposal=sample_g4(row['behavior'],rng)
        assert [list(x) for x in actions] == row['actions'] and proposal == row['proposal']
        assert json.loads(json.dumps(rng.getstate())) == row['sampler_rng_after']
        assert len(set(actions)) == 4
        covered.update(actions)
        terms=coefficients(actions,row['rewards'],row['behavior'])
        assert {f'{s}:{a}':v for (s,a),v in terms.items()} == row['energy_gradient_coefficients']
        zero+=sum(x==0 for x in row['advantages'])
        if parameter is not None: assert parameter==row['parameter_hash_before']
        step_path=o/path.name.replace('behavior_','step_')
        if step_path.exists():
            step=read(step_path); update=step['update']
            if update.get('skipped_zero_task_credit'):
                assert not terms
                parameter=row['parameter_hash_before']
            else:
                assert terms and update['raw_gradient_norm']>0 and update['update_norm']>0
                assert update['parameter_hash_before'] != update['parameter_hash_after']
                parameter=update['parameter_hash_after'];steps.append(update)
    result=read(B/'ANALYSIS.json')
    assert result['costs']['updates_recorded']==len(steps)
    summary=o/'EXPERIMENT_SUMMARY.json'
    if summary.exists():
        end=read(summary)
        assert end['updates']==len(steps) and end['terminal_adapter_sha256']==parameter
        assert end['pipeline_count']==116 and end['phase_requests']=={'train_parent':16,'train_reward':128,'eval_parent':8,'eval_query':80}
        for key,value in end['counter'].items(): assert value<=CAPS[key]
        assert end['isolation']['base_tensor_and_quant_state_sha256_before']==end['isolation']['base_tensor_and_quant_state_sha256_after']
        assert len(result['paired'])==4 and all(len(v['tasks'])==8 for v in result['paired'].values())
    for p in B.glob('*.py'):ast.parse(p.read_text(),filename=str(p))
    save(B/'AUDIT.json',{'status':'PASS_READ_ONLY_FINAL_AUDIT','frozen_sources':len(pins['source_sha256']),
       'previous_v5_manifest_files_unchanged':len(records),'sampling_replayed':True,'coefficients_recomputed':True,
       'actual_successful_optimizer_steps':len(steps),'all_observed_joint_actions':sorted(covered),
       'zero_centered_reward_items':zero,'owned_cleanup_confirmed':True,
       'weight_and_test_gradient_sha256':{p.name:sha(p) for p in o.glob('*.pt')},
       'independent_evaluation_complete':summary.exists(),'new_model_operations':0})
    print('PASS read-only evidence audit; steps',len(steps))

if __name__=='__main__':main()
