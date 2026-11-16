import ast, difflib, json, random, sys
from pathlib import Path
from fm_common import B, ROOT, read, save, sha, verify
from g4_policy import sample_g4
implementation=verify(); out=B/'real_execution'
gate=read(out/'INDEPENDENT_NUMERICAL_GATE.json'); failure=read(out/'worker_failure.json')
assert gate['passed'] and gate['same_schedule_pair']['relative_l2']==gate['extra_menu_pair']['relative_l2']==0
assert gate['test_gradients_cleared'] and gate['optimizer_state_entries_after']==0
assert failure['counters']['updates']==0 and failure['counters']['parameter_backwards']==3
assert failure['error']=="RuntimeError('STOP_NO_LEARNING_SIGNAL_IN_FIRST_FOUR_GROUPS')"
assert read(B/'real_supervision/supervisor.json')['cleanup']['confirmed_no_live_owned']
def tuples(x): return tuple(tuples(y) for y in x) if isinstance(x,list) else x
records=[read(p) for p in sorted(out.glob('behavior_*.json'))]
assert len(records)==4
for r in records:
    rng=random.Random();rng.setstate(tuples(r['sampler_rng_before']))
    actions, proposal=sample_g4(r['behavior'],rng)
    assert actions==tuples(r['actions']) and rng.getstate()==tuples(r['sampler_rng_after'])
    assert proposal==r['proposal'] and len(set(actions))==1 and actions[0]==(1,0)
    assert r['advantages']==[0,0,0,0]
    assert r['parameter_hash_before']==gate['parameter_sha256_after']
assert not any(json.loads(l).get('file')=='EVALUATION_QUERY_GOLD.json' for l in (out/'access.jsonl').read_text().splitlines())
old=B.parent/'finite_menu_training_worker_20261116_v4'; receipt=read(old/'SYNC_RECEIPT.json')
for r in receipt['files']: assert sha(ROOT/r['path'])==r['sha256']
for name,r in read(old/'STOP_AUDIT.json')['raw_tensors_preserved'].items(): assert sha(old/'real_execution'/name)==r['sha256']
for p in B.glob('*.py'): ast.parse(p.read_text(),filename=str(p))
diff=[]
for name in ('fm_runtime.py','fm_common.py','prepare.py'):
    diff.extend(difflib.unified_diff((old/name).read_text().splitlines(True),(B/name).read_text().splitlines(True),fromfile='v4/'+name,tofile='v5/'+name))
with (B/'DIFF_FROM_V4.patch').open('x') as f:f.writelines(diff)
save(B/'AUDIT.json',{'status':'PASS_READ_ONLY_FINAL_AUDIT','source_pins':len(implementation['source_sha256']),
 'previous_files_preserved':len(receipt['files']),'gate_passed':True,'task_groups':4,'zero_advantage_items':16,
 'actual_updates':0,'query_gold_reads':0,'sampler_replay_matches':True,'owned_cleanup_confirmed':True,
 'raw_tensor_hashes':{p.name:sha(p) for p in out.glob('*.pt')},'new_model_calls':0})
print('PASS final source, old preservation, RNG, zero updates, gate and cleanup audit')
