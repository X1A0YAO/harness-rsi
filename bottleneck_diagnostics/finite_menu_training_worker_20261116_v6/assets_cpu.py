"""Minimum development curriculum change; reuse sealed evaluation byte-for-byte."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
from fm_common import B, ROOT, PREP, read, save, sha, setup

def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    setup()
    old = PREP/'assets'
    out = B/'assets'
    out.mkdir(exist_ok=False)
    coverage = ROOT/'bottleneck_diagnostics/config_coverage_20261115_v1'
    data = read(old/'DATA.json')
    added = next(r for r in read(coverage/'DATA.json')['support'] if r['id'] == 'gsm8k/train/03610')
    data['train_development'] = [added if r['id'] == 'gsm8k/train/03233' else r for r in data['train_development']]
    data['training_selection'] = 'Selected development curriculum from previously observed nine-grid evidence; NOT natural-distribution performance'
    save(out/'DATA.json', data)
    ids = [r['id'] for r in data['train_development']]
    assert len(set(ids)) == 8
    schedule = []
    for g in range(8):
        reward = ['gsm8k/train/03610','gsm8k/train/01330'] if g % 2 == 0 else ['gsm8k/train/03497','gsm8k/train/01438']
        eligible = [k for k in ids if k not in reward]
        support = sorted(eligible, key=lambda k: hashlib.sha256(f'42|group={g}|{k}'.encode()).hexdigest())[:2]
        schedule.append({'group': g, 'support_ids': support, 'reward_ids': reward,
                         'development_stratum': 'rescue_plus_easy_control' if g%2 == 0 else 'regression_plus_hard_control'})
    save(out/'TRAIN_SCHEDULE.json', schedule)
    # Gold is only copied for the preassigned evaluation split, never parsed/used for selection.
    unchanged = ('EVALUATION_EPISODES.json','EVALUATION_SUPPORT_GOLD.json','EVALUATION_QUERY_GOLD.json','COMPLETIONS.json')
    for name in unchanged:
        shutil.copyfile(old/name, out/name)
        assert sha(old/name) == sha(out/name)
    gold = read(old/'TRAIN_GOLD.json')
    previous_gold = read(ROOT/'bottleneck_diagnostics/newtask_utility_20261115_v2/GOLD.json')
    save(out/'TRAIN_GOLD.json', {key: previous_gold[key] if key == added['id'] else gold[key] for key in ids})
    allrows = data['train_development']+data['evaluation_support']+data['evaluation_query']
    assert len({r['id'] for r in allrows}) == 20
    assert len({r['normalized_question_sha256'] for r in allrows}) == 20
    assert all(not set(g['support_ids']) & set(g['reward_ids']) for g in schedule)
    for key in ('evaluation_support','evaluation_query'):
        assert data[key] == read(old/'DATA.json')[key]
    # Verify source text and stable record IDs against pinned public corpus (only 20 selected records).
    manifest = read(ROOT/'overnight_exploration_20261113/gsm8k_candidate_v1/SOURCE_MANIFEST.json')
    source = ROOT/'overnight_exploration_20261113/gsm8k_candidate_v1'
    rec = next(x for x in manifest['files'] if x['upstream_path'].endswith('/train.jsonl'))
    corpus = source/'sources'/rec['upstream_path']
    assert sha(corpus) == rec['sha256']
    lines = corpus.read_text().splitlines()
    for row in allrows:
        public = json.loads(lines[int(row['id'].rsplit('/',1)[1])])
        assert public['question'] == row['question']
        # Do not use the source answer to select data or change the sealed query sidecar.
    from tokenizers import Tokenizer
    spec = read(B/'MODEL_SPEC.json')
    tokenfile = Path(spec['native_path'])/'tokenizer.json'
    assert sha(tokenfile) == 'aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4'
    tok = Tokenizer.from_file(str(tokenfile))
    class Codec:
        eos_id = tok.token_to_id('<|im_end|>')
        special_text = tuple(x for x in tok.get_vocab() if x.startswith('<|') and x.endswith('|>'))
        def encode(self, text): return tok.encode(text, add_special_tokens=False).ids
        def decode(self, ids): return tok.decode(list(ids), skip_special_tokens=False)
        def chat(self, system, user):
            return '<|im_start|>system\n'+system+'<|im_end|>\n<|im_start|>user\n'+user+'<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
    from utility_prompts import templates
    save(out/'EXECUTOR_TEMPLATES.json', templates(Codec(), {'support': data['train_development']+data['evaluation_support'], 'query': data['evaluation_query']}))
    sources = [old/'DATA.json', old/'EXCLUSION_AUDIT.json', old/'SOURCE_MANIFEST.json', coverage/'REPORT.md',coverage/'DATA.json',
               ROOT/'bottleneck_diagnostics/newtask_utility_20261115_v2/GOLD.json', corpus]
    save(B/'DATA_AUDIT.json', {'status':'PASS_MINIMAL_DEVELOPMENT_CURRICULUM_CPU',
        'source_revision': manifest['revision'], 'source_sha256': {p.relative_to(ROOT).as_posix():sha(p) for p in sources},
        'removed_train_id':'gsm8k/train/03233','added_train_id':added['id'],
        'added_previously_seen_historical_query_now_development':True,
        'selection_uses_development_scores':True, 'independent_query_used_for_selection':False,
        'evaluation_byte_identical':{name:sha(out/name) for name in unchanged},
        'evaluation_question_metadata_same':True, 'unique_ids_and_normalized_questions':20,
        'original_eval_exclusion_audit_preserved':str(old/'EXCLUSION_AUDIT.json'),
        'new_model_calls_for_selection':0,'historical_grid_requests':72,
        'no_rewards_imputed_into_new_cells':True, 'model_loads':0,
        'interpretation':'Four development grid tasks: two flat, two varying; v5 alone cannot diagnose flatness. Independent query remains never-model-evaluated in previous terminal attempts; no pretraining-unseen claim.'})
    assert not any(m in sys.modules for m in ('torch','transformers','peft','bitsandbytes'))
    print('PASS CPU assets: one training replacement, 8 fixed curriculum groups, sealed evaluation unchanged')

if __name__ == '__main__': main()
