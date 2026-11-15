"""Question-only offline reservation and Rust-tokenizer assets; no model imports."""
import ast
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import resource
import sys
import time
import traceback
import unicodedata

from menu_policy import OPS, digest
from study_contract import evaluation_episodes, training_schedule

B = Path(__file__).resolve().parent
ROOT = B.parents[1]
START = time.monotonic()


def guard():
    if time.monotonic()-START > 120 or resource.getrusage(resource.RUSAGE_SELF).ru_maxrss > 384*1024:
        raise RuntimeError('CPU asset120s/384MiB cap')


def sha(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda: f.read(1024*1024), b''):
            h.update(chunk)
            guard()
    return h.hexdigest()


def read(p):
    return json.loads(p.read_text())


def save(p, value):
    with p.open('x') as f:
        json.dump(value, f, indent=2, ensure_ascii=True, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())


def normal(s):
    return ' '.join(re.findall(r'\w+', unicodedata.normalize('NFKC', s).casefold()))


def main():
    out = B/'assets'
    out.mkdir(exist_ok=False)
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    source = ROOT/'overnight_exploration_20261113/gsm8k_candidate_v1'
    manifest = read(source/'SOURCE_MANIFEST.json')
    corpus, corpus_pins = {}, {}
    for record in manifest['files']:
        if not record['upstream_path'].endswith(('train.jsonl', 'test.jsonl')):
            continue
        p = source/'sources'/record['upstream_path']
        assert sha(p) == record['sha256']
        corpus_pins[str(p.relative_to(ROOT))] = record['sha256']
        for index, line in enumerate(p.read_text().splitlines()):
            corpus[f'gsm8k/{p.stem}/{index:05d}'] = json.loads(line)
    used, scanned, metadata = set(), {}, {}
    extensions = {'.json', '.jsonl', '.md', '.txt', '.log', '.py', '.csv', '.ps1', '.sh', '.before'}
    for root in ('bottleneck_diagnostics', 'overnight_exploration_20261113', 'overnight_exploration_20261114',
                 'round1_results', 'round2_ppo_kl_pilot', 'round3_credit_assignment', 'paper', 'runs', 'sim_results'):
        for parent, dirs, names in os.walk(ROOT/root):
            dirs[:] = [d for d in dirs if d not in ('sources', '__pycache__', '.git', 'node_modules')
                       and not d.startswith(('.venv', '.cache')) and (Path(parent)/d) != B]
            for name in names:
                p = Path(parent)/name
                if p.suffix not in extensions:
                    continue
                if p == source/'gold_audit.jsonl':
                    metadata[str(p.relative_to(ROOT))] = {'sha256': sha(p), 'reason': 'Exhaustive CPU source audit, not model execution or reserved split'}
                    continue
                if p.stat().st_size > 64*1024**2:
                    raise RuntimeError('Unscanned huge historical text; no claim of nonexposure: '+str(p))
                raw = p.read_bytes()
                hits = set(re.findall(rb'gsm8k/(?:train|test)/[0-9]{5}', raw))
                if hits:
                    scanned[str(p.relative_to(ROOT))] = hashlib.sha256(raw).hexdigest()
                    used.update(x.decode() for x in hits)
                guard()
    excluded = {normal(corpus[key]['question']) for key in used if key in corpus}
    excluded.update(normal(row['question']) for key, row in corpus.items() if '/test/' in key)
    from tokenizers import Tokenizer
    spec_path = ROOT/'bottleneck_diagnostics/display_boundary_audit_v1/PENDING_SCOPE.json'
    model_spec = read(spec_path)['model']
    tokenizer_file = Path(model_spec['native_path'])/'tokenizer.json'
    expected_tokenizer = 'aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4'
    assert sha(tokenizer_file) == expected_tokenizer
    tok = Tokenizer.from_file(str(tokenizer_file))
    eos = tok.token_to_id('<|im_end|>')
    assert eos == 151645
    class Codec:
        eos_id = eos
        special_text = tuple(x for x in tok.get_vocab() if x.startswith('<|') and x.endswith('|>'))
        def encode(self, text):
            return tok.encode(text, add_special_tokens=False).ids
        def decode(self, ids):
            return tok.decode(list(ids), skip_special_tokens=False)
        def chat(self, system, user):
            return '<|im_start|>system\n'+system+'<|im_end|>\n<|im_start|>user\n'+user+'<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
    codec = Codec()
    eligible, seen, long = [], set(), 0
    for key, row in corpus.items():
        text = normal(row['question'])
        if '/train/' not in key or key in used or text in excluded or text in seen:
            continue
        seen.add(text)
        if len(codec.encode(row['question'])) > 384:
            long += 1
            continue
        eligible.append((hashlib.sha256(('finite-menu-v1|42|'+text).encode()).hexdigest(), key, row))
    selected = sorted(eligible)[:12]
    assert len(selected) == 12
    public = [{'id': key, 'question': row['question'], 'normalized_question_sha256': hashlib.sha256(normal(row['question']).encode()).hexdigest(),
               'record_sha256': digest(row)} for _, key, row in selected]
    previous_path = ROOT/'bottleneck_diagnostics/newtask_utility_20261115_v2/DATA.json'
    previous = read(previous_path)
    train = previous['support']
    assert len(train) == 8 and not set(x['id'] for x in public) & set(x['id'] for x in train)
    data = {'source_revision': manifest['revision'], 'train_development': train, 'evaluation_support': public[:4],
            'evaluation_query': public[4:], 'project_record_new_at_selection': True, 'pretraining_unseen_claimed': False}
    save(out/'DATA.json', data)
    save(out/'TRAIN_SCHEDULE.json', training_schedule([x['id'] for x in train]))
    save(out/'EVALUATION_EPISODES.json', evaluation_episodes([x['id'] for x in public[:4]], [x['id'] for x in public[4:]]))
    # Load the existing strict metric/catalogue without loading a language model.
    sys.path.insert(0, str(ROOT))
    from bottleneck_diagnostics.output_semantics_contract_v1.contracts import CATALOGUE, _metric, operation_id
    gold = {key: str(_metric.final_answer(row['answer'])) for _, key, row in selected}
    assert all(value != 'None' and _metric.parse_number(value) is not None for value in gold.values())
    save(out/'EVALUATION_GOLD.json', gold)
    old_gold_path = ROOT/'bottleneck_diagnostics/newtask_utility_20261115_v2/GOLD.json'
    save(out/'TRAIN_GOLD.json', {row['id']: read(old_gold_path)[row['id']] for row in train})
    completions = [[codec.encode(key)+[eos] for key in slot] for slot in OPS]
    for slot in range(2):
        for index, key in enumerate(OPS[slot]):
            assert len(completions[slot][index]) <= 16
            payload = codec.decode(completions[slot][index][:-1])
            assert payload == key
            assert operation_id(payload, slot=('draft_instruction', 'review_instruction')[slot])['accepted']
    save(out/'COMPLETIONS.json', {'operations': OPS, 'completion_ids_including_EOS': completions, 'eos_id': eos,
                                 'token_log_softmax_is_full_unmasked_vocabulary': True})
    from prompts import policy_ids
    prompt_probes = []
    schedule = read(out/'TRAIN_SCHEDULE.json')
    by_id = {x['id']: x for x in train+public}
    all_groups = [(x['support_ids'], 'train') for x in schedule] + [(x['support_ids'], 'eval') for x in read(out/'EVALUATION_EPISODES.json')]
    for ids, role in all_groups:
        rows = [{'task_id': key, 'question': by_id[key]['question'], 'parent_final': '1' * 256, 'strict': False, 'correct': False} for key in ids]
        for masked in (False, True):
            for slot in (0, 1):
                ids_out = policy_ids(codec, rows, ids, CATALOGUE, slot, masked=masked)
                prompt_probes.append({'role': role, 'support_ids': ids, 'masked': masked, 'slot': slot,
                                      'synthetic_parent_bytes': 256, 'prompt_tokens': len(ids_out), 'input_sha256': digest(ids_out)})
        guard()
    save(out/'PROMPT_ENVELOPE_PROBES.json', prompt_probes)
    save(out/'EXCLUSION_AUDIT.json', {'historical_ids': sorted(used), 'matched_source_sha256': scanned,
      'metadata_exceptions': metadata, 'selected_ids': [x['id'] for x in public], 'eligible': len(eligible),
      'question_over384_tokens_excluded': long, 'no_old_ID_overlap': not set(gold)&used,
      'selection_uses_answers_or_scores': False, 'semantic_paraphrase_dedup_claimed': False})
    files = [B/'REVIEW.md', B/'DATA_PREPARATION_REVIEW.md', previous_path, old_gold_path, source/'SOURCE_MANIFEST.json', spec_path]
    files += list(B.glob('*.py'))
    save(out/'SOURCE_MANIFEST.json', {'source_sha256': {str(p.relative_to(ROOT)): sha(p) for p in files},
      'corpus_sha256': corpus_pins, 'native_tokenizer_sha256': expected_tokenizer,
      'saved_data_sha256': {p.name: sha(p) for p in out.glob('*.json')},
      'selection_commit_parent': '5de2913890ccaa4b65edcc0ab353f4d5c8d6a410'})
    assert not any(x in sys.modules for x in ('torch', 'transformers', 'peft', 'bitsandbytes'))
    guard()
    result = {'status': 'PASS_CPU_DATA_COMPLETION_PROMPT_ASSETS_NOT_REAL_WORKER', 'train_known': len(train),
      'reserved_eval_support': 4, 'reserved_eval_query': 8, 'historical_IDs_excluded': len(used),
      'canonical_completions': 6, 'completion_lengths_including_EOS': [[len(x) for x in slot] for slot in completions],
      'CPU_prompt_envelope_probes': len(prompt_probes), 'maximum_policy_prompt_tokens': max(x['prompt_tokens'] for x in prompt_probes),
      'model_loads': 0, 'new_model_requests': 0, 'GPU_operations': 0, 'updates': 0, 'paid_API_calls': 0,
      'CPU_seconds': time.monotonic()-START, 'peak_RSS_KiB': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
      'complete_REAL_worker': False, 'GPU_training_authorized': False}
    save(out/'RESULTS.json', result)
    print(json.dumps(result))


if __name__ == '__main__':
    try:
        main()
    except BaseException as exc:
        save(B/'ASSET_FAILURE.json', {'status': 'STOP_CPU_ASSET_PREPARATION_NO_RETRY', 'error': repr(exc),
          'traceback': traceback.format_exc(), 'CPU_seconds': time.monotonic()-START,
          'peak_RSS_KiB': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss})
        raise
