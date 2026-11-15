"""Verify source pins, split evaluation gold, freeze Executor prompts. No model run."""
import ast
import hashlib
import json
import os
from pathlib import Path
import resource
import sys
import time

from asset_reader import Assets
from menu_policy import CAPS
from study_contract import Access

B = Path(__file__).resolve().parent
ROOT = B.parents[1]
START = time.monotonic()


def guard():
    if time.monotonic()-START > 120 or resource.getrusage(resource.RUSAGE_SELF).ru_maxrss > 384*1024:
        raise RuntimeError('Finalization120s/384MiB limit')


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
        json.dump(value, f, indent=2, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    checked = 0
    for name in ('cpu_execution/RESULTS.json', 'CPU_CONTRACT_RESULTS.json'):
        r = read(B/name)
        for key, expected in r['source_sha256'].items():
            p = ROOT/key if '/' in key else B/key
            assert sha(p) == expected, key
            checked += 1
    folder = B/'assets'
    source = read(folder/'SOURCE_MANIFEST.json')
    for key, expected in source['source_sha256'].items():
        assert sha(ROOT/key) == expected, key
        checked += 1
    for key, expected in source['saved_data_sha256'].items():
        assert sha(folder/key) == expected, key
        checked += 1
    data = read(folder/'DATA.json')
    train = [r['id'] for r in data['train_development']]
    support = [r['id'] for r in data['evaluation_support']]
    query = [r['id'] for r in data['evaluation_query']]
    gold = read(folder/'EVALUATION_GOLD.json')
    save(folder/'EVALUATION_SUPPORT_GOLD.json', {key: gold[key] for key in support})
    save(folder/'EVALUATION_QUERY_GOLD.json', {key: gold[key] for key in query})
    access, events = Access(train, support, query), []
    reader = Assets(folder, access, events.append)
    assert set(reader.training_gold()) == set(train)
    assert set(reader.evaluation_support_gold()) == set(support)
    try:
        reader.evaluation_query_gold()
    except PermissionError:
        pass
    else:
        raise AssertionError('Query gold read before seal')
    assert not any(r['file'] == 'EVALUATION_QUERY_GOLD.json' for r in events)
    # Fixture seal, not an actual trained adapter or authorization.
    access.seal('0'*64)
    assert set(reader.evaluation_query_gold()) == set(query)
    assert all(r['file'] != 'EVALUATION_GOLD.json' for r in events)
    from tokenizers import Tokenizer
    spec_path = ROOT/'bottleneck_diagnostics/display_boundary_audit_v1/PENDING_SCOPE.json'
    spec = read(spec_path)['model']
    tokenizer_file = Path(spec['native_path'])/'tokenizer.json'
    assert sha(tokenizer_file) == source['native_tokenizer_sha256']
    tok = Tokenizer.from_file(str(tokenizer_file))
    class Codec:
        special_text = tuple(x for x in tok.get_vocab() if x.startswith('<|') and x.endswith('|>'))
        def encode(self, text):
            return tok.encode(text, add_special_tokens=False).ids
        def chat(self, system, user):
            return '<|im_start|>system\n'+system+'<|im_end|>\n<|im_start|>user\n'+user+'<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
    sys.path.insert(0, str(ROOT/'bottleneck_diagnostics/newtask_utility_20261115_v2'))
    from utility_prompts import templates
    executor_templates = templates(Codec(), {'support': data['train_development']+data['evaluation_support'], 'query': data['evaluation_query']})
    assert len(executor_templates['tasks']) == 20
    save(folder/'EXECUTOR_TEMPLATES.json', executor_templates)
    assert not any(x in sys.modules for x in ('torch', 'transformers', 'peft', 'bitsandbytes'))
    for p in B.glob('*.py'):
        ast.parse(p.read_text())
    save(B/'AUTHORIZATION_PENDING.json', {'approved': False, 'kind': 'FINITE_MENU_RLOO_SHORT_TRAINING_DRAFT_ONLY',
      'reason': 'REAL worker and CPU integration incomplete; user has not approved training', 'caps_draft': CAPS})
    files = list(B.glob('*.py')) + [B/'REVIEW.md', B/'DATA_PREPARATION_REVIEW.md']
    files += list(folder.glob('*.json')) + [B/'cpu_execution/RESULTS.json', B/'CPU_CONTRACT_RESULTS.json']
    save(B/'PREPARATION_MANIFEST.json', {'source_sha256': {str(p.relative_to(ROOT)): sha(p) for p in files},
      'draft_caps': CAPS, 'complete_REAL_worker': False, 'not_an_executable_or_approved_GPU_scope': True})
    result = {'status': 'PASS_CPU_ASSET_FINALIZATION_NOT_REAL_INTEGRATION', 'prior_source_checks': checked,
      'Python_AST_files': len(list(B.glob('*.py'))), 'executor_tasks_prepared': len(executor_templates['tasks']),
      'maximum_executor_draft_input': max(r['max_draft_input'] for r in executor_templates['tasks'].values()),
      'maximum_executor_review_input_including512draft': max(r['max_review_input'] for r in executor_templates['tasks'].values()),
      'query_gold_read_blocked_before_fixture_seal': True, 'combined_gold_not_used_by_phase_reader': True,
      'sidecar_access_fixture_events': events,
      'model_loads': 0, 'GPU_operations': 0, 'optimizer_steps': 0, 'paid_API_calls': 0,
      'complete_REAL_worker': False, 'HF_tokenizer_parity_checked': False, 'NF4_backward_checked': False,
      'CPU_seconds': time.monotonic()-START, 'peak_RSS_KiB': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
    save(B/'CPU_FINALIZATION_RESULTS.json', result)
    print(json.dumps(result))


if __name__ == '__main__':
    main()
