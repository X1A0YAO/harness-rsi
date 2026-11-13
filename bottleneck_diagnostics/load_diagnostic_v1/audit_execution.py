"""Read-only audit of saved load-probe outputs; no Torch/model/evaluator imports."""
import hashlib
import json
import math
from pathlib import Path

BASE = Path(__file__).resolve().parent
ROOT = BASE.parents[1]
OUT = BASE / 'execution'


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    plan = read(BASE / 'PLAN.json')
    assert all(digest(ROOT / p) == h for p, h in plan['sources'].items())
    summary = read(OUT / 'summary.json')
    admission = read(OUT / 'admission.json')
    assert admission['plan_sha256'] == digest(BASE / 'PLAN.json')
    workers = summary['workers']
    modes = [w['mode'] for w in workers]
    assert len(modes) == len(set(modes)) <= 4
    assert modes[0] == 'buffered_original'
    for row in workers:
        assert read(OUT / (row['mode'] + '.exit.json')) == row
        assert (OUT / (row['mode'] + '.started.json')).exists()
        if row['exit_code'] == 0 and row['mode'] != 'gpu_native':
            result = read(OUT / (row['mode'] + '.json'))
            assert result['status'] == 'PASS' and result['torch_imported'] is False
            assert result['files'] == [{'name': f['name'], 'sha256': f['sha256']} for f in plan['files']]
    gpu_loaded = None
    initial_probability_comparison = None
    if summary['status'] == 'PASS_LOAD_ONLY':
        assert (BASE / 'launcher/exit_code').read_text().strip() == '0'
        assert modes == ['buffered_original', 'mmap_original', 'mmap_native', 'gpu_native']
        assert workers[-1]['exit_code'] == workers[-2]['exit_code'] == 0
        assert read(OUT / 'copy.json')['files'] == plan['files']
        assert read(OUT / 'copy.json')['bytes'] == sum(f['bytes'] for f in plan['files']) <= plan['max_new_copy_bytes']
        assert read(OUT / 'environment_before_load.json')['versions'] == plan['versions']
        gpu = read(OUT / 'gpu_native.json')
        assert gpu['model_loads'] == 1 and gpu['forward_pairs'] == 8 and gpu['optimizer_updates'] == 0
        assert gpu['monitor_reward_enumerations'] == 16
        values = gpu['result']
        rewards, entropy, qs = [], [], []
        for row in values['states']:
            x, y = row['state']
            targets = (x ^ y, 1 - y)
            for j in (0, 1):
                p = row['probabilities'][j]
                assert abs(sum(p) - 1) < 1e-12 and all(0 < v < 1 for v in p)
                assert p[targets[j]] == row[f'q{j}']
                h = -sum(v * math.log2(v) for v in p)
                assert abs(h - row['entropy_bits'][j]) < 1e-12
                entropy.append(h)
                qs.append(row[f'q{j}'])
            j_state = .7 * (row['q0'] + row['q1']) - .7 + .25 * row['q0'] * row['q1']
            assert abs(j_state - row['expected_reward']) < 1e-12
            rewards.append(j_state)
        assert abs(sum(rewards)/4 - values['J']) < 1e-12
        assert abs(values['J'] - .07467462021197377) <= 1e-5
        assert abs(sum(entropy)/8 - values['mean_entropy_bits']) < 1e-12
        assert min(qs) == values['min_correct_probability']
        history_path = ROOT / 'round2_ppo_kl_pilot/runs/seed42/S0_main/config.json'
        history = read(history_path)['initial']
        assert [r['state'] for r in history['states']] == [r['state'] for r in values['states']]
        difference = max(abs(old['probabilities'][j][a] - new['probabilities'][j][a])
                         for old, new in zip(history['states'], values['states'])
                         for j in (0, 1) for a in (0, 1))
        initial_probability_comparison = {'path': str(history_path.relative_to(ROOT)),
            'sha256': digest(history_path), 'max_abs_difference_all16_probabilities': difference,
            'note': 'Descriptive read-only comparison, not an additional preregistered runtime gate.'}
        gpu_loaded = True
    elif summary['status'] not in ('STOP_BUFFERED_FAILURE', 'STOP_NATIVE_MMAP_FAILURE', 'STOP_GPU_LOAD_FAILURE'):
        raise AssertionError('Unknown terminal summary')
    elif summary['status'] == 'STOP_GPU_LOAD_FAILURE':
        assert (BASE / 'launcher/exit_code').read_text().strip() == '1'
        assert modes == ['buffered_original', 'mmap_original', 'mmap_native', 'gpu_native']
        assert [r['exit_code'] for r in workers] == [0, 0, 0, 1]
        assert read(OUT / 'copy.json')['files'] == plan['files']
        assert read(OUT / 'copy.json')['bytes'] == sum(f['bytes'] for f in plan['files']) <= plan['max_new_copy_bytes']
        assert read(OUT / 'environment_before_load.json')['versions'] == plan['versions']
        log = (OUT / 'gpu_native.log').read_text()
        assert 'caching_allocator_warmup' in log and 'torch.OutOfMemoryError' in log
        assert not (OUT / 'gpu_native.json').exists()
        assert summary['optimizer_updates'] == 0
        gpu_loaded = False
    record = {'status': 'PASS_RECORDED_EXECUTION_ACCOUNTING', 'execution_status': summary['status'],
              'source_hashes_unchanged': True, 'model_loaded_and_initial_policy_checked': gpu_loaded,
              'no_training_authorized_or_implemented': True,
              'new_model_loads_in_audit': 0, 'new_evaluator_calls_in_audit': 0,
              'initial_probability_comparison': initial_probability_comparison,
              'files_sha256': {str(p.relative_to(ROOT)).replace('\\', '/'): digest(p)
                               for folder in (OUT, BASE / 'launcher') for p in sorted(folder.iterdir()) if p.is_file()}}
    with (BASE / 'EXECUTION_AUDIT.json').open('x', encoding='utf-8') as stream:
        json.dump(record, stream, indent=2)
    print(json.dumps({k: v for k, v in record.items() if k != 'files_sha256'}, indent=2))


if __name__ == '__main__':
    main()
