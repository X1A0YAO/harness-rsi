"""Read saved diagnostic outputs only: no Torch, model, or evaluator calls."""
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BASE = ROOT / 'bottleneck_diagnostics'
RUN = BASE / 'runs/bottleneck_v1_seed42_20261113'
OUT = BASE / 'analysis_bottleneck_v1_seed42_20261113'


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def lines(path):
    return [json.loads(s) for s in path.read_text(encoding='utf-8').splitlines() if s.strip()]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    manifest = read(RUN / 'manifest.json')
    assert manifest['state'] == 'COMPLETE_DIAGNOSTIC_NOT_ALGORITHM_COMPARISON'
    assert (BASE / 'execution_bottleneck_v1_seed42_20261113/exit_code').read_text().strip() == '0'
    contract = read(BASE / 'RUN_CONTRACT.json')
    assert manifest['contract_sha256'] == sha(BASE / 'RUN_CONTRACT.json')
    assert all(sha(ROOT / p) == h for p, h in contract['source_sha256'].items())
    assert read(BASE / 'validation_20261113_a/CPU_GATE.json')['status'] == 'PASS'
    all_arms, records, hashes = {}, {}, {}
    global_step = 0
    for name, method, count in contract['run_order']:
        folder = RUN / name
        config, summary = read(folder / 'config.json'), read(folder / 'summary.json')
        steps, curve = lines(folder / 'steps.jsonl'), lines(folder / 'curve.jsonl')
        assert len(steps) == count == summary['updates']
        assert summary == next(s for s in manifest['completed'] if s['name'] == name)
        assert [s['update'] for s in steps] == list(range(1, count + 1))
        assert [c['update'] for c in curve] == ([0, 1] if count == 1 else list(range(0, 49, 4)))
        assert summary['final'] == {k: curve[-1][k] for k in summary['final']}
        assert summary['initial_adapter_hash'] == config['initial_adapter_hash']
        assert config['initial'] == {k: curve[0][k] for k in config['initial']}
        for step in steps:
            global_step += 1
            assert step['global_updates'] == global_step
            assert step['cuda'] and step['max_logit_gradient_error'] <= 5e-7
            assert math.isfinite(step['loss_pre_step'])
            assert 0 <= step['clipped_gradient_norm'] <= 1.00001
            assert step['accounting']['backward_calls'] == step['update']
        for point in curve:
            rewards, qs, entropies = [], [], []
            for row in point['states']:
                x, y = row['state']
                labels = (x ^ y, 1 - y)
                for j in (0, 1):
                    p = row['probabilities'][j]
                    assert abs(sum(p) - 1) < 1e-12 and all(0 <= v <= 1 for v in p)
                    assert abs(p[labels[j]] - row[f'q{j}']) < 1e-12
                    entropy = -sum(v * math.log2(v) for v in p if v)
                    assert abs(entropy - row['entropy_bits'][j]) < 1e-12
                    entropies.append(entropy)
                    qs.append(p[labels[j]])
                q0, q1 = row['q0'], row['q1']
                expected = .7 * (q0 + q1) - .7 + .25 * q0 * q1
                assert abs(expected - row['expected_reward']) < 1e-12
                rewards.append(expected)
            assert abs(sum(rewards) / 4 - point['J']) < 1e-12
            assert abs(min(qs) - point['min_correct_probability']) < 1e-12
            assert abs(sum(entropies) / 8 - point['mean_entropy_bits']) < 1e-12
            assert point['positive_control_checkpoint'] == (min(qs) >= .8 and point['J'] >= .58 - 1e-12)
            for j in (0, 1):
                target = [(r['state'][0] ^ r['state'][1], 1 - r['state'][1])[j] for r in point['states']]
                p1 = [r['probabilities'][j][1] for r in point['states']]
                d = sum(p for p, t in zip(p1, target) if t == 1)/2 - sum(p for p, t in zip(p1, target) if t == 0)/2
                assert abs(d - point['discrimination'][j]) < 1e-12
        a = summary['accounting']
        assert a['optimization_forward_pairs'] == count * 8
        assert a['monitor_forward_pairs'] == len(curve) * 8
        assert a['monitor_reward_enumerations'] == len(curve) * 16
        assert a['optimization_input_tokens'] == count * sum(config['prompt_token_lengths'])
        assert a['monitor_input_tokens'] == len(curve) * sum(config['prompt_token_lengths'])
        assert a['sampled_training_evaluator_conditions'] is None
        assert a['optimizer_updates'] == a['backward_calls'] == count
        successes = [c['update'] for c in curve if c['positive_control_checkpoint']]
        assert summary['first_positive_control_checkpoint'] == (successes[0] if successes else None)
        initial, final = curve[0], curve[-1]
        initq = [r[f'q{j}'] for r in initial['states'] for j in (0, 1)]
        finalq = [r[f'q{j}'] for r in final['states'] for j in (0, 1)]
        initce = -sum(math.log(q) for q in initq)/8
        assert abs(steps[0]['loss_pre_step'] - (initce if method == 'CE' else -initial['J'])) < 1e-6
        all_arms[name] = dict(summary)
        all_arms[name].update(initial_J=initial['J'], delta_J=final['J']-initial['J'],
            improved_correct_pairs=sum(b > a for a, b in zip(initq, finalq)),
            norm_clipped_updates=sum(s['raw_gradient_norm'] > 1 for s in steps),
            max_live_logit_gradient_error=max(s['max_logit_gradient_error'] for s in steps),
            final_CE=-sum(math.log(q) for q in finalq)/8, initial_CE=initce)
        records[name] = curve
    assert len({s['initial_adapter_hash'] for s in all_arms.values()}) == 1
    assert global_step == manifest['total']['optimizer_updates'] == 98
    totals = {k: sum(s['accounting'][k] for s in all_arms.values()) for k in
        ('optimization_forward_pairs', 'monitor_forward_pairs', 'optimization_input_tokens',
         'monitor_input_tokens', 'monitor_reward_enumerations', 'backward_calls', 'optimizer_updates')}
    assert totals['optimization_forward_pairs'] == 784 and totals['monitor_forward_pairs'] == 240
    assert totals['monitor_reward_enumerations'] == 480
    for p in sorted(RUN.rglob('*')):
        if p.is_file():
            hashes[p.relative_to(ROOT).as_posix()] = sha(p)
    for p in sorted((BASE / 'execution_bottleneck_v1_seed42_20261113').iterdir()):
        if p.is_file():
            hashes[p.relative_to(ROOT).as_posix()] = sha(p)
    OUT.mkdir(exist_ok=False)
    audit = {'status': 'PASS', 'analysis_only_no_model_or_reward_calls': True,
             'total_updates': global_step, 'totals': totals, 'arms': all_arms,
             'input_sha256': hashes, 'contract_sha256': sha(BASE / 'RUN_CONTRACT.json')}
    (OUT / 'AUDIT.json').write_text(json.dumps(audit, indent=2, allow_nan=False), encoding='utf-8')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), constrained_layout=True)
    for name in ('CE_main', 'EXACT_J_main'):
        curve = records[name]
        x = [c['update'] for c in curve]
        axes[0, 0].plot(x, [c['J'] for c in curve], marker='.', label=name)
        axes[0, 1].plot(x, [c['min_correct_probability'] for c in curve], marker='.', label=name)
        for j, style in ((0, '-'), (1, '--')):
            axes[1, 0].plot(x, [c['discrimination'][j] for c in curve], style, label=f'{name} component {j}')
        axes[1, 1].plot(x, [c['mean_entropy_bits'] for c in curve], marker='.', label=name)
    axes[0, 0].axhline(.58, color='gray', ls=':', label='preregistered threshold')
    axes[0, 1].axhline(.8, color='gray', ls=':', label='preregistered threshold')
    for ax, title in zip(axes.flat, ('Exact expected return J', 'Minimum correct-action probability',
                                   'Conditional discrimination', 'Mean binary entropy (bits)')):
        ax.set(title=title, xlabel='Optimizer updates (seed42 only)')
        ax.grid(alpha=.2)
        ax.legend(fontsize=7)
    fig.suptitle('Full-information positive controls; not a matched evaluation-budget comparison')
    for ext in ('png', 'svg'):
        fig.savefig(OUT / f'learning_curves.{ext}', dpi=160)
    plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), constrained_layout=True)
    entries = [('Initial', records['CE_main'][0]), ('CE48', records['CE_main'][-1]), ('Exact-J48', records['EXACT_J_main'][-1])]
    for ax, (label, point) in zip(axes, entries):
        matrix = [[r['q0'], r['q1']] for r in point['states']]
        im = ax.imshow(matrix, vmin=0, vmax=1, cmap='viridis')
        ax.set(title=label, xticks=[0, 1], xticklabels=['PROMPT', 'TOOL'], yticks=range(4), yticklabels=['00', '01', '10', '11'], ylabel='State')
        for i in range(4):
            for j in range(2):
                ax.text(j, i, f'{matrix[i][j]:.3f}', ha='center', va='center', color='white' if matrix[i][j] < .5 else 'black')
    fig.colorbar(im, ax=list(axes), label='Correct-action probability')
    for ext in ('png', 'svg'):
        fig.savefig(OUT / f'correct_probabilities.{ext}', dpi=160)
    plt.close(fig)
    print(json.dumps({'status': 'PASS', 'totals': totals, 'arms': {k: {f: v[f] for f in
        ('delta_J', 'improved_correct_pairs', 'norm_clipped_updates', 'max_live_logit_gradient_error', 'wall_seconds_including_save')}
        for k, v in all_arms.items()}}, indent=2))


if __name__ == '__main__':
    main()
