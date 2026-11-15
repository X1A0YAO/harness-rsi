"""CPU scalar-loss/teacher-forcing gate. No model load, optimizer or updates."""
import ast
import copy
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import random
import resource
import sys
import time
import traceback

from menu_policy import CAPS, budget_check, cache, coefficients, diagnostics, digest, kl, log_probs, normalized_objective, objective, sample_pair, validate_cache

B = Path(__file__).resolve().parent
START = time.monotonic()
CHECKS = []


def guard():
    elapsed = time.monotonic() - START
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if elapsed > 120 or peak > 768 * 1024:
        raise RuntimeError(f'CPU core bound: elapsed={elapsed}, peak_KiB={peak}; 120s/768MiB')


def check(name, condition):
    if not condition:
        raise AssertionError(name)
    CHECKS.append(name)
    guard()


def rejects(name, fn):
    try:
        fn()
    except (ValueError, TypeError):
        check(name, True)
        return
    raise AssertionError(name + ' was not rejected')


def save(p, value):
    with p.open('x') as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())


def main():
    out = B / 'cpu_execution'
    out.mkdir(exist_ok=False)
    check('CUDA_hidden', os.environ.get('CUDA_VISIBLE_DEVICES') == '')
    for p in B.glob('*.py'):
        ast.parse(p.read_text(), filename=str(p))
    check('budget_conservation', sum(budget_check().values()) == 116)
    es = [[-9.1, -7.5, -5.2], [-2.2, -6.6, -4.7]]
    binding = {'context_sha256': 'context', 'parameter_sha256': 'params', 'completion_sha256': 'completions'}
    old = cache(es, **binding)
    es[0][0] = 100
    check('cache_deep_detached_copy', old['energies'][0][0] == -9.1)
    validate_cache(old, **binding)
    bad = copy.deepcopy(old)
    bad['probabilities'][0][0] += .1
    rejects('cache_tamper_denied', lambda: validate_cache(bad, **binding))
    rejects('stale_parameter_cache_denied', lambda: validate_cache(old, **{**binding, 'parameter_sha256': 'other'}))
    rejects('wrong_context_cache_denied', lambda: validate_cache(old, **{**binding, 'context_sha256': 'other'}))
    rejects('wrong_completion_cache_denied', lambda: validate_cache(old, **{**binding, 'completion_sha256': 'other'}))
    rejects('nonfinite_energy_denied', lambda: log_probs([0, 1, float('nan')]))
    rejects('bool_reward_denied', lambda: coefficients(((0, 0), (1, 1)), [True, 0]))
    rng, repeat = random.Random(42), random.Random(42)
    sequence = [sample_pair(old, rng) for _ in range(8)]
    check('owned_RNG_reproducible', sequence == [sample_pair(old, repeat) for _ in range(8)])
    check('entropy_valid', all(0 < x <= math.log(3) for x in diagnostics(old)['entropy_by_slot']))
    check('identical_policy_KL_zero', abs(kl(old, old)) < 1e-15)
    shifted = cache([[x + 7 for x in row] for row in old['energies']], **binding)
    check('slot_shift_invariant_policy', abs(kl(shifted, old)) < 1e-13)
    actions = list(itertools.product(range(3), repeat=2))
    max_loss_diff = 0.0
    max_energy_FD_error = 0.0
    for a in actions:
        for b in actions:
            for rewards in ((0, 0), (1, 0), (.5, 1)):
                pair = (a, b)
                max_loss_diff = max(max_loss_diff, abs(objective(old['energies'], pair, rewards) - normalized_objective(old['energies'], pair, rewards)))
                weights = coefficients(pair, rewards)
                for slot, op in itertools.product(range(2), range(3)):
                    ep, em = copy.deepcopy(old['energies']), copy.deepcopy(old['energies'])
                    ep[slot][op] += 1e-5
                    em[slot][op] -= 1e-5
                    fd = (normalized_objective(ep, pair, rewards) - normalized_objective(em, pair, rewards)) / 2e-5
                    max_energy_FD_error = max(max_energy_FD_error, abs(fd - weights.get((slot, op), 0.0)))
    check('RLOO_normalizer_cancellation_243_cases', max_loss_diff < 1e-12)
    check('selected_energy_gradient_matches_normalized_1458_FDs', max_energy_FD_error < 1e-8)
    check('same_actions_or_equal_rewards_exactly_zero', not coefficients(((0, 1), (0, 1)), (.5, 1)) and not coefficients(((0, 1), (1, 2)), (1, 1)))
    # Import Torch only after pure-CPU budget/policy gates; never import Transformers/PEFT.
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.cuda._lazy_init = lambda *a, **kw: (_ for _ in ()).throw(RuntimeError('CUDA forbidden'))
    torch.optim.Optimizer.__init__ = lambda *a, **kw: (_ for _ in ()).throw(RuntimeError('Optimizer forbidden'))
    torch.load = lambda *a, **kw: (_ for _ in ()).throw(RuntimeError('Weight loading forbidden'))
    check('CUDA_not_initialized', not torch.cuda.is_initialized())
    from torch_scores import sequence_energy, selected_loss
    from types import SimpleNamespace
    vocab, eos = 7, 6
    base = torch.arange(49, dtype=torch.float64).reshape(7, 7) * .005
    adapter = torch.tensor([[(i * 3 + j * 2 - 7) * .003 for j in range(7)] for i in range(7)], dtype=torch.float64, requires_grad=True)
    class Tiny:
        def __init__(self, enabled=True):
            self.enabled = enabled
        def __call__(self, input_ids, attention_mask, use_cache, logits_to_keep, return_dict):
            assert not use_cache and return_dict and attention_mask.shape == input_ids.shape
            counts = torch.nn.functional.one_hot(input_ids, num_classes=vocab).to(torch.float64).cumsum(1)
            weight = base + adapter if self.enabled else base
            return SimpleNamespace(logits=(counts @ weight)[:, -logits_to_keep:, :])
    model = Tiny()
    prompts = [[0, 1], [2, 1, 0]]
    completions = [[[1, eos], [2, 3, eos], [4, eos]], [[3, eos], [4, 5, eos], [1, 2, eos]]]
    trace = []
    def energy(s, a, m=model):
        return sequence_energy(m, prompts[s], completions[s][a], eos_id=eos, device='cpu', trace=trace.append)
    pair, rewards = ((0, 1), (2, 0)), (.5, 1)
    original_hash = digest(adapter.detach().tolist())
    all_energy = [[energy(s, a) for a in range(3)] for s in range(2)]
    logs = [torch.log_softmax(torch.stack(row), 0) for row in all_energy]
    direct_normalized = -.5 * (rewards[0] - rewards[1]) * sum(logs[s][pair[0][s]] - logs[s][pair[1][s]] for s in range(2))
    direct_normalized.backward()
    gradient_all = adapter.grad.detach().clone()
    normalized_loss = float(direct_normalized.detach())
    adapter.grad = None
    selected = {key: energy(*key) for key in coefficients(pair, rewards)}
    loss = selected_loss(selected, pair, rewards)
    loss.backward()
    selected_gradient = adapter.grad.detach().clone()
    check('Torch_selected_scalar_loss_equals_normalized', abs(float(loss.detach()) - normalized_loss) < 1e-12)
    check('Torch_actual_scalar_backward_matches_full_menu_gradient', float((gradient_all - selected_gradient).abs().max()) < 1e-12)
    adapter.grad = None
    selected_loss({key: energy(*key) for key in coefficients(pair, rewards)}, pair, rewards).backward()
    check('Torch_direct_scalar_backward_repeatability', float((adapter.grad - selected_gradient).abs().max()) < 1e-12)
    # Independent Python causal-prefix model and finite differences, no parameter mutation.
    b, w = base.tolist(), adapter.detach().tolist()
    def py_energy(weights, s, a, omit_eos=False, mean=False):
        prefix = list(prompts[s])
        values = []
        for target in completions[s][a]:
            counts = [prefix.count(k) for k in range(vocab)]
            logits = [sum(counts[k] * (b[k][j] + weights[k][j]) for k in range(vocab)) for j in range(vocab)]
            mx = max(logits)
            if not (omit_eos and target == eos):
                values.append(logits[target] - mx - math.log(sum(math.exp(x - mx) for x in logits)))
            prefix.append(target)
        return sum(values) / len(values) if mean else sum(values)
    def py_loss(weights, **kw):
        return sum(coef * py_energy(weights, s, a, **kw) for (s, a), coef in coefficients(pair, rewards).items())
    check('teacher_forcing_last_m_alignment_matches_serial_prefixes', max(abs(float(all_energy[s][a].detach()) - py_energy(w, s, a)) for s, a in itertools.product(range(2), range(3))) < 1e-12)
    max_param_fd, eos_delta, mean_delta = 0.0, 0.0, 0.0
    for i, j in itertools.product(range(vocab), repeat=2):
        wp, wm = copy.deepcopy(w), copy.deepcopy(w)
        wp[i][j] += 1e-6
        wm[i][j] -= 1e-6
        fd = (py_loss(wp) - py_loss(wm)) / 2e-6
        max_param_fd = max(max_param_fd, abs(fd - float(selected_gradient[i, j])))
        eos_fd = (py_loss(wp, omit_eos=True) - py_loss(wm, omit_eos=True)) / 2e-6
        mean_fd = (py_loss(wp, mean=True) - py_loss(wm, mean=True)) / 2e-6
        eos_delta = max(eos_delta, abs(fd - eos_fd))
        mean_delta = max(mean_delta, abs(fd - mean_fd))
    check('49_parameter_independent_FD', max_param_fd < 1e-8)
    check('EOS_omission_negative_control_detected', eos_delta > 1e-5)
    check('length_average_negative_control_detected', mean_delta > 1e-5)
    rejects('missing_EOS_rejected', lambda: sequence_energy(model, [0], [1], eos_id=eos, device='cpu'))
    rejects('embedded_EOS_rejected', lambda: sequence_energy(model, [0], [eos, 1, eos], eos_id=eos, device='cpu'))
    rejects('overlong_input_rejected_no_truncation', lambda: sequence_energy(model, [0] * 2048, [1, eos], eos_id=eos, device='cpu'))
    rejects('empty_zero_credit_graph_rejected', lambda: selected_loss({}, pair, (0, 0)))
    check('zero_credit_scalar_has_grad_path', selected_loss({(0, 0): energy(0, 0)}, pair, (0, 0)).requires_grad)
    with torch.no_grad():
        disabled_before = float(energy(0, 0, Tiny(False)))
        enabled = float(energy(0, 0))
        disabled_after = float(energy(0, 0, Tiny(False)))
    check('tiny_adapter_isolation_control', disabled_before == disabled_after and abs(enabled - disabled_before) > 1e-6)
    check('no_parameter_updates', original_hash == digest(adapter.detach().tolist()))
    check('no_HF_or_weight_loading_packages', not any(x in sys.modules for x in ('transformers', 'peft', 'bitsandbytes', 'accelerate')))
    guard()
    result = {'status': 'PASS_CPU_POLICY_CORE_NOT_REAL_WORKER', 'checks': CHECKS, 'check_count': len(CHECKS),
      'CPU_model_fixture': '7-token causal cumulative-count model; not Qwen',
      'Torch_version': torch.__version__, 'actual_tiny_scalar_backwards': 3,
      'maximum_energy_gradient_FD_error': max_energy_FD_error,
      'maximum_parameter_gradient_FD_error': max_param_fd, 'normalizer_cancellation_loss_error': max_loss_diff,
      'EOS_omission_gradient_negative_control': eos_delta, 'length_average_gradient_negative_control': mean_delta,
      'teacher_forward_attempts': sum(x['kind'].endswith('_attempt') for x in trace),
      'model_loads': 0, 'GPU_operations': 0, 'parameter_updates': 0, 'optimizers': 0, 'paid_API_calls': 0,
      'elapsed_seconds': time.monotonic() - START, 'peak_RSS_KiB': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
      'complete_REAL_worker': False, 'GPU_training_authorized': False,
      'source_sha256': {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in list(B.glob('*.py')) + [B/'REVIEW.md']}}
    save(out / 'RESULTS.json', result)
    save(out / 'TRACE.json', trace)
    print(json.dumps(result))


if __name__ == '__main__':
    try:
        main()
    except BaseException as exc:
        save(B/'CPU_FAILURE.json', {'status': 'STOP_CPU_CORE_NO_RETRY', 'error': repr(exc), 'traceback': traceback.format_exc(),
          'checks': CHECKS, 'elapsed_seconds': time.monotonic()-START, 'peak_RSS_KiB': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss})
        raise
