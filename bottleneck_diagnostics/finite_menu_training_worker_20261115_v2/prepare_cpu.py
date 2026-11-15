"""Freeze inputs/code; construct a pending scope only after the CPU suite passes."""
import argparse
import ast

from fm_common import ASSETS, B, PREP, ROOT, CAPS, digest, read, save, sha, verify


def freeze():
    pins = dict(read(ROOT/'bottleneck_diagnostics/config_coverage_20261115_v1/IMPLEMENTATION.json')['source_sha256'])
    old = read(PREP/'PREPARATION_MANIFEST.json')
    for path, expected in old['source_sha256'].items():
        if sha(ROOT/path) != expected: raise RuntimeError('Preparation changed: '+path)
        pins[path] = expected
    files = list(B.glob('*.py')) + [B/'IMPLEMENTATION_REVIEW.md', B/'REVISION.md', PREP/'PREPARATION_MANIFEST.json',
      B.parent/'finite_menu_training_worker_20261115_v1/CPU_RESULTS.json',
      B.parent/'finite_menu_training_worker_20261115_v1/CPU_SCALAR_HASH_PROBE.json']
    for p in B.glob('*.py'): ast.parse(p.read_text(), filename=str(p))
    spec_path = ROOT/'bottleneck_diagnostics/display_boundary_audit_v1/PENDING_SCOPE.json'
    save(B/'MODEL_SPEC.json', read(spec_path)['model'])
    files += [spec_path, B/'MODEL_SPEC.json']
    for p in files: pins[str(p.relative_to(ROOT))] = sha(p)
    for path, expected in pins.items():
        if sha(ROOT/path) != expected: raise RuntimeError('Frozen source mismatch: '+path)
    save(B/'IMPLEMENTATION.json', {'source_sha256': pins, 'caps': CAPS, 'CPU_seconds': 180, 'CPU_RSS_MiB': 384,
       'CPU_context': 'virtual hardware seam; no actual model or optimizer', 'REAL_NF4_gate_required_before_first_step': True})
    save(B/'AUTHORIZATION_PENDING.json', {'approved': False, 'kind': 'USER_FINITE_MENU_RLOO_16_UPDATES_232_EXECUTOR',
       'note': 'No new user GPU/training approval. CPU preparation never authorizes REAL.'})
    print({'status': 'FROZEN_CPU_INPUTS_NOT_REAL_AUTHORIZED', 'sources': len(pins), 'syntax_files': len(list(B.glob('*.py')))})


def scope():
    implementation = verify()
    cpu = read(B/'CPU_RESULTS.json')
    if cpu['status'] != 'PASS_REAL_WORKER_CPU_INTEGRATION_NOT_NF4' or cpu['implementation_sha256'] != digest(implementation):
        raise RuntimeError('Worker CPU gate')
    tensor = read(B/'CPU_TENSOR_RESULTS.json')
    if tensor['status'] != 'PASS_CPU_RUNTIME_TENSOR_BYTES_NOT_NF4':
        raise RuntimeError('Runtime tensor utility CPU gate')
    for name, expected in tensor['source_sha256'].items():
        if sha(B/name) != expected: raise RuntimeError('Tensor utility source changed')
    save(B/'DRAFT_SCOPE.json', {'mode': 'REAL', 'caps': CAPS, 'implementation_sha256': digest(implementation),
      'CPU_results_sha256': sha(B/'CPU_RESULTS.json'), 'CPU_tensor_results_sha256': sha(B/'CPU_TENSOR_RESULTS.json'),
      'out': str(B/'real_execution'), 'supervision_out': str(B/'real_supervision'),
      'checkpoint_initialization': 'fresh LoRA on original frozen NF4 base; no historical toy adapter',
      'paid_API_calls': 0, 'single_attempt_requires_external_user_approval': True})
    print({'status': 'PENDING_SCOPE_PREPARED_NOT_APPROVED', 'CPU_checks': cpu['check_count']})


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('stage', choices=('freeze', 'scope'))
    a = p.parse_args()
    freeze() if a.stage == 'freeze' else scope()
