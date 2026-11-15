"""Verify published CPU evidence and source preservation without model imports."""
import ast
import hashlib
import json
from pathlib import Path

B = Path(__file__).resolve().parent
ROOT = B.parents[1]


def read(p):
    return json.loads(p.read_text())


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def main():
    checked = 0
    syntax = []
    for version in (1, 2):
        folder = ROOT / f'bottleneck_diagnostics/upstream_vjp_preparation_20261115_v{version}'
        for path, expected in read(folder / 'IMPLEMENTATION.json')['source_sha256'].items():
            assert sha(ROOT / path) == expected, path
            checked += 1
        assert read(folder / 'AUTHORIZATION_PENDING.json')['approved'] is False
        assert not (folder / 'REAL_RESERVATION.json').exists()
        assert not (folder / 'real_execution').exists()
        assert not (folder / 'CPU_RESULTS.json').exists()
        assert read(folder / 'CPU_FAILURE.json')['status'] == 'STOP_CPU_PREPARATION'
        assert not (folder / 'admission.log').exists()
        count = read(folder / 'cpu_execution/full_pass/paths/engine_failure.json')['counts']
        assert (count['pair_forwards'], count['parameter_backwards'], count['logit_derivatives'], count['updates']) == (17, 3, 1, 0)
        syntax += list(folder.glob('*.py'))
    for name in ('experience_readiness_cpu_20261115_v1', 'saved_grid_credit_20261115_v1'):
        folder = ROOT / 'bottleneck_diagnostics' / name
        manifest = read(folder / 'execution/SOURCE_MANIFEST.json')
        for path, expected in manifest.get('source_sha256', manifest.get('sha256')).items():
            assert sha(ROOT / path) == expected, path
            checked += 1
        syntax += list(folder.glob('*.py'))
    experience = ROOT / 'bottleneck_diagnostics/experience_readiness_cpu_20261115_v1'
    e = read(experience / 'execution/RESULTS.json')
    em = read(experience / 'execution/SOURCE_MANIFEST.json')
    assert sha(experience / 'audit_experiences.py') == em['audit_code_sha256']
    assert sha(experience / 'execution/DEVELOPMENT_EXPERIENCES_DIAGNOSTIC_ONLY.jsonl') == em['experience_file_sha256']
    assert e['comparison_labels'] == {'positive': 22, 'negative': 22, 'tie': 244}
    assert len(e['positive_unique_tasks']) == 2 and e['all_records_quarantined']
    credit = read(ROOT / 'bottleneck_diagnostics/saved_grid_credit_20261115_v1/execution/RESULTS.json')
    assert credit['exact_rational_unbiasedness_all_methods'] and credit['exact_sparse_variance_decomposition']
    assert credit['maximum_central_finite_difference_error'] < 1e-8
    ag = credit['aggregate']
    o, f, s = [ag[k] for k in ('Outcome_RLOO_G2', 'Full_marginal', 'Sparse_marginal_HT')]
    assert f['mean_conditional_trace']['float'] < o['mean_conditional_trace']['float'] < s['mean_conditional_trace']['float']
    for key in ('balanced_4_task_MSE_at_120_pipeline_budget', 'IID_task_MSE_at_120_pipeline_budget'):
        assert o[key]['float'] < f[key]['float'] < s[key]['float']
    for field in ('new_model_loads', 'new_reward_calls', 'new_Executor_requests', 'new_GPU_operations', 'new_parameter_gradients', 'updates', 'paid_API_calls'):
        assert credit[field] == 0
    syntax.append(Path(__file__))
    for path in syntax:
        ast.parse(path.read_text(), filename=str(path))
    result = {'status': 'PASS_EVIDENCE_AND_SOURCE_VERIFICATION_NOT_VJP_INTEGRATION',
      'pinned_source_checks': checked, 'Python_files_AST_checked': len(syntax),
      'both_failed_VJP_versions_preserved': True, 'VJP_integration_passed': False,
      'GPU_authorization_created': False, 'actual_model_or_GPU_execution': False,
      'new_saved_grid_exact_math_passed': True, 'experience_quarantine_confirmed': True,
      'edited_document_sha256': {str(p.relative_to(ROOT)): sha(p) for p in [ROOT/'README.md', ROOT/'RESEARCH_ROUTE.md', ROOT/'paper/MANUSCRIPT.md', ROOT/'paper/EVIDENCE_LEDGER.md']}}
    with (B / 'VERIFICATION.json').open('x') as out:
        json.dump(result, out, indent=2)
    print(json.dumps(result))


if __name__ == '__main__':
    main()
