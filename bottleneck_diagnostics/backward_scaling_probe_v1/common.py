"""Admission metadata only. No Torch/Transformers import."""
import json
from pathlib import Path
from bottleneck_diagnostics.resource_load_v1.controller import digest,dump,host_snapshot,headroom_gib
BASE=Path(__file__).resolve().parent
ROOT=BASE.parents[1]
OUT=BASE/'execution'
def check_sources():
    m=json.loads((BASE/'MANIFEST.json').read_text())
    assert all(digest(ROOT/n)==h for n,h in m['source_sha256'].items())
    assert all(digest(ROOT/n)==h for n,h in m['input_sha256'].items())
    assert m['max_model_forwards']==24 and m['max_model_backwards']==17 and m['max_optimizer_updates']==0
    fixture=json.loads((ROOT/'bottleneck_diagnostics/backward_scaling_cpu_v1/RESULTS.json').read_text())
    assert fixture['status']=='PASS_CPU_FIXTURE' and fixture['cuda_initialized'] is False
    assert max(v['absolute_l2'] for v in fixture['results']['torch.float64']['paths'].values())<=1e-10
    return m
def authorize(path):
    a=json.loads(Path(path).read_text())
    if a.get('approved') is not True:raise PermissionError('Explicit path-diagnostic approval is not recorded')
    if a.get('manifest_sha256')!=digest(BASE/'MANIFEST.json'):raise PermissionError('Manifest approval mismatch')
    if not a.get('human_message_reference'):raise PermissionError('Actual approval message missing')
    if a.get('scope')!='backward_scaling_probe_v1':raise PermissionError('Approval scope mismatch')
    check_sources()
    return a
