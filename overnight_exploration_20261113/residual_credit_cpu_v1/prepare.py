"""Freeze source/JSON metadata only; no numpy, torch or model imports."""
import ast,hashlib,importlib.metadata,json,os
from pathlib import Path
B=Path(__file__).resolve().parent;ROOT=B.parent.parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    own=('PLAN.md','prepare.py','verify.py','run.sh');source={str((B/n).relative_to(ROOT)):sha(B/n) for n in own}
    for n in own:
        if n.endswith('.py'):ast.parse((B/n).read_text(),filename=n)
    paths=('harness_rsi_4060_smoke.py','round3_credit_assignment/policy_points.json','round3_credit_assignment/gradient_exact.json',
      'credit_allocation_diagnostic_v1/VALIDATION.json')
    for p in paths:source[p]=sha(ROOT/p)
    old=json.loads((ROOT/'credit_allocation_diagnostic_v1/VALIDATION.json').read_text())
    for p in paths[:3]:assert source[p]==old['source_input_sha256'][p]
    points=json.loads((ROOT/paths[1]).read_text())
    for row in points['provenance']:
        p=row['cache'];assert sha(ROOT/p)==row['cache_sha256'];source[p]=row['cache_sha256']
        data=json.loads((ROOT/p).read_text())['initial' if row['policy']=='initial' else 'final']['states']
        assert [s['probabilities'] for s in data]==points['policies'][row['policy']]
    value={'status':'FROZEN_FOR_ONE_CPU_RESIDUAL_GATE','source_sha256':source,
      'numpy_version':importlib.metadata.version('numpy'),'native_weight_reads':0,'heavy_imports':0}
    with (B/'PREPARED.json').open('x') as f:json.dump(value,f,indent=2);f.flush();os.fsync(f.fileno())
if __name__=='__main__':main()
