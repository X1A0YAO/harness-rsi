"""Freeze source and previously saved arrays; no NumPy/ML imports."""
import ast,hashlib,importlib.metadata,json,os
from pathlib import Path
B=Path(__file__).resolve().parent;ROOT=B.parent.parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    own=('PLAN.md','prepare.py','verify.py','run.sh')
    source={str((B/n).relative_to(ROOT)):sha(B/n) for n in own}
    for n in own:
        if n.endswith('.py'):ast.parse((B/n).read_text(),filename=n)
    for n in ('DISTRIBUTIONS.npz','RESULTS.json','AUDIT.json','PREPARED.json'):
        p=B.parent/'residual_credit_cpu_v1'/n;source[str(p.relative_to(ROOT))]=sha(p)
    result=json.loads((B.parent/'residual_credit_cpu_v1/RESULTS.json').read_text())
    assert result['status']=='PASS_COMPLETE_FINITE_RESIDUAL_GATE_NOT_LEARNING'
    assert source[str((B.parent/'residual_credit_cpu_v1/DISTRIBUTIONS.npz').relative_to(ROOT))]==result['distributions_sha256']
    value={'status':'FROZEN_BEFORE_ONE_READONLY_BOUND','source_sha256':source,'numpy_version':importlib.metadata.version('numpy')}
    with (B/'PREPARED.json').open('x') as f:json.dump(value,f,indent=2);f.flush();os.fsync(f.fileno())
if __name__=='__main__':main()
