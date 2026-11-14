"""CPU-injectable flow only. No REAL loader or GPU entry point in this version."""
from pathlib import Path
from factor_common import setup,digest,dump
class NoTaskScores:
    def score(self,*a,**kw):raise RuntimeError('No task scoring permitted in this scope')
def execute_flow(planned,full,backend,codec,out,deadline,resource_sample=lambda:{'kind':'CPU_FIXTURE'}):
    setup()
    from interface_engine import run_engine
    before=digest(planned)
    result=run_engine(planned,full,backend,codec,NoTaskScores(),out,deadline,resource_sample)
    if len(result['responses'])!=16 or result['CPU_task_scores']!=0 or result['candidate_executions']!=0 or result['ledger']['reserved_output_tokens']!=1024:raise RuntimeError('All-Proposer count/conservation')
    if before!=digest(planned):raise RuntimeError('Any sealed request mutated')
    dump(Path(out)/'all_request_identity_audit.json',{'before_and_after_sha256':before,'requests':16,'candidate_executions':0,'task_scores':0})
    return result
if __name__=='__main__':raise SystemExit('CPU-only module. No model load or training is implemented here.')
