"""Run the same local task/grade entry point, with any Solver call a hard failure."""
from time import monotonic

from compare_final import HERE,CAPS,setup,gate,evaluation,split_summary
from common import dump,read,sha
from recheck import CPU


class SolverForbidden(CPU):
    def task(self,key):
        if self.tasks>=CAPS['task_executions']:
            raise RuntimeError('Task budget exhausted')
        super().task(key)


def main():
    start=monotonic()
    _,data,_,baseline,_=setup()
    gate()
    receipt=read(HERE/'gpu_admission_denied/EXIT.json')
    if receipt['exit_code']==0 or not receipt['model_process_exited']:
        raise RuntimeError('Expected prior terminated pre-load worker')
    sealed=read(HERE/'SEALED_BEFORE_SCORING.json')
    if any(sha(HERE/n)!=s for n,s in sealed['hashes'].items()):
        raise RuntimeError('Proposals changed after sealing')
    out=HERE/'execution'
    out.mkdir()
    roster=sealed['slots']
    engine=SolverForbidden()
    for f,rows in roster.items():
        for row in rows:
            if row['status']=='ok' and not row['explicit_noop']:
                row['score']=evaluation(row['code'],f,'score',row['key'],data,engine,out)
                print(row['key'],'scores',[x['score'] for x in row['score']['rows']],flush=True)
    report={f:{'candidates':rows,'metrics':split_summary(baseline['seed'][f],rows,'score')}
            for f,rows in roster.items()}
    dump(out/'RESULTS.json',{'families':report,'telemetry':{
        'counts':{'task_executions':engine.tasks,'solver_requests':engine.calls,'model_loads':0,'updates':0},
        'solver_forbidden_during_new_trials':True}})
    dump(HERE/'EXIT.json',{'exit_code':0,'elapsed_seconds':monotonic()-start,
        'model_process_exited':True,'mode':'solver_free_same_task_and_grader'})


if __name__=='__main__':
    main()
