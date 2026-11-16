import ast,os,sys,time
from fm_common import B,ASSETS,CAPS,read,save,verify,digest
from fm_contracts import Counters
from fm_engine import Access,execute
def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    imp=verify();checks=[]
    def deny(label,fn):
        try:fn()
        except Exception:checks.append(label);return
        raise AssertionError(label)
    counter=Counters()
    for name in ('updates','parameter_backwards'):deny(name,lambda:counter.add(name))
    data=read(ASSETS/'DATA.json');s=[r['id'] for r in data['evaluation_support']];q=[r['id'] for r in data['evaluation_query']]
    a=Access(s,q);deny('query_before_seal',lambda:a.allow('eval_query',[q[0]]));deny('step',a.step);deny('training',lambda:a.allow('train_reward',[s[0]]))
    class Fixture:
        kind='CPU_FIXTURE'
        def __init__(self,fault=None):self.counter=Counters();self.name='initial';self.attempts={};self.fault=fault
        def bind(self,a):self.access=a
        def load_adapters(self):pass
        def restore(self,name):self.name=name
        def parameter_hash(self):return read(B/'ADAPTER_SOURCES.json')[self.name]['parameter_sha256']
        def prompts(self,rows,ids,masked):return [[1,int(masked),0],[1,int(masked),1]]
        def energies(self,p):
            self.counter.add('Proposer_teacher_forwards',6);return [[0.,-1.,-2.],[0.,-1.,-2.]]
        def generate(self,key,ops,stage,purpose,pipeline,draft):
            self.access.allow(purpose,[key]);self.counter.add('Executor_requests')
            if self.fault=='request' and self.counter.values['Executor_requests']==3:raise RuntimeError('fixture request failure')
            return {'text':'0','kept_ids':[1],'generated_ids':[1]}
        def score(self,text,gold):return {'strict':True,'correct':False}
        def final_checks(self):return {'CPU_fixture':True}
    out=B/'cpu_execution';out.mkdir()
    r=execute(Fixture(),out,time.monotonic()+60)
    assert r['counter']['Executor_requests']==672 and r['counter']['Proposer_teacher_forwards']==192
    assert r['counter']['updates']==r['counter']['parameter_backwards']==0
    failed=B/'cpu_failure_fixture';failed.mkdir();fx=Fixture('request')
    deny('request_failure_propagates_no_retry',lambda:execute(fx,failed,time.monotonic()+60))
    assert fx.counter.values['Executor_requests']==3 and not (failed/'QUERY_ACCESS_SEAL.json').exists()
    checks+=['complete_336_pipeline_flow','672_requests','192_scores','all32_selections_sealed_before_gold','five_by64_results','zero_backward_and_updates']
    for p in B.glob('*.py'):ast.parse(p.read_text(),filename=str(p))
    runtime=ast.parse((B/'fm_runtime.py').read_text())
    calls=[ast.unparse(n.func) for n in ast.walk(runtime) if isinstance(n,ast.Call)]
    assert not any(x.endswith(('.backward','.step','AdamW','gradient_checkpointing_enable')) for x in calls)
    checks+=['runtime_no_backward_step_optimizer_or_checkpoint_calls','all_syntax','source_pins_unchanged']
    assert not any(x in sys.modules for x in ('torch','transformers','peft','bitsandbytes'))
    verify();save(B/'CPU_RESULTS.json',{'status':'PASS_EVAL64_CPU','checks':checks,'implementation_sha256':digest(imp),'model_loads':0,'GPU_operations':0,'updates':0})
    print('PASS',len(checks),'CPU controls; fixture is not real model evaluation')
if __name__=='__main__':main()
