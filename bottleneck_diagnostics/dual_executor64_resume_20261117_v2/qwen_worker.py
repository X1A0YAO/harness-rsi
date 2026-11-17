"""One offline GPU process; RPC never accepts evaluation gold or training query IDs."""
import json,os,sys,time,traceback
from fm_common import B,ROOT,ASSETS,read,save,append,digest,sha,setup
from policy_core import distribution,ACTIONS
def emit(i,value=None,error=None):print('@JSON@'+json.dumps({'id':i,'value':value,'error':error},allow_nan=False),flush=True)
class Access:
    def __init__(self,data):
        self.support={x['id'] for x in data['evaluation_support']};self.train={x['id'] for x in data['train_development']};self.query={x['id'] for x in data['evaluation_query']};self.training_sealed=False;self.updates=0;self.phase='support'
    def allow(self,purpose,ids):
        allowed={'eval_parent':self.support,'train_reward':self.train,'eval_query':self.query}
        if purpose not in allowed or not set(ids)<=allowed[purpose]:raise PermissionError('role/ID boundary')
        if purpose=='train_reward' and self.phase!='train':raise PermissionError('training phase boundary')
        if purpose=='eval_query' and self.phase not in ('round1','round2'):raise PermissionError('evaluation phase boundary')
def main():
    if (B/'qwen_execution').exists():raise RuntimeError('GPU namespace already used; no automatic reload')
    out=B/'qwen_execution';out.mkdir();deadline=time.monotonic()+4*3600
    setup();data=read(ASSETS/'DATA.json');access=Access(data);ctx=None
    try:
        for line in sys.stdin:
            m=json.loads(line);i=m['id'];args=m.get('args',{});cmd=m['cmd']
            try:
                if cmd=='load':
                    if ctx is not None:raise RuntimeError('one load only')
                    import subprocess
                    free=int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True,timeout=10).strip().splitlines()[0])
                    save(out/'GPU_ADMISSION.json',{'free_MiB':free,'required_MiB':4096})
                    if free<4096:raise RuntimeError('GPU admission below4GiB free')
                    from fm_runtime import load_context
                    ctx=load_context(out,deadline);ctx.bind(access);result=ctx.load_start();ctx.save_initial();save(out/'P0_VERIFIED.json',result)
                elif ctx is None:raise RuntimeError('load first')
                elif cmd=='phase':
                    target=args['phase'];allowed={'support':('round1',),'round1':('train',),'train':('round2',)}
                    if target not in allowed.get(access.phase,()):raise PermissionError('invalid phase transition')
                    access.phase=target;result={'phase':target}
                elif cmd=='execute':
                    if set(args)!={'key','operations','stage','purpose','pipeline','draft'}:raise PermissionError('closed public executor schema; no gold')
                    before=ctx.parameter_hash();result=ctx.generate(**args)
                    if ctx.parameter_hash()!=before:raise RuntimeError('inference changed adapter')
                elif cmd in ('policy','gate'):
                    if set(args)!={'rows','ids'}:raise PermissionError('closed proposer support schema')
                    if len(args['ids'])!=2 or not set(args['ids'])<=access.support:raise PermissionError('support feedback only')
                    if [r['task_id'] for r in args['rows']]!=args['ids']:raise PermissionError('ordered support feedback')
                    rows=[]
                    for r in args['rows']:
                        if set(r)!={'task_id','question','parent_final','strict','correct'}:raise PermissionError('support schema')
                        def prefix(s,n):
                            ids=list(ctx.codec.encode(s))[:n]
                            while '\ufffd' in ctx.codec.decode(ids):ids.pop()
                            return ctx.codec.decode(ids)
                        rows.append({**r,'question':prefix(r['question'],64),'parent_final':prefix(r['parent_final'],16)})
                    prompts=ctx.prompts(rows,args['ids'],False);before=ctx.parameter_hash()
                    if cmd=='policy':
                        result={**distribution(ctx.energies(prompts)),'parameter_sha256':before,'context_sha256':digest(prompts),'prompts':prompts,'support_rows':rows}
                    else:
                        ctx.set_trainable(True)
                        try:result=ctx.independent_gate(prompts)
                        finally:ctx.set_trainable(False)
                    if ctx.parameter_hash()!=before:raise RuntimeError('policy/gate changed weights')
                elif cmd=='update':
                    if access.phase!='train' or access.training_sealed:raise PermissionError('update phase')
                    if set(args)!={'task_id','prompts','actions','rewards','behavior'} or args['task_id'] not in access.train:raise PermissionError('training IDs only')
                    behavior=args['behavior']
                    if digest(args['prompts'])!=behavior['context_sha256'] or ctx.parameter_hash()!=behavior['parameter_sha256']:raise PermissionError('stale behavior')
                    ctx.set_trainable(True)
                    try:result=ctx.backward_and_step(args['prompts'],args['actions'],args['rewards'],behavior,False)
                    finally:ctx.set_trainable(False)
                    access.updates+=1
                    # Save every actual checkpoint; never choose one using query scores.
                    import torch
                    torch.save({'vector':ctx.vector(),'parameter_sha256':ctx.parameter_hash(),'update':access.updates},out/f'update_{access.updates:02d}_weights.pt')
                    result['recovery_checkpoint'] = ctx.save_resume_checkpoint(f'update_{access.updates:02d}_full_state.pt')
                elif cmd=='seal':
                    if access.phase!='train' or access.training_sealed:raise PermissionError('terminal seal phase')
                    ctx.save_terminal();access.training_sealed=True;result={'updates':access.updates,'parameter_sha256':ctx.parameter_hash()};save(out/'P1_SEAL.json',result)
                elif cmd=='restore':
                    if access.phase!='round2' or args['name'] not in ('initial','terminal'):raise PermissionError('sealed round2 restore only')
                    ctx.restore(args['name']);ctx.set_trainable(False);result={'parameter_sha256':ctx.parameter_hash()}
                elif cmd=='finish':
                    save(out/'LAST_STATE_MANIFEST.json',ctx.save_resume_checkpoint('LAST_STATE.pt'))
                    result={'checks':ctx.final_checks(),'counters':ctx.counter.values,'attempts':ctx.attempts,'resource':ctx.resource(),'updates':access.updates};save(out/'WORKER_SUMMARY.json',result);emit(i,result);break
                else:raise ValueError('unknown command')
                emit(i,result)
            except BaseException as e:
                save(out/'FAILURE.json',{'command':cmd,'id':i,'error':repr(e),'traceback':traceback.format_exc(),'updates':access.updates})
                if ctx is not None:
                    try:ctx.save_failure_checkpoint()
                    except BaseException:pass
                emit(i,error=repr(e));raise
    finally:
        if ctx is not None:save(out/'EXIT_COUNTERS.json',{'counters':ctx.counter.values,'attempts':ctx.attempts,'updates':access.updates})
if __name__=='__main__':main()
