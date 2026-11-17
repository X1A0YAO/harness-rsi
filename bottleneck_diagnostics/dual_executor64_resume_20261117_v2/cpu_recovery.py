"""Recovery integration with actual cached evidence and synthetic new responses only."""
import ast,contextlib,json,os,sys
from pathlib import Path
os.environ['CUDA_VISIBLE_DEVICES']=''
from fm_common import B,ROOT,ASSETS,read,save,sha,digest
from policy_core import distribution
from resume_runner import ResumeRunner,OLD
from runner_base import RPC
def main():
    data=read(ASSETS/'DATA.json');tasks={t['id']:t for vs in data.values() for t in vs};gold={k:v for split in data for k,v in read(ASSETS/(split.upper()+'_GOLD.json')).items()};query={t['id'] for t in data['evaluation_query']};train={t['id'] for t in data['train_development']};p0=read(B/'INITIAL_CHECKPOINT.json')['parameter_sha256'];checks=[]
    def check(n,v):
        if not v:raise AssertionError(n)
        checks.append(n)
    old_sha=sha(OLD/'real_execution/PIPELINES.jsonl')
    class Fake:
        def __init__(self,kind,mode='full'):self.kind=kind;self.mode=mode;self.calls=[];self.loaded=False;self.hash=p0;self.terminal=None;self.steps=0;self.owner=None
        def call(self,cmd,args=None,**kw):
            args=args or {};self.calls.append((cmd,args))
            if cmd=='load':self.loaded=True;return {'parameter_sha256':p0}
            if cmd in ('phase','finish'):return {'phase':args.get('phase'),'CPU_fixture':True}
            if cmd=='gate':check('gate_after_canary_and_load',self.loaded and (self.owner.out/'RESUME_CANARY.json').exists());return {'passed':True,'CPU_fixture':True}
            if cmd=='seal':self.terminal=self.hash;return {'parameter_sha256':self.hash,'updates':self.steps}
            if cmd=='restore':self.hash=p0 if args['name']=='initial' else self.terminal;return {'parameter_sha256':self.hash}
            if cmd=='policy':
                check('policy_support_ids_exclude_query',not set(args['ids'])&query)
                prompts=[[1,2],[1,3]];e=[[0.,0.,0.],[0.,0.,0.]]
                return {**distribution(e),'prompts':prompts,'context_sha256':digest(prompts),'parameter_sha256':self.hash}
            if cmd=='update':
                check('update_only_train_not_query',args['task_id'] in train and args['task_id'] not in query)
                check('fresh_behavior_binding',args['behavior']['parameter_sha256']==self.hash and args['behavior']['context_sha256']==digest(args['prompts']))
                self.steps+=1;self.hash=digest({'step':self.steps});return {'parameter_hash_after':self.hash,'recovery_checkpoint':{'CPU_fixture':True}}
            if cmd=='execute':
                check('local_calls_only_after_load',self.loaded)
                if self.owner.phase=='round1':check('old_Qwen_completed_tasks_not_repeated',args['key'] not in {r['task_id'] for r in self.owner.outputs if r['origin_run']==OLD.name and r['phase']=='round1' and r['executor']=='qwen'})
                good=self.mode!='zero' and args['key'] in train and (args['operations']['draft_instruction']=='DRAFT_QUANTITIES' or args['operations']['review_instruction']=='REVIEW_RECOMPUTE');return {'text':gold[args['key']] if good else '12345678901234567890','kept_ids':[1],'CPU_fixture':True}
            if cmd=='generate':
                if self.mode=='network':return {'status':'failed','network_retryable':True,'result':{'error':'CPU_ECONNRESET','response':None},'CPU_fixture':True}
                matches=[k for k,t in tasks.items() if t['question'] in args['message']];kid=max(matches,key=lambda k:len(tasks[k]['question']))
                if self.owner.phase=='round1':check('old_GLM_completed_tasks_not_repeated',kid not in {r['task_id'] for r in self.owner.outputs if r['origin_run']==OLD.name and r['phase']=='round1' and r['executor']=='glm'})
                good=self.mode!='zero' and kid in train and ('List the given quantities' in args['message'] or 'Recompute the requested quantity' in args['message'])
                return {'status':'completed','answer':gold[kid] if good else '12345678901234567890','result':{'response':{'metadata':{'usage':{'total_tokens':10}}}},'network_retryable':False,'CPU_fixture':True}
            raise ValueError(cmd)
    summary=[]
    for mode in ('full','zero','network'):
        out=B/('cpu_'+mode);out.mkdir();q=Fake('qwen',mode);g=Fake('glm',mode);r=ResumeRunner(out,{'qwen':q,'glm':g},fixture=mode);q.owner=g.owner=r
        check('pending_exact78',len(r.pending_round1())==78);check('source_prefix_restored210',len(r.outputs)==210)
        if mode=='network':
            try:r.canary();raise AssertionError('network failure accepted')
            except RuntimeError as e:check('retry_exhaustion_is_stop','no permitted retry' in str(e))
            check('network_failure_before_GPU_load',len(q.calls)==0 and r.glm_attempts==3 and r.api_retries==2)
            summary.append({'mode':mode,'GPU_loads':0,'real_API':0,'synthetic_attempts':3});continue
        with (out/'stdout.log').open('x') as f,contextlib.redirect_stdout(f):
            r.canary();check('canary_only2requests_noGPU',r.glm_attempts==2 and not q.loaded);q.call('load');status=r.execute_remaining()
        check('all64_round1_complete_without_repeating',sum(x['phase']=='round1' for x in r.outputs)==256)
        check('old_completed_objects_unchanged',all({k:v for k,v in x.items() if k!='origin_run'}==readline for x,readline in zip(r.outputs[:210],[json.loads(x) for x in (OLD/'real_execution/PIPELINES.jsonl').read_text().splitlines()])))
        check('wrong_old_results_not_resampled',sum(not x['correct'] for x in r.outputs[:210])>0 and r.restored_skips==178 and r.canary_skips==1)
        if mode=='full':
            check('new_budget_exact524_528',r.stage_counts=={'qwen':524,'glm':528});check('entire736_successful_pipelines',len(r.outputs)==736);check('max16_actual_virtual_updates',0<r.updates<=16);check('all384_round2_controls',sum(x['phase']=='round2' for x in r.outputs)==384)
        else:check('zero_signal_noP1_or_round2',status=='STOP_NO_EFFECTIVE_UPDATE' and r.updates==0 and sum(x['phase']=='round2' for x in r.outputs)==0)
        save(out/'STATUS.json',{'status':status,'new_stage_requests':r.stage_counts,'virtual_updates':r.updates,'completed_combined':len(r.outputs),'real_API':0,'real_GPU':0});summary.append({'mode':mode,'status':status,'real_API':0,'real_GPU':0})
    # New Node cap/namespace wiring with the real dependency and injected transport.
    out=B/'cpu_node_client';out.mkdir();win='D:\\Proj\\harness-rsi\\bottleneck_diagnostics\\'+B.name
    rpc=RPC(['/mnt/c/Program Files/nodejs/node.exe',win+'\\glm_rpc.mjs','--cpu-out='+win+'\\cpu_node','--fixture=success'],out,'glm')
    try:
        v=rpc.call('generate',{'message':'CPU recovery fixture'},timeout=15);check('actual_Node_final_message_contract',v['answer']=='45' and v['result']['response']['contract_version']=='glm-responses-final-message-v1');rpc.call('finish',timeout=5)
    finally:check('actual_Node_owned_cleanup',rpc.close()['cleanup_confirmed'])
    check('no_old_file_overwrite',sha(OLD/'real_execution/PIPELINES.jsonl')==old_sha)
    for p in B.glob('*.py'):ast.parse(p.read_text(),filename=str(p))
    check('RLOO_math_source_unchanged',sha(B/'policy_core.py')==sha(OLD/'policy_core.py'))
    for n in ('fm_roles.py','deterministic_role.py','fm_tensor.py'):
        check('actual_PEFT_role_code_unchanged_'+n,sha(B/n)==sha(OLD/n))
    save(B/'CPU_RESULTS.json',{'status':'PASS_RESUME_CPU_INTEGRATION','checks':checks,'check_count':len(checks),'fixture_scenarios':summary,'previous_actual_Torch_PEFT_math_evidence_sha256':sha(OLD/'CPU_RESULTS.json'),'old_record_sha256_unchanged':old_sha,'real_GPU_loads':0,'real_API_calls':0})
    print(json.dumps({'status':'PASS_RESUME_CPU_INTEGRATION','checks':len(checks),'GPU':0,'API':0}))
if __name__=='__main__':main()
