"""Resume only missing evaluations; current weights/optimizer start at immutable P0."""
import copy,json,os,random,signal,sys,threading,time,traceback
from collections import Counter
from pathlib import Path
from fm_common import B,ROOT,ASSETS,read,save,append,sha,digest
from runner_base import Runner
from bounded_rpc import RPC
from policy_core import ACTIONS,advantages,coefficients,operations,sample
OLD=B.parent/'dual_executor64_20261117_v1'
def records(p):return [json.loads(x) for x in p.read_text().splitlines() if x]
def key(r):return r['phase'],r['executor'],r['task_id'],r['label']
class ResumeRunner(Runner):
    def __init__(self,out,services=None,fixture=None):
        super().__init__(out,services,fixture)
        prior=records(OLD/'real_execution/PIPELINES.jsonl');status=read(OLD/'real_execution/RUN_STATUS.json')
        if status['updates']!=0 or status['phase']!='round1' or len(prior)!=210:raise RuntimeError('Unsupported or changed source checkpoint')
        self.outputs=[dict(copy.deepcopy(r),origin_run=OLD.name) for r in prior];self.cache={key(r):r for r in self.outputs}
        if len(self.cache)!=len(prior):raise RuntimeError('Duplicate cached completed item')
        self.pipeline_counts.update(Counter(r['phase'] for r in prior));self.seq=max(e['pipeline'] for e in records(OLD/'real_execution/EVENTS.jsonl') if e['type']=='PIPELINE_BEGIN')
        self.initial_seq=self.seq;self.new_pipeline_attempts=Counter();self.restored_skips=0;self.canary_skips=0
        by={r['task_id']:r for r in prior if r['phase']=='support'}
        for ep in self.episodes:
            for ex in ('qwen','glm'):
                rows=[]
                for kid in ep['support_ids'][ex]:
                    r=by[kid]
                    if r['executor']!=ex:raise RuntimeError('Feedback Executor mismatch')
                    rows.append({'task_id':kid,'question':self.tasks[kid]['question'],'parent_final':r['review']['text'],'strict':bool(r['strict']),'correct':bool(r['correct'])})
                self.feedback[ep['episode'],ex]=rows
                p=read(OLD/'real_execution'/f'POLICY_P0_{ep["episode"]}_{ex}.json');self.policies['P0',ep['episode'],ex]=p
                save(out/f'POLICY_P0_{ep["episode"]}_{ex}.json',p)
        self.phase='round1'
        with (out/'RESTORED_PIPELINES.jsonl').open('x') as f:
            for r in self.outputs:f.write(json.dumps(r,separators=(',',':'))+'\n')
        save(out/'RESTORE_PROVENANCE.json',{'source_directory':OLD.name,'completed_items':210,'round1_completed':178,'old_failed_pipeline':211,'old_updates':0,'old_P0_selection_reused_not_resampled':True,'source_pipeline_sha256':sha(OLD/'real_execution/PIPELINES.jsonl'),'source_P0_selection_sha256':sha(OLD/'real_execution/P0_SELECTION_SEAL.json')})
    def pipeline(self,executor,kid,op,label,episode):
        k=(self.phase,executor,kid,label)
        if self.phase in ('round1','round2') and k in self.cache:
            row=self.cache[k]
            if row['operations']!=op or row['episode']!=episode:raise RuntimeError('Cached config mismatch; forbidden to silently replace')
            if row['origin_run']==OLD.name:self.restored_skips+=1
            else:self.canary_skips+=1
            self.event({'type':'COMPLETED_ITEM_REUSED','task_id':kid,'executor':executor,'label':label,'origin_run':row['origin_run'],'original_pipeline':row['pipeline']})
            return row
        self.new_pipeline_attempts[self.phase]+=1
        row=super().pipeline(executor,kid,op,label,episode)
        if k in self.cache:raise RuntimeError('Duplicate newly completed item')
        self.cache[k]=row;return row
    def pending_round1(self):
        pending=[]
        for ti,t in enumerate(self.data['evaluation_query']):
            ep=ti//8
            for ex in (('qwen','glm') if ti%2==0 else ('glm','qwen')):
                labels=['BASE','P0'];labels=labels[ti%2:]+labels[:ti%2]
                for label in labels:
                    if ('round1',ex,t['id'],label) not in self.cache:pending.append({'executor':ex,'task_id':t['id'],'label':label,'episode':ep,'operations':operations(0) if label=='BASE' else operations(self.policies['P0',ep,ex]['argmax'])})
        return pending
    def canary(self):
        pending=self.pending_round1()
        if len(pending)!=78 or pending[0]['executor']!='glm' or pending[0]['task_id']!='gsm8k/train/04530' or pending[0]['label']!='BASE':raise RuntimeError('Unexpected recovery cursor')
        p=pending[0];row=self.pipeline(p['executor'],p['task_id'],p['operations'],p['label'],p['episode'])
        save(self.out/'RESUME_CANARY.json',{'status':'PASS_COMPLETED_ORIGINAL_PENDING_PIPELINE','source_failed_pipeline':211,'new_pipeline':row['pipeline'],'extra_probe_requests':0,'task_id':row['task_id'],'strict':row['strict'],'correct':row['correct'],'GPU_loaded_before_canary':False})
        return row
    def execute_remaining(self):
        gate=self.qwen('gate',{'rows':self.feedback[0,'qwen'],'ids':[r['task_id'] for r in self.feedback[0,'qwen']]})
        save(self.out/'NUMERICAL_GATE.json',gate)
        if not gate['passed']:raise RuntimeError('fresh numerical gate failed')
        save(self.out/'P0_SELECTION_SEAL.json',{'policies':{str(k):v for k,v in self.policies.items()},'restored_from_pre_query_seal':True,'source_sha256':sha(OLD/'real_execution/P0_SELECTION_SEAL.json'),'selection_not_changed_after_query':True})
        r1=self.eval_round(1,['BASE','P0'])
        if all(x==64 for v in r1.values() for x in v.values()):return 'STOP_SATURATED_ROUND1'
        self.phase='train';self.qwen('phase',{'phase':'train'});rng=random.Random(42)
        for group in self.schedule:
            ep=group['episode'];ex=group['executor'];pair=self.feedback[ep,ex]
            record=self.qwen('policy',{'rows':pair,'ids':[r['task_id'] for r in pair]});before_rng=rng.getstate();indices=sample(record,rng);actions=[list(ACTIONS[i]) for i in indices]
            pending={**group,'indices':indices,'actions':actions,'behavior':record,'rng_before_draw':before_rng,'rng_after_draw':rng.getstate()}
            save(self.out/f'GROUP_PENDING_{group["group"]:02d}.json',pending)
            rewards=[int(self.pipeline(ex,group['task_id'],operations(index),f'train_{group["group"]}_candidate_{ci}',ep)['correct']) for ci,index in enumerate(indices)]
            adv=advantages(rewards);terms=coefficients(actions,rewards,record)
            row={**pending,'rewards':rewards,'advantages':adv,'log_probs':[record['log_probs'][i] for i in indices],'entropy':record['entropy'],'updated':False,'all_rewards_equal':len(set(rewards))==1}
            if terms:
                update=self.qwen('update',{'task_id':group['task_id'],'prompts':record['prompts'],'actions':actions,'rewards':rewards,'behavior':record});self.updates+=1;row.update(updated=True,update=update)
            else:row['skip_reason']='EXACT_ZERO_GRADIENT_COEFFICIENTS_NO_ADAM_STEP'
            self.training.append(row);save(self.out/f'TRAIN_GROUP_{group["group"]:02d}.json',row)
            print(json.dumps({'training_group':group['group'],'rewards':rewards,'advantages':adv,'actual_updates':self.updates}),flush=True)
        if self.updates==0:return 'STOP_NO_EFFECTIVE_UPDATE'
        seal=self.qwen('seal');save(self.out/'P1_CHECKPOINT_SEAL.json',seal)
        self.phase='round2';self.qwen('phase',{'phase':'round2'})
        restored=self.qwen('restore',{'name':'initial'});expected={p['parameter_sha256'] for p in self.policies.values()}
        if expected!={restored['parameter_sha256']}:raise RuntimeError('P0 restore byte hash mismatch')
        save(self.out/'P0_RESTORE_HASH_VERIFICATION.json',{'parameter_sha256':restored['parameter_sha256'],'frozen_policy_reused':True,'extra_teacher_forwards':0})
        self.qwen('restore',{'name':'terminal'})
        for ep in range(8):
            for ex in ('qwen','glm'):self.policy(ep,ex,'P1')
        save(self.out/'P1_SELECTION_SEAL.json',{'policies':{str(k):v for k,v in self.policies.items()},'sealed_before_round2_query':True})
        self.eval_round(2,['BASE','P0','P1'],transition=False)
        return 'COMPLETE_TWO_ROUND_EXPERIMENT'
def main():
    from seal_resume import verify_seal
    verify_seal();out=B/'real_execution';out.mkdir(exist_ok=False);r=ResumeRunner(out);cleanup={};timer=None;status='NOT_STARTED'
    try:
        node='/mnt/c/Program Files/nodejs/node.exe';win='D:\\Proj\\harness-rsi\\bottleneck_diagnostics\\'+B.name+'\\glm_rpc.mjs'
        r.services['glm']=RPC([node,win],out,'glm')
        r.canary()  # Original failed pipeline, no new GPU process yet.
        q=RPC([sys.executable,str(B/'qwen_worker.py')],out,'qwen');r.services['qwen']=q
        def stop_gpu():
            save(out/'GPU_HARD_DEADLINE.json',{'seconds':14400,'action':'SIGTERM owned GPU process group'})
            if q.proc.poll() is None:os.killpg(q.proc.pid,signal.SIGTERM)
        timer=threading.Timer(4*3600,stop_gpu);timer.daemon=True;timer.start()
        p0=q.call('load',timeout=600);save(out/'P0_LOAD.json',p0)
        if p0['parameter_sha256']!=read(B/'INITIAL_CHECKPOINT.json')['parameter_sha256']:raise RuntimeError('P0 checkpoint identity mismatch')
        status=r.execute_remaining()
    except BaseException as e:
        status='FAILED_STOP';save(out/'FAILURE.json',{'error':repr(e),'traceback':traceback.format_exc(),'phase':r.phase});print('FAILED_STOP '+repr(e),flush=True)
    finally:
        if timer is not None:timer.cancel()
        cleanup_deadline=time.monotonic()+28
        for name,service in r.services.items():
            service.cleanup_deadline=cleanup_deadline
            try:save(out/(name.upper()+'_FINISH.json'),service.call('finish',timeout=max(.1,min(8,cleanup_deadline-time.monotonic()-5))))
            except BaseException as e:save(out/(name.upper()+'_FINISH_FAILURE.json'),{'error':repr(e)})
            cleanup[name]=service.close()
        with (out/'COMBINED_PIPELINES.jsonl').open('x') as f:
            for row in r.outputs:f.write(json.dumps(row,separators=(',',':'))+'\n')
        final={'status':status,'phase':r.phase,'seconds':time.monotonic()-r.started,'new_pipeline_attempts':dict(r.new_pipeline_attempts),'combined_complete_pipeline_counts':dict(Counter(x['phase'] for x in r.outputs)),'new_logical_stage_requests':r.stage_counts,'new_GLM_actual_attempts':r.glm_attempts,'cumulative_GLM_actual_attempts':215+r.glm_attempts,'new_network_retries':r.api_retries,'new_GLM_observed_tokens':r.glm_tokens,'cumulative_GLM_observed_tokens':69789+r.glm_tokens,'actual_updates':r.updates,'restored_completed_reuses':r.restored_skips,'canary_reuses':r.canary_skips,'cleanup':cleanup}
        save(out/'RUN_STATUS.json',final);print(json.dumps(final),flush=True)
    return 1 if status=='FAILED_STOP' else 0
if __name__=='__main__':sys.exit(main())
