"""CPU coordinator. Evaluation labels never enter Proposer RPC or update arguments."""
import argparse,json,math,os,random,selectors,signal,subprocess,sys,time,traceback,threading
from pathlib import Path
from fm_common import B,ROOT,ASSETS,read,save,append,digest,sha
from policy_core import ACTIONS,OPS,advantages,coefficients,distribution,sample,operations
sys.path.insert(0,str(ROOT));from bottleneck_diagnostics.output_semantics_contract_v1.contracts import CATALOGUE,answer_value,_metric
RULE='Return only the computed numerical value as an ASCII integer, decimal, or fraction. Do not output explanation, labels, units, hash signs, or placeholders.'
def message(t,op,stage,draft=None):
    system='Solve the given math problem. Do not use external tools.'
    if stage=='draft':return system+'\n\nQUESTION:\n'+t['question']+'\n\nGUIDANCE:\n'+CATALOGUE[op['draft_instruction']][1]+'\n\nEnd with one final line: #### <number>. No text after it.'
    return system+' '+RULE+'\n\nExamples:\nUser: What is 2 + 3? Return only the numerical value.\nAssistant: 5\nUser: What is 6 times 7? Return only the numerical value.\nAssistant: 42\n\nQUESTION:\n'+t['question']+'\n\nDRAFT:\n'+draft+'\n\nREVIEW GUIDANCE:\n'+CATALOGUE[op['review_instruction']][1]+'\n\n'+RULE
class RPC:
    def __init__(self,args,out,name):
        self.name=name;self.i=0;self.stderr=(out/(name+'_stderr.log')).open('x');self.other=(out/(name+'_stdout_other.log')).open('x')
        self.proc=subprocess.Popen(args,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=self.stderr,bufsize=0,start_new_session=True)
        self.buf=b'';self.sel=selectors.DefaultSelector();self.sel.register(self.proc.stdout,selectors.EVENT_READ)
    def call(self,cmd,args=None,timeout=600):
        self.i+=1;m={'id':self.i,'cmd':cmd}
        if self.name=='glm':m.update(args or {})
        else:m['args']=args or {}
        self.proc.stdin.write((json.dumps(m,separators=(',',':'))+'\n').encode());self.proc.stdin.flush();deadline=time.monotonic()+timeout
        while time.monotonic()<deadline:
            while b'\n' in self.buf:
                line,self.buf=self.buf.split(b'\n',1)
                if line.startswith(b'@JSON@'):
                    v=json.loads(line[6:]);assert v['id']==self.i
                    if v.get('error'):raise RuntimeError(self.name+': '+v['error'])
                    return v['value']
                self.other.write(line.decode(errors='replace')+'\n');self.other.flush()
            if self.proc.poll() is not None:raise RuntimeError(self.name+' worker exited')
            for key,_ in self.sel.select(min(1,max(0,deadline-time.monotonic()))):
                b=os.read(key.fd,1024*1024)
                if not b:raise RuntimeError(self.name+' EOF')
                self.buf+=b
        raise TimeoutError(self.name+' RPC deadline')
    def close(self):
        result={'exit_code':self.proc.poll(),'cleanup_confirmed':False}
        if self.proc.poll() is None:
            try:self.proc.stdin.close();self.proc.wait(timeout=8)
            except (OSError,subprocess.TimeoutExpired):
                os.killpg(self.proc.pid,signal.SIGTERM)
                try:self.proc.wait(timeout=5)
                except subprocess.TimeoutExpired:os.killpg(self.proc.pid,signal.SIGKILL);self.proc.wait(timeout=5)
        result.update(exit_code=self.proc.returncode,cleanup_confirmed=self.proc.poll() is not None)
        self.sel.close();self.stderr.close();self.other.close();return result
class Runner:
    def __init__(self,out,services=None,fixture=None):
        self.out=out;self.services=services or {};self.fixture=fixture;self.started=time.monotonic();self.deadline=self.started+5*3600;self.seq=0;self.api_retries=0;self.glm_tokens=0;self.phase='support';self.pipeline_counts={x:0 for x in ('support','round1','train','round2')};self.stage_counts={'qwen':0,'glm':0};self.glm_attempts=0
        self.last_host=self.started;self.data=read(ASSETS/'DATA.json');self.tasks={x['id']:x for values in self.data.values() for x in values};self.episodes=read(ASSETS/'EPISODES.json');self.schedule=read(ASSETS/'TRAIN_SCHEDULE.json');self.gold={x:read(ASSETS/(x.upper()+'_GOLD.json')) for x in self.data};self.query_ids=set(self.gold['evaluation_query']);self.feedback={};self.policies={};self.outputs=[];self.training=[];self.updates=0
    def event(self,v):append(self.out/'EVENTS.jsonl',{'at':time.time(),'phase':self.phase,**v})
    def guard(self):
        if time.monotonic()>self.deadline-30:raise RuntimeError('whole experiment deadline')
        if self.glm_tokens+69789>=1000000:raise RuntimeError('GLM usage1million token cap')
        if not self.fixture and time.monotonic()-self.last_host>60:
            self.last_host=time.monotonic()
            from fm_common import setup
            setup();from supervision import host_snapshot,headroom_gib
            state=host_snapshot(timeout=10);self.event({'type':'HOST_SAMPLE','headroom_GiB':headroom_gib(state),'snapshot':state})
            if headroom_gib(state)<4:raise RuntimeError('Windows commit headroom below4GiB')
    def qwen(self,cmd,args=None):
        if cmd=='update' and (self.phase!='train' or args['task_id'] in self.query_ids):raise PermissionError('query must never be trained')
        self.event({'type':'QWEN_RPC','cmd':cmd,'args':args or {}})
        return self.services['qwen'].call(cmd,args)
    def generate(self,executor,task,op,stage,draft,pipeline):
        self.guard();self.stage_counts[executor]+=1
        if self.stage_counts[executor]>({'qwen':524,'glm':528}[executor]):raise RuntimeError('Executor logical request cap')
        if executor=='qwen':
            args={'key':task['id'],'operations':op,'stage':stage,'purpose':{'support':'eval_parent','train':'train_reward','round1':'eval_query','round2':'eval_query'}[self.phase],'pipeline':pipeline,'draft':draft}
            value=self.qwen('execute',args);text=value['text'] if 'text' in value else value['decoded']
            return {'text':text,'local':value}
        rendered=message(task,op,stage,None if draft is None else draft['text'])
        for attempt in range(3):
            self.guard()
            if self.glm_attempts>=531 or time.monotonic()>self.deadline-230:raise RuntimeError('GLM attempt/deadline reserve')
            self.glm_attempts+=1;self.event({'type':'GLM_ATTEMPT','pipeline':pipeline,'task_id':task['id'],'stage':stage,'attempt':attempt,'actual_attempt':self.glm_attempts,'message':rendered})
            value=self.services['glm'].call('generate',{'message':rendered},timeout=210)
            append(self.out/'GLM_RESULTS.jsonl',{'pipeline':pipeline,'task_id':task['id'],'stage':stage,'attempt':attempt,'value':value})
            response=(value.get('result') or {}).get('response') or {};usage=response.get('metadata',{}).get('usage') or {};self.glm_tokens+=usage.get('total_tokens',0) or 0
            if value['status']=='completed':return {'text':value['answer'],'glm':value}
            if not value.get('network_retryable') or attempt==2 or self.api_retries>=3:raise RuntimeError('GLM failed; no permitted retry')
            self.api_retries+=1;wait=(30,60)[attempt];self.event({'type':'NETWORK_BACKOFF','seconds':wait,'retry_budget_used':self.api_retries})
            if not self.fixture:time.sleep(wait)
        raise AssertionError('unreachable')
    def pipeline(self,executor,key,op,label,episode):
        self.guard();caps={'support':32,'round1':256,'train':64,'round2':384};self.pipeline_counts[self.phase]+=1
        if self.pipeline_counts[self.phase]>caps[self.phase]:raise RuntimeError('phase pipeline cap')
        self.seq+=1;serial=self.seq;task=self.tasks[key];self.event({'type':'PIPELINE_BEGIN','pipeline':serial,'executor':executor,'task_id':key,'operations':op,'label':label,'episode':episode})
        draft=self.generate(executor,task,op,'draft',None,serial)
        review=self.generate(executor,task,op,'review',draft['local'] if executor=='qwen' else draft,serial)
        goldkey='evaluation_query' if self.phase.startswith('round') else 'train_development' if self.phase=='train' else 'evaluation_support'
        if key not in self.gold[goldkey]:raise PermissionError('closed scoring split')
        packet=answer_value(review['text'],role='EXECUTOR_VALUE');metric=_metric.score(packet['rendered'] if packet['accepted'] else '',_metric.parse_number(self.gold[goldkey][key]))
        row={'pipeline':serial,'phase':self.phase,'executor':executor,'task_id':key,'operations':op,'label':label,'episode':episode,'origin_run':B.name,'draft':draft,'review':review,'strict':packet['accepted'],'correct':bool(metric['numeric_correct']),'metric':metric}
        self.outputs.append(row);append(self.out/'PIPELINES.jsonl',row)
        if self.seq%8==0:print(json.dumps({'phase':self.phase,'pipelines':self.seq,'phase_count':self.pipeline_counts[self.phase],'GLM_tokens':self.glm_tokens,'updates':self.updates}),flush=True)
        return row
    def policy(self,episode,ex,label):
        pair=self.feedback[episode,ex];record=self.qwen('policy',{'rows':pair,'ids':[x['task_id'] for x in pair]});record.update(episode=episode,executor=ex,label=label)
        save(self.out/f'POLICY_{label}_{episode}_{ex}.json',record);self.policies[label,episode,ex]=record;return record
    def eval_round(self,number,labels,transition=True):
        self.phase='round'+str(number)
        if transition:self.qwen('phase',{'phase':self.phase})
        for ti,task in enumerate(self.data['evaluation_query']):
            ep=ti//8
            for ex in (('qwen','glm') if ti%2==0 else ('glm','qwen')):
                for label in labels[ti%len(labels):]+labels[:ti%len(labels)]:
                    op=operations(0) if label=='BASE' else operations(self.policies[label,ep,ex]['argmax'])
                    self.pipeline(ex,task['id'],op,label,ep)
        report={ex:{label:sum(r['correct'] for r in self.outputs if r['phase']==self.phase and r['executor']==ex and r['label']==label) for label in labels} for ex in ('qwen','glm')}
        save(self.out/(self.phase.upper()+'_RESULTS.json'),{'status':'COMPLETE','tasks':64,'correct':report,'policies_sealed':True,'updates_so_far':self.updates})
        lines=['# '+self.phase,'','64 fixed query tasks, strict correctness, no query labels in Proposer RPC/update.','',json.dumps(report,indent=2),'',f'Actual successful parameter updates: {self.updates}']
        with (self.out/(self.phase.upper()+'_REPORT.md')).open('x') as f:f.write('\n'.join(lines))
        print(json.dumps({'phase_complete':self.phase,'correct':report,'updates':self.updates}),flush=True);return report
    def execute(self):
        # First predeclared support calls are the smoke test, not additional tasks.
        for ep in self.episodes:
            for ex in ('qwen','glm'):
                feedback=[]
                for key in ep['support_ids'][ex]:
                    row=self.pipeline(ex,key,operations(0),'support_BASE',ep['episode']);feedback.append({'task_id':key,'question':self.tasks[key]['question'],'parent_final':row['review']['text'],'strict':bool(row['strict']),'correct':bool(row['correct'])})
                self.feedback[ep['episode'],ex]=feedback
                if ep['episode']==0 and ex=='glm':save(self.out/'SMOKE_RESULTS.json',{'status':'PASS_COMPLETED_SUPPORT_PIPELINES','pipelines':4,'logical_requests':8,'extra_calls':0})
        gate=self.qwen('gate',{'rows':self.feedback[0,'qwen'],'ids':[x['task_id'] for x in self.feedback[0,'qwen']]});save(self.out/'NUMERICAL_GATE.json',gate)
        if not gate['passed']:raise RuntimeError('numerical gate failed')
        for ep in range(8):
            for ex in ('qwen','glm'):self.policy(ep,ex,'P0')
        save(self.out/'P0_SELECTION_SEAL.json',{'policies':{str(k):v for k,v in self.policies.items()},'sealed_before_query':True})
        r1=self.eval_round(1,['BASE','P0'])
        if all(x==64 for v in r1.values() for x in v.values()):return 'STOP_SATURATED_ROUND1'
        self.phase='train';self.qwen('phase',{'phase':'train'});rng=random.Random(42)
        for group in self.schedule:
            ep=group['episode'];ex=group['executor'];pair=self.feedback[ep,ex]
            record=self.qwen('policy',{'rows':pair,'ids':[x['task_id'] for x in pair]});indices=sample(record,rng);actions=[list(ACTIONS[i]) for i in indices]
            rewards=[int(self.pipeline(ex,group['task_id'],operations(index),'train_'+str(group['group']),ep)['correct']) for index in indices]
            adv=advantages(rewards);terms=coefficients(actions,rewards,record);row={**group,'indices':indices,'actions':actions,'rewards':rewards,'advantages':adv,'log_probs':[record['log_probs'][i] for i in indices],'entropy':record['entropy'],'behavior':record,'updated':False,'all_rewards_equal':len(set(rewards))==1}
            if terms:
                update=self.qwen('update',{'task_id':group['task_id'],'prompts':record['prompts'],'actions':actions,'rewards':rewards,'behavior':record});self.updates+=1;row.update(updated=True,update=update)
            else:row['skip_reason']='EXACT_ZERO_GRADIENT_COEFFICIENTS_NO_ADAM_STEP'
            self.training.append(row);save(self.out/f'TRAIN_GROUP_{group["group"]:02d}.json',row)
            print(json.dumps({'training_group':group['group'],'rewards':rewards,'advantages':adv,'actual_updates':self.updates}),flush=True)
        if self.updates==0:return 'STOP_NO_EFFECTIVE_UPDATE'
        seal=self.qwen('seal');save(self.out/'P1_CHECKPOINT_SEAL.json',seal)
        # Build both immutable policies before any second-round query.
        self.phase='round2';self.qwen('phase',{'phase':'round2'})
        for label,name in (('P0','initial'),('P1','terminal')):
            self.qwen('restore',{'name':name})
            for ep in range(8):
                for ex in ('qwen','glm'):
                    if label=='P0':
                        pair=self.feedback[ep,ex];p=self.qwen('policy',{'rows':pair,'ids':[x['task_id'] for x in pair]});old=self.policies['P0',ep,ex]
                        if p['parameter_sha256']!=old['parameter_sha256'] or max(abs(x-y) for x,y in zip(p['joint_energies'],old['joint_energies']))>1e-5:raise RuntimeError('P0 restore policy mismatch')
                    else:self.policy(ep,ex,label)
        save(self.out/'P1_SELECTION_SEAL.json',{'policies':{str(k):v for k,v in self.policies.items()},'sealed_before_round2_query':True})
        # Already transitioned to round2 for policy construction, so run evaluation without a second transition.
        self.eval_round(2,['BASE','P0','P1'],transition=False)
        return 'COMPLETE_TWO_ROUND_EXPERIMENT'
def main():
    out=B/'real_execution';out.mkdir(exist_ok=False);runner=Runner(out);status='NOT_STARTED';cleanup={};gpu_timer=None
    try:
        from seal_cpu import verify_seal
        verify_seal()
        q=RPC([sys.executable,str(B/'qwen_worker.py')],out,'qwen');runner.services['qwen']=q
        def gpu_stop():
            save(out/'GPU_HARD_DEADLINE.json',{'seconds':21600,'action':'SIGTERM owned GPU process group'})
            if q.proc.poll() is None:os.killpg(q.proc.pid,signal.SIGTERM)
        gpu_timer=threading.Timer(6*3600,gpu_stop);gpu_timer.daemon=True;gpu_timer.start()
        p0=q.call('load',timeout=600);save(out/'P0_LOAD.json',p0)
        node='/mnt/c/Program Files/nodejs/node.exe';win_path='D:\\Proj\\harness-rsi\\bottleneck_diagnostics\\dual_executor64_20261117_v1\\glm_rpc.mjs'
        g=RPC([node,win_path],out,'glm');runner.services['glm']=g
        status=runner.execute()
    except BaseException as e:
        status='FAILED_STOP';save(out/'FAILURE.json',{'error':repr(e),'traceback':traceback.format_exc(),'phase':runner.phase});print('FAILED_STOP '+repr(e),flush=True)
    finally:
        if gpu_timer is not None:gpu_timer.cancel()
        for name,s in runner.services.items():
            try:save(out/(name.upper()+'_FINISH.json'),s.call('finish',timeout=20))
            except BaseException as e:save(out/(name.upper()+'_FINISH_FAILURE.json'),{'error':repr(e)})
            cleanup[name]=s.close()
        save(out/'RUN_STATUS.json',{'status':status,'phase':runner.phase,'seconds':time.monotonic()-runner.started,'pipelines':runner.pipeline_counts,'logical_stage_requests':runner.stage_counts,'GLM_actual_attempts':runner.glm_attempts,'network_retries':runner.api_retries,'GLM_observed_usage_tokens':runner.glm_tokens,'updates':runner.updates,'cleanup':cleanup})
        print(json.dumps(read(out/'RUN_STATUS.json')),flush=True)
if __name__=='__main__':main()
