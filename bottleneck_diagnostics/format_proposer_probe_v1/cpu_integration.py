"""One CPU integration: real tokenizer, parameter-free scripted callable, no weights."""
import json,os,sys,time,traceback
from pathlib import Path
from probe_common import B,ROOT,OLD,read,dump,digest,verify_implementation,setup_paths
START=time.monotonic();CONTROLS=[]
def check(name,value):
    if not value:raise AssertionError(name)
    CONTROLS.append(name)
def main():
    if (B/'CPU_INTEGRATION_RESULTS.json').exists() or (B/'cpu_integration_execution').exists():raise RuntimeError('CPU attempt already exists')
    check('CPU_CUDA_hidden',os.environ.get('CUDA_VISIBLE_DEVICES')=='')
    def audit(event,args):
        if event=='open' and isinstance(args[0],(str,bytes)) and os.fsdecode(args[0]).lower().endswith(('.bin','.pt','.pth','.safetensors')):
            raise RuntimeError('CPU weight reads forbidden')
    sys.addaudithook(audit)
    design,impl=verify_implementation();setup_paths()
    from probe_runtime import offline,load_codec,ScriptedCallable,backend_for,Counted
    offline();torch,codec=load_codec(design['model'],cpu=True)
    from probe_prompts import prepare
    planned,contracts,registry,real_catalog,renderer,context=prepare(codec,design)
    check('all_16_requests_prepared',len(planned)==16)
    check('eight_review_eight_actor',sum(q['role']=='executor' for q in planned)==sum(q['role']=='proposer' for q in planned)==8)
    check('eight_pair_contracts',len(contracts)==8)
    check('first_axis_is_review_only',all(q['metadata']['axis']=='A' and q['role']=='executor' for q in planned[:8]))
    check('second_axis_frozen_feedback',all(q['metadata']['shared_context_sha256']==digest(context) for q in planned[8:]))
    for i in range(0,8,2):
        check('A_pair_'+str(i),planned[i]['metadata']['arm']=='F0' and planned[i+1]['metadata']['arm']=='F1' and planned[i]['task_ids']==planned[i+1]['task_ids'])
    for i in range(8,16,2):
        check('B_pair_'+str(i),planned[i]['stream_id']==planned[i+1]['stream_id'] and planned[i]['metadata']['slot']==planned[i+1]['metadata']['slot'])
    out=B/'cpu_integration_execution';out.mkdir(exist_ok=False)
    dump(out/'prepared_requests.json',planned);dump(out/'prompt_contracts.json',contracts)
    from decoder import Trace
    trace=Trace(out/'backend_trace.jsonl');script=ScriptedCallable(torch,codec)
    backend,counted=backend_for(script,torch,codec,registry,trace,START+300,'cpu',cpu=True)
    sentence=design['proposer_axis']['P1_delete_exact_header_sentence']
    class Fixture:
        kind='PARAMETER_FREE_SCRIPTED_CPU_NOT_QWEN_EVIDENCE'
        def generate(self,raw):
            q=json.loads(raw);m=q['metadata']
            if m['axis']=='A':text='#### <number>.' if m['arm']=='F0' else '#### 42'
            elif m['arm']=='P0':text=sentence
            elif m['candidate']==1 and m['slot']=='review_instruction':text=''
            else:text='Compute quantities step by step.' if m['slot']=='draft_instruction' else 'Recompute and verify the arithmetic.'
            script.target=tuple(codec.encode(text))+(codec.eos_id,);script.prompt_length=len(q['input_ids'])
            return backend.generate(raw)
    class FixtureCatalog:
        scores=0
        def score(self,key,text,phase):
            self.scores+=1
            return {'format_valid':text=='#### 42','numeric_correct':text=='#### 42','prediction':'42' if text=='#### 42' else None}
    from probe_engine import run_engine,validate,Ledger
    catalog=FixtureCatalog();before=digest(planned[8:])
    result=run_engine(planned,Fixture(),codec,catalog,renderer,out/'flow',START+300)
    check('no_context_change',before==digest(planned[8:])==result['prepared_B_sha256_before_and_after'])
    check('16_calls_no_cache',backend.calls==16 and result['cache_hits']==0)
    check('eight_fixture_CPU_scores',catalog.scores==8)
    check('full_scripted_forward_accounting',counted.attempts==backend.forward_calls==script.calls<1024)
    check('input_cost_exact',result['ledger']['input_tokens']==sum(len(q['input_ids']) for q in planned)<=32768)
    check('full_output_reservation',result['ledger']['reserved_output_tokens']==4608)
    check('formal_empty_proposal_does_not_retry_or_stop',result['responses'][15]['formal_slot_valid'] is False and len(result['responses'])==16)
    check('format_outcomes_not_hard_failures',sum(x['metric']['format_valid'] for x in result['responses'][:8])==4)
    logs=[json.loads(x) for x in (out/'backend_trace.jsonl').read_text().splitlines()]
    begin={x['receipt']:x for x in logs if x['event']=='begin'}
    for i in range(8,16,2):check('paired_local_rng_'+str(i),begin[i]['local_rng_before']==begin[i+1]['local_rng_before'])
    root=[x for x in logs if x['event']=='root_forward_attempt']
    check('root_records',len(root)==counted.attempts and sum(x['input_tokens'] for x in root)==counted.fed<=37360)
    class Failing:
        calls=0
        def generate(self,raw):
            self.calls+=1;q=json.loads(raw)
            if self.calls==3:raise RuntimeError('Injected technical failure, no retry')
            return {'generated_ids':[codec.eos_id],'input_tokens':len(q['input_ids']),'finish_reason':'eos','logprobs':[]}
    failed=Failing()
    try:run_engine(planned,failed,codec,FixtureCatalog(),renderer,out/'injected_failure',START+300)
    except RuntimeError:pass
    else:raise AssertionError('Failure was ignored')
    partial=read(out/'injected_failure/terminal_failure.json')
    check('failure_stops_at_three_with_partial_receipts',failed.calls==3 and partial['completed_requests']==2 and partial['next_requests_not_started']==13)
    q=planned[8];bad={'generated_ids':[codec.eos_id],'input_tokens':len(q['input_ids']),'finish_reason':'eos','logprobs':[float('nan')]}
    try:validate(bad,q,codec)
    except ValueError:CONTROLS.append('nonfinite_actor_probability_stops')
    else:raise AssertionError('Nonfinite actor accepted')
    cap=Counted(script,lambda v:None,START+300,cpu=True);cap.attempts=4608;old_calls=script.calls
    try:cap(input_ids=torch.tensor([[1]]))
    except RuntimeError:pass
    else:raise AssertionError('Root cap ignored')
    check('root_cap_does_not_call_model',script.calls==old_calls)
    # Actual repaired closeout path with synthetic CPU telemetry only.
    from closeout import finalize
    summary=out/'fixture_worker.json';dump(summary,{'status':'CPU_FIXTURE_COMPLETE','source_scope_sha256':digest(impl)})
    def forbidden_host(**kw):raise AssertionError('CPU integration queried Windows')
    close=finalize(supervisor={'status':'WORKER_EXITED_OK','cleanup':{'confirmed_no_live_owned':True}},
      worker_path=summary,expected_status='CPU_FIXTURE_COMPLETE',scope_sha256=digest(impl),mode='CPU_FIXTURE',
      deadline=START+300,directories=(out,),artifact_limit=64*1024**2,summary_path=out/'fixture_controller.json',
      snapshot_path=out/'never_memory.json',host_query=forbidden_host)
    check('repaired_CPU_closeout',close['status']=='COMPLETE' and close['final_host_query_attempts']==0)
    check('CUDA_never_initialised',torch.cuda.is_initialized() is False)
    check('no_model_loader_import',not hasattr(script,'peft_config') and list(script.parameters())==[])
    design2,impl2=verify_implementation();check('sources_unchanged_after_check',digest(impl2)==digest(impl))
    data={'status':'PASS_CPU_INTEGRATION','controls':len(CONTROLS),'control_names':CONTROLS,
      'elapsed_seconds':time.monotonic()-START,'tokenizer_loads':1,'language_model_loads':0,'GPU_calls':0,
      'backwards':0,'updates':0,'paid_API_calls':0,'real_host_queries':0,'scripted_generation_requests':16,
      'scripted_forward_attempts':counted.attempts,'scripted_fed_tokens':counted.fed,
      'prepared_input_tokens':result['ledger']['input_tokens'],'prompt_max_tokens':max(len(q['input_ids']) for q in planned),
      'implementation_sha256':digest(impl),'fixture_outcomes_are_not_model_performance':True,
      'peak_RSS_KiB':__import__('resource').getrusage(__import__('resource').RUSAGE_SELF).ru_maxrss}
    dump(B/'CPU_INTEGRATION_RESULTS.json',data);print(json.dumps(data),flush=True)

if __name__=='__main__':
    try:main()
    except BaseException as exc:
        dump(B/'CPU_INTEGRATION_FAILURE.json',{'status':'STOP_NO_RETRY_CPU_INTEGRATION','error':repr(exc),
          'traceback':traceback.format_exc(),'controls_passed':CONTROLS,'elapsed_seconds':time.monotonic()-START});raise
