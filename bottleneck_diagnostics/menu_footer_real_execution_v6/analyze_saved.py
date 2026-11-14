"""Post-execution factorial analysis. Strict parser unchanged; no model/tokenizer imports."""
import base64,builtins,hashlib,json,math,os,sys,time
from pathlib import Path
B=Path(__file__).resolve().parent;ROOT=B.parents[1];W=ROOT/'bottleneck_diagnostics/menu_footer_worker_cpu_v5'
sys.path.insert(0,str(W))
from factor_common import setup,read,sha,digest,dump
setup()
from bottleneck_diagnostics.output_semantics_contract_v1.contracts import operation_id,CATALOGUE,ASCII_EDGE
from bottleneck_diagnostics.display_boundary_audit_v1.prefix_contracts import opcode_prefix_extendable
ORIGINAL_IMPORT=builtins.__import__
def guarded(name,*args,**kw):
    if name.split('.')[0] in ('torch','transformers','tokenizers','peft','bitsandbytes','safetensors','accelerate'):raise RuntimeError('No model or tokenizer imports in post-analysis')
    return ORIGINAL_IMPORT(name,*args,**kw)
builtins.__import__=guarded
def rows(p):return [json.loads(s) for s in p.read_text().splitlines()]
def main():
    start=time.monotonic();out=W/'real_execution';flow=out/'flow'
    exit_info=read(W/'REAL_EXIT.json');worker=read(out/'worker_summary.json');controller=read(W/'real_supervision/controller_summary.json')
    if exit_info['status']!='COMPLETE' or controller['status']!='COMPLETE':raise RuntimeError('Not a complete REAL execution; report failure instead')
    q=read(out/'prepared_requests.json');r=[read(flow/f'response_{i:02d}.json') for i in range(16)]
    design=read(ROOT/'bottleneck_diagnostics/display_boundary_audit_v1/PENDING_SCOPE.json')
    if q!=read(ROOT/'bottleneck_diagnostics/display_boundary_audit_v1/PENDING_REQUESTS.json'):raise RuntimeError('Frozen requests changed')
    if r!=read(flow/'summary.json')['responses'] or worker['high_level_requests']!=len(r):raise RuntimeError('Receipt counts')
    if worker['all_prepared_requests_sha256']!=digest(q) or read(flow/'all_request_identity_audit.json')['before_and_after_sha256']!=digest(q):raise RuntimeError('All16 input seal')
    if worker['model_loads']!=1 or worker['tokenizer_loads']!=1:raise RuntimeError('Load conservation')
    if any(worker[k]!=0 for k in ('backwards','updates','paid_API_calls','Executor_requests','candidate_executions','CPU_task_scores')):raise RuntimeError('Unauthorized work')
    if sum(len(x['input_ids']) for x in q)!=worker['input_tokens'] or sum(len(x['result']['generated_ids']) for x in r)!=worker['output_tokens']:raise RuntimeError('Token accounting')
    if worker['root_forward_attempts']!=worker['output_tokens'] or worker['root_fed_tokens']!=worker['input_tokens']+worker['output_tokens']-16:raise RuntimeError('Forward accounting')
    trace=rows(out/'backend_trace.jsonl');begins={x['receipt']:x for x in trace if x['event']=='begin'};ends={x['receipt']:x for x in trace if x['event']=='end'}
    if len(begins)!=16 or len(ends)!=16 or sum(x['event']=='root_forward_attempt' for x in trace)!=worker['root_forward_attempts']:raise RuntimeError('Trace conservation')
    rng=[]
    for s in range(4):
        group=[x for x in q if x['metadata']['stream_block']==s];states=[begins[x['receipt']] for x in group]
        if len({x['stream_id'] for x in group})!=1 or len({x['local_rng_before'] for x in states})!=1 or len({x['seed'] for x in states})!=1:raise RuntimeError('Paired local RNG mismatch')
        if any(hashlib.sha256(base64.b64decode(x['local_rng_state_base64'])).hexdigest()!=x['local_rng_before'] for x in states):raise RuntimeError('Saved RNG state hash')
        rng.append({'stream_block':s,'receipts':[x['receipt'] for x in group],'seed':states[0]['seed'],'same_initial_local_RNG':True,'cold_cache':all(x['cold_cache'] for x in states)})
    for i in range(16):
        if begins[i]['CPU_rng_before']!=ends[i]['CPU_rng_after'] or begins[i]['CUDA_rng_before']!=ends[i]['CUDA_rng_after']:raise RuntimeError('Global RNG not restored')
        toks=[x for x in trace if x['event']=='token' and x['receipt']==i]
        if [x['token_id'] for x in toks]!=r[i]['result']['generated_ids'] or [x['logprob'] for x in toks]!=r[i]['result']['raw_logprobs']:raise RuntimeError('Token/probability trace')
    # JSON byte-vocabulary lookup only: no HF/Rust tokenizer instance or inference.
    asset=Path(design['model']['native_path'])/'tokenizer.json'
    if sha(asset)!='aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4':raise RuntimeError('Vocabulary identity')
    data=read(asset)
    if data['decoder']['type']!='ByteLevel' or data['model']['type']!='BPE':raise RuntimeError('Unsupported offline byte decoder')
    reverse={v:k for k,v in data['model']['vocab'].items()}
    byte_list=list(range(33,127))+list(range(161,173))+list(range(174,256));chars=byte_list[:];n=0
    for byte in range(256):
        if byte not in byte_list:byte_list.append(byte);chars.append(256+n);n+=1
    inverse={chr(c):b for b,c in zip(byte_list,chars)}
    prompts=read(out/'full_prompts.json');details=[]
    for x in r:
        i=x['receipt'];m=x['metadata'];result=x['result'];slot=m['slot'];raw=result['text']
        packet=operation_id(raw,slot=slot)
        if packet!=x['operation_interface']:raise RuntimeError('Whole-payload parser mismatch')
        buf=b'';prefixes=[];first_bad=None;first_valid=None
        for t,token in enumerate(result['kept_ids'],1):
            buf+=bytes(inverse[c] for c in reverse[token]);prefix=buf.decode('utf-8',errors='replace')
            extendable=opcode_prefix_extendable(prefix,slot);accepted=operation_id(prefix,slot=slot)['accepted']
            if accepted and first_valid is None:first_valid=t
            if not extendable and first_bad is None:first_bad=t
            prefixes.append({'kept_token_index':t,'prefix':prefix,'extendable_to_role_ID':extendable,'complete_ID_now':accepted})
        if buf.decode('utf-8')!=raw:raise RuntimeError('Offline prefix decoder does not reconstruct actual output')
        matched=[k for k,(owner,text) in CATALOGUE.items() if owner==slot and raw.strip(ASCII_EDGE)==k+': '+text]
        details.append({'receipt':i,'metadata':m,'raw_text':raw,'strict_packet':packet,'finish_reason':result['finish_reason'],
          'output_tokens_including_EOS':len(result['generated_ids']),'sequence_logprob':result['sequence_logprob'],
          'exact_catalogue_entry_emission':bool(matched),'catalogue_entry_IDs':matched,
          'entry_text_present_in_prompt':bool(matched) and raw.strip(ASCII_EDGE) in prompts[i]['full_prompt_text'],
          'first_complete_ID_token':first_valid,'first_irreversible_token':first_bad,
          'valid_prefix_then_invalid_whole':first_valid is not None and not packet['accepted'],
          'prefixes':prefixes,'EOS_vocabulary_probability_at_earlier_prefix':'NOT_RECORDED'})
    cells={}
    for condition in ('D0F0','D1F0','D0F1','D1F1'):
        group=[d for d in details if d['metadata']['condition']==condition]
        valid=[d for d in group if d['strict_packet']['accepted']]
        nonbase=[d for d in valid if not d['strict_packet']['operation'].endswith('_BASE')]
        cells[condition]={'requests':len(group),'strict_valid':len(valid),'rate':len(valid)/4,
          'non_BASE':len(nonbase),'BASE':len(valid)-len(nonbase),'invalid':4-len(valid),
          'non_BASE_by_slot':{slot:sum(d['metadata']['slot']==slot for d in nonbase) for slot in ('draft_instruction','review_instruction')},
          'catalogue_entry_emissions':sum(d['exact_catalogue_entry_emission'] for d in group),
          'valid_prefix_then_invalid_whole':sum(d['valid_prefix_then_invalid_whole'] for d in group),
          'EOS':sum(d['finish_reason']=='eos' for d in group),'length':sum(d['finish_reason']=='length' for d in group),
          'output_tokens':sum(d['output_tokens_including_EOS'] for d in group),
          'operations':[d['strict_packet']['operation'] for d in group],
          'positive_control':[{'receipt':d['receipt'],'accepted':d['strict_packet']['accepted'],'operation':d['strict_packet']['operation']} for d in group if d['metadata']['stream_block']==3]}
    lookup={(d['metadata']['stream_block'],d['metadata']['display_factor'],d['metadata']['footer_factor']):d for d in details}
    effects={}
    for axis in ('display','footer'):
        pairs=[]
        for other in (0,1):
            for s in range(4):
                a=lookup[(s,0,other)] if axis=='display' else lookup[(s,other,0)]
                b=lookup[(s,1,other)] if axis=='display' else lookup[(s,other,1)]
                av=a['strict_packet']['accepted'];bv=b['strict_packet']['accepted']
                pairs.append({'stream_block':s,'other_factor':other,'before_receipt':a['receipt'],'after_receipt':b['receipt'],
                  'before_accepted':av,'after_accepted':bv,'rescue':not av and bv,'regression':av and not bv})
        rescues=sum(p['rescue'] for p in pairs);regressions=sum(p['regression'] for p in pairs)
        effects[axis]={'pairs':pairs,'rescues':rescues,'regressions':regressions,'net':rescues-regressions,
          'predeclared_descriptive_support':rescues-regressions>=2 and regressions==0,
          'strata':{str(v):{'rescues':sum(p['rescue'] for p in pairs if p['other_factor']==v),'regressions':sum(p['regression'] for p in pairs if p['other_factor']==v)} for v in (0,1)}}
    gate=cells['D1F1']['strict_valid']==4 and all(v>=1 for v in cells['D1F1']['non_BASE_by_slot'].values())
    historical=ROOT/'bottleneck_diagnostics/output_semantics_execution_v1/real_execution/flow';replication=[]
    for d in details:
        if d['metadata']['condition']=='D0F0':
            old=read(historical/f"response_{d['metadata']['historical_receipt']:02d}.json")
            equal=r[d['receipt']]['result']['generated_ids']==old['result']['generated_ids']
            if not equal:raise RuntimeError('Historical D0F0 generated IDs did not reproduce')
            replication.append({'receipt':d['receipt'],'historical_receipt':d['metadata']['historical_receipt'],'generated_IDs_equal':equal})
    telemetry=rows(W/'real_supervision/telemetry.jsonl');snapshots=[read(W/'real_supervision/admission.json'),read(W/'real_supervision/final_memory.json')]+[p['snapshot'] for p in telemetry]
    old_files=read(B/'PRE_EXECUTION_PRESERVATION.json')['worker_existing_files_sha256']
    if not all(sha(ROOT/p)==h for p,h in old_files.items()):raise RuntimeError('Preexisting CPU/history files changed')
    result={'status':'PASS_COMPLETE_SAVED_FACTORIAL_AUDIT','worker':worker,'exit':exit_info,'controller':controller,
      'cells':cells,'effects':effects,'interaction_rate':cells['D1F1']['rate']-cells['D1F0']['rate']-cells['D0F1']['rate']+cells['D0F0']['rate'],
      'D1F1_predeclared_interface_gate_pass':gate,'positive_controls':{k:v['positive_control'] for k,v in cells.items()},
      'historical_replication':replication,'RNG_pairing':rng,'global_RNG_restored_all16':True,
      'host_memory_samples':len(snapshots),'minimum_observed_headroom_gib':min(x['headroom_gib'] for x in snapshots),
      'request_seconds_sum':sum(x['finished_unix']-x['started_unix'] for x in r),
      'preexisting_files_unchanged':len(old_files),'offline_vocabulary_JSON_reads':1,'post_analysis_tokenizer_instances':0,
      'post_analysis_model_calls':0,'post_analysis_task_scores':0,'elapsed_seconds':time.monotonic()-start,
      'limitations':['Four matched streams, one seed; no significance or task utility claim',
        'Only selected-token logprobs, no EOS vocabulary probability at earlier ID boundary',
        'No Executor/VALUE retest, no candidate execution, no training or transfer evaluation',
        'Passing permits proposing a bounded utility test, not running or training it']}
    dump(B/'REQUEST_DETAILS.json',details);dump(B/'ANALYSIS.json',result)
    print({'status':result['status'],'cells':{k:v['strict_valid'] for k,v in cells.items()},'gate':gate,
      'interaction':result['interaction_rate'],'effects':{k:{a:v[a] for a in ('rescues','regressions','net','predeclared_descriptive_support')} for k,v in effects.items()}},flush=True)
if __name__=='__main__':main()
