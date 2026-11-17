import fs from 'node:fs';
import assert from 'node:assert/strict';
import crypto from 'node:crypto';
import {extractResponse,requireCompletedResponse} from 'file:///C:/Users/64313/codex-glm-bridge/responses-contract.mjs';
const B=new URL('./',import.meta.url),checks=[];
const msg=text=>({type:'message',role:'assistant',status:'completed',content:[{type:'output_text',text}]});
const response=(text='45')=>({status:'completed',model:'glm-5.3',usage:{total_tokens:9},output:[msg(text)]});
function check(name,j,state,code,answer){
 const before=JSON.stringify(j),r=extractResponse(j);
 assert.equal(r.state,state,name);if(code)assert.equal(r.error_code,code,name);if(answer!==undefined)assert.equal(r.answer,answer,name);
 assert.equal(JSON.stringify(j),before,'no raw response mutation');checks.push(name);return r;
}
check('only_final',response(),'completed',null,'45');
let j=response();j.output.unshift({type:'reasoning',content:[{type:'output_text',text:'Simple. 45.'}]});j.output_text='Simple. 45.\n45';
let r=check('reasoning_and_mixed_top_ignored',j,'completed',null,'45');assert.equal(r.reasoning.length,1);assert.equal(r.metadata.top_level_output_text_disagrees,true);assert.equal(r.raw_response.output_text,j.output_text);
check('top_only_not_a_fallback',{status:'completed',output_text:'45'},'invalid','MISSING_STRUCTURED_OUTPUT');
check('reasoning_only',{status:'completed',output:[{type:'reasoning',content:[{type:'output_text',text:'45'}]}]},'invalid','MISSING_FINAL_MESSAGE');
check('empty_output',{status:'completed',output:[]},'invalid','MISSING_FINAL_MESSAGE');
j=response();j.output.push(msg('46'));check('ambiguous_two_messages',j,'invalid','AMBIGUOUS_FINAL_MESSAGES');
j=response();j.output[0].role='user';check('wrong_role',j,'invalid','FINAL_ROLE_NOT_ASSISTANT');
j=response();j.output[0].phase='commentary';check('not_final_phase',j,'invalid','NONFINAL_MESSAGE_PHASE');
j=response();j.status='incomplete';j.incomplete_details={reason:'max_output_tokens'};check('top_incomplete',j,'incomplete','RESPONSE_INCOMPLETE');
j=response();j.finish_reason='length';check('top_length',j,'incomplete','RESPONSE_TRUNCATED');
j=response();j.incomplete_details={reason:'max_output_tokens'};check('completed_but_incomplete_details',j,'incomplete','RESPONSE_TRUNCATED');
j=response();j.output[0].status='incomplete';check('message_incomplete',j,'incomplete','FINAL_MESSAGE_NOT_COMPLETED');
j=response();j.output[0].finish_reason='length';check('message_length',j,'incomplete','FINAL_MESSAGE_TRUNCATED');
j=response();j.output[0].content=[{type:'refusal',refusal:'Cannot comply'}];check('refusal',j,'refused','RESPONSE_REFUSAL');
j=response();j.output[0].content=[{type:'output_text',text:45}];check('nonstring_final',j,'invalid','INVALID_FINAL_CONTENT');
j=response();j.output[0].content=[];check('empty_content',j,'invalid','INVALID_FINAL_CONTENT');
check('empty_text',response('   '),'invalid','EMPTY_FINAL_MESSAGE');
j=response();j.output.push({type:'function_call',name:'hidden'});check('tool_output_not_supported',j,'invalid','UNSUPPORTED_OUTPUT_ITEM');
for(const v of [null,[],1,'45'])check('invalid_object_'+typeof v,v,'invalid','INVALID_RESPONSE_OBJECT');
j=response();j.error={message:'FAKE_CREDENTIAL_MUST_NOT_ESCAPE'};r=check('provider_error_redaction',j,'invalid','PROVIDER_ERROR');assert.ok(!JSON.stringify(r).includes('FAKE_CREDENTIAL_MUST_NOT_ESCAPE'));
j=response('Explain: 45');check('never_extract_numbers',j,'completed',null,'Explain: 45');
j=response();j.output[0].content=[{type:'output_text',text:'4'},{type:'output_text',text:'5'}];check('one_message_ordered_text_segments',j,'completed',null,'45');
assert.throws(()=>requireCompletedResponse({status:'incomplete',output:[]}),/RESPONSE_INCOMPLETE/);
const folder=new URL('../glm_executor_probe_20261117_v3/',B),traces=fs.readFileSync(new URL('transport_trace.jsonl',folder),'utf8').trim().split('\n').map(JSON.parse);
const replay=[];
for(const t of traces){
 const payload={id:t.response_id,model:t.model,status:t.status,usage:t.usage,output:t.output,...(t.output_text!==undefined?{output_text:t.output_text}:{})};
 const result=requireCompletedResponse(payload);replay.push({index:t.index,...result});
}
assert.equal(replay.length,16);assert.equal(replay[1].answer,'45');assert.equal(replay[1].reasoning.length,1);
const sourceSha=crypto.createHash('sha256').update(fs.readFileSync(new URL('transport_trace.jsonl',folder))).digest('hex');
fs.writeFileSync(new URL('SAVED_RESPONSE_REPLAY.json',B),JSON.stringify({note:'Offline new-contract replay, no new API result and no historical score replacement. Original full HTTP body was not stored by v3; reconstruction uses all preserved trace fields.',trace_sha256:sourceSha,replays:replay},null,2),{flag:'wx'});
fs.writeFileSync(new URL('CPU_CONTRACT_RESULTS.json',B),JSON.stringify({status:'PASS_RESPONSE_CONTRACT_CPU',checks,fixture_cases:checks.length,saved_real_responses_replayed:16,new_API_calls:0,source_trace_sha256:sourceSha},null,2),{flag:'wx'});
console.log('PASS',checks.length,'CPU contract cases;16 saved response replays;no API');
