import assert from 'node:assert/strict';
import fs from 'node:fs';
import {executorFinalText} from '../glm_response_contract_20261117_v1/client-contract.mjs';
import {extractResponse} from '../glm_response_contract_20261117_v1/responses-contract.mjs';
import {draftMessage,reviewMessage} from './protocol.mjs';
const B=new URL('./',import.meta.url),read=n=>JSON.parse(fs.readFileSync(new URL(n,B),'utf8'));
const lines=n=>fs.existsSync(new URL(n,B))?fs.readFileSync(new URL(n,B),'utf8').trim().split('\n').filter(Boolean).map(JSON.parse):[];
const plan=read('RUN_PLAN.json'),run=read('RUN_STATUS.json'),rs=lines('RESPONSES.jsonl'),ev=lines('EVENTS.jsonl'),tr=lines('TRANSPORT.jsonl');
const requests=ev.filter(x=>x.type==='REQUEST');assert.equal(requests.length,run.calls);assert.ok(run.calls<=48);
assert.equal(read('INITIALIZE.json').serverInfo.version,'1.1.0');
const planned=plan.schedule.flatMap(p=>p.harness_order.flatMap(h=>['draft','review'].map(stage=>({repeat:p.repeat,pair_index:p.pair_index,task_id:p.task_id,harness:h,stage}))));
for(const request of requests){
 const expected=planned[request.index];for(const k of Object.keys(expected))assert.equal(request[k],expected[k]);
 const t=plan.tasks.find(x=>x.id===request.task_id);
 assert.equal(request.message,request.stage==='draft'?draftMessage(t,request.harness):reviewMessage(t,executorFinalText(rs.find(x=>x.index===request.index-1).result)));
}
let contracts=0,replays=0;
for(const r of rs){
 if(r.result.status==='completed'){
  const answer=executorFinalText(r.result),replay=extractResponse(r.result.response.raw_response);
  assert.equal(replay.state,'completed');assert.equal(replay.answer,answer);assert.deepEqual(replay.reasoning,r.result.response.reasoning);assert.equal(r.result.response.metadata.model,'glm-5.3');contracts++;replays++;
 }
}
for(const t of tr.filter(x=>x.http_status===200)){assert.equal(t.tls_authorized,true);if(t.model)assert.equal(t.model,'glm-5.3');}
if(run.status==='COMPLETE'){assert.equal(rs.length,48);assert.equal(tr.length,48);assert.equal(contracts,48);assert.ok(tr.every(t=>t.http_status===200));}
assert.ok(run.cleanup_confirmed&&run.bridge_unchanged&&run.code_unchanged);
fs.writeFileSync(new URL('LIVE_INTERFACE_AUDIT.json',B),JSON.stringify({status:'PASS_OBSERVED_RECORDS',run_status:run.status,new_process_version:'1.1.0',response_contract_passes:contracts,raw_response_contract_replays:replays,prompt_and_schedule_checks:requests.length,transport_records:tr.length,cleanup_confirmed:true,additional_API_calls:0},null,2)+'\n',{flag:'wx'});
console.log(JSON.stringify({audit:'PASS_OBSERVED_RECORDS',run_status:run.status,contracts,requests:requests.length,added_API:0}));
