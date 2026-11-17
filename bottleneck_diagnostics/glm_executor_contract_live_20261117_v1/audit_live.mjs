import assert from 'node:assert/strict';
import fs from 'node:fs';
import {executorFinalText} from '../glm_response_contract_20261117_v1/client-contract.mjs';
import {extractResponse} from '../glm_response_contract_20261117_v1/responses-contract.mjs';
import {draftMessage,reviewMessage} from './protocol.mjs';
const B=new URL('./',import.meta.url),read=n=>JSON.parse(fs.readFileSync(new URL(n,B),'utf8'));
const rows=n=>fs.readFileSync(new URL(n,B),'utf8').trim().split('\n').map(JSON.parse);
const plan=read('RUN_PLAN.json'),status=read('RUN_STATUS.json'),rs=rows('RESPONSES.jsonl'),ev=rows('EVENTS.jsonl'),tr=rows('TRANSPORT.jsonl');
assert.equal(status.status,'COMPLETE');assert.equal(rs.length,16);assert.equal(tr.length,16);assert.ok(status.cleanup_confirmed);
assert.equal(read('INITIALIZE.json').serverInfo.version,'1.1.0');
for(let i=0;i<16;i++){
 const r=rs[i],request=ev.find(x=>x.type==='REQUEST'&&x.index===i),task=plan.tasks.find(x=>x.id===r.task_id);
 assert.equal(r.index,i);assert.equal(tr[i].index,i);assert.equal(tr[i].http_status,200);assert.equal(tr[i].tls_authorized,true);assert.equal(tr[i].model,'glm-5.3');
 const final=executorFinalText(r.result),replayed=extractResponse(r.result.response.raw_response);assert.equal(replayed.state,'completed');assert.equal(replayed.answer,final);assert.deepEqual(replayed.reasoning,r.result.response.reasoning);
 assert.equal(request.message,r.stage==='draft'?draftMessage(task,r.harness):reviewMessage(task,executorFinalText(rs[i-1].result)));
}
fs.writeFileSync(new URL('LIVE_INTERFACE_AUDIT.json',B),JSON.stringify({status:'PASS',new_process_version:'1.1.0',response_contract_valid:16,exact_raw_response_contract_replays:16,exact_prompt_matches:16,HTTP200_valid_TLS_model_matches:16,additional_API_calls:0,cleanup_confirmed:status.cleanup_confirmed},null,2)+'\n',{flag:'wx'});
console.log('PASS16 live contracts, raw-response replays, prompt reconstruction, TLS/model audit;0 added API');
