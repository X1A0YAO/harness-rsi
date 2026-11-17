import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import {fileURLToPath} from 'node:url';
import {run} from './run.mjs';
import {draftMessage,reviewMessage} from './protocol.mjs';
const B=fileURLToPath(new URL('./',import.meta.url)),read=p=>JSON.parse(fs.readFileSync(p,'utf8'));
const source=read(path.join(B,'../glm_executor_probe_20261117_v3/RUN_PLAN.json'));
for(const t of source.tasks)for(const h of source.conditions){
 const key=t.id.split('/').at(-1)+'_'+h;
 assert.equal(draftMessage(t,h),read(path.join(B,'../glm_executor_probe_20261117_v3/'+key+'_draft_request.json')).message);
 const draft=read(path.join(B,'../glm_executor_probe_20261117_v3/'+key+'_draft_result.json')).result.answer;
 assert.equal(reviewMessage(t,draft),read(path.join(B,'../glm_executor_probe_20261117_v3/'+key+'_review_request.json')).message);
}
const schedule=read(path.join(B,'SCHEDULE.json'));assert.equal(schedule.length,12);assert.equal(schedule.filter(p=>p.harness_order[0]==='BASE_BASE').length,6);
const records=[];
for(const fixture of ['success','incomplete','network','wrong_format']){
 const dir=path.join(B,'cpu_'+fixture),r=await run(dir,fixture);assert.equal(r.API_calls,0);assert.ok(r.cleanup_confirmed&&r.bridge_unchanged&&r.code_unchanged);
 assert.equal(r.calls,['success','wrong_format'].includes(fixture)?48:1);
 assert.equal(r.status,fixture==='incomplete'?'RESPONSE_INCOMPLETE':fixture==='network'?'TRANSPORT_FAILURE':'COMPLETE');
 const responses=fs.readFileSync(path.join(dir,'RESPONSES.jsonl'),'utf8').trim().split('\n').map(JSON.parse);
 assert.deepEqual(responses.filter(x=>x.stage==='review').map(x=>[x.repeat,x.task_id,x.harness]),['success','wrong_format'].includes(fixture)?schedule.flatMap(p=>p.harness_order.map(h=>[p.repeat,p.task_id,h])):[]);
 if(fixture==='success'){
  assert.ok(responses.every(x=>x.result.answer==='45'&&x.result.response.reasoning.length===1));
  const events=fs.readFileSync(path.join(dir,'EVENTS.jsonl'),'utf8').trim().split('\n').map(JSON.parse);
  assert.ok(events.filter(x=>x.type==='REQUEST'&&x.stage==='review').every(x=>x.message.includes('\n\nDRAFT:\n45\n')&&!x.message.includes('MIXED_REASONING')&&!x.message.includes('CPU_REASONING')));
 }
 assert.ok(!JSON.stringify(responses).includes('FAKE_SECRET'));
 records.push({fixture,...r});
}
await assert.rejects(run(path.join(B,'cpu_success'),'success'),/EXISTING_RUN_REFUSED/);
fs.writeFileSync(path.join(B,'CPU_RESULTS.json'),JSON.stringify({status:'PASS',prompt_exact_matches:16,fixtures:records,real_API_calls:0,old_logs_not_overwritten:true},null,2)+'\n',{flag:'wx'});
console.log('PASS 16 prompt matches; 4 actual-dependency CPU fixtures; incomplete/network fail-stop; format failure no resampling; final-only draft history; no overwrite;0API');
