import {spawn} from 'node:child_process';
import readline from 'node:readline';
import fs from 'node:fs';
import path from 'node:path';
import crypto from 'node:crypto';
import {fileURLToPath} from 'node:url';
import {executorFinalText} from '../glm_response_contract_20261117_v1/client-contract.mjs';
import {CONDITIONS,draftMessage,reviewMessage} from './protocol.mjs';
const B=fileURLToPath(new URL('./',import.meta.url));
const sha=p=>crypto.createHash('sha256').update(fs.readFileSync(p)).digest('hex');
const read=p=>JSON.parse(fs.readFileSync(p,'utf8').replace(/^\uFEFF/,''));
export async function run(out,fixture=null){
 if(fs.existsSync(path.join(out,'RUN_PLAN.json')))throw Error('EXISTING_RUN_REFUSED');
 fs.mkdirSync(out,{recursive:true});
 const write=(n,v)=>fs.writeFileSync(path.join(out,n),JSON.stringify(v,null,2)+'\n',{flag:'wx'});
 const event=v=>fs.appendFileSync(path.join(out,'EVENTS.jsonl'),JSON.stringify({at:new Date().toISOString(),...v})+'\n');
 const source=read(path.join(B,'../glm_executor_probe_20261117_v3/RUN_PLAN.json'));
 const expected=read(path.join(B,'../glm_response_contract_20261117_v1/AUDIT.json'));
 const bridge='C:/Users/64313/codex-glm-bridge/';
 const hashes=Object.fromEntries(['server.mjs','responses-contract.mjs'].map(n=>[n,sha(bridge+n)]));
 for(const n of Object.keys(hashes))if(hashes[n]!==expected.deployed_file_sha256[n])throw Error('DEPLOYED_SOURCE_CHANGED');
 const parser=path.join(B,'../output_semantics_contract_v1/contracts.py');
 if(sha(parser)!==expected.parser_sha256)throw Error('STRICT_PARSER_CHANGED');
 if(!fixture && read(path.join(B,'CPU_RESULTS.json')).status!=='PASS')throw Error('CPU_GATE_REQUIRED');
 const schedule=read(path.join(B,'SCHEDULE.json'));
 if(schedule.length!==12||schedule.some((p,i)=>p.pair_index!==i||p.repeat!==Math.floor(i/4)+1||p.task_id!==source.tasks[i%4].id||JSON.stringify(p.harness_order)!==JSON.stringify(((Math.floor(i/4)+i%4)%2===0)?CONDITIONS:[...CONDITIONS].reverse())))throw Error('INVALID_SCHEDULE');
 const scheduleHash=sha(path.join(B,'SCHEDULE.json'));
 if(!fixture && read(path.join(B,'CPU_SCORE_RESULTS.json')).status!=='PASS')throw Error('CPU_SCORE_GATE_REQUIRED');
 const codeHashes=Object.fromEntries(['run.mjs','worker.mjs','protocol.mjs','SCHEDULE.json'].map(n=>[n,sha(path.join(B,n))]));
 const start=Date.now(),limit=fixture?30000:900000;
 write('RUN_PLAN.json',{started:new Date(start).toISOString(),max_calls:48,wall_seconds:limit/1000,call_deadline_seconds:fixture?5:195,retries:0,updates:0,local_model_loads:0,fixture,tasks:source.tasks,conditions:CONDITIONS,schedule,schedule_sha256:scheduleHash,code_sha256:codeHashes,source_sha256:hashes,parser_sha256:sha(parser),proposer:'Saved QUANTITIES_BASE selection; no new inference',protocol:'bridge1.1.0; final-message contract; unchanged strict parser and rendered prompts; max_output_tokens4096; no controllable decoding seed',API_authorization:fixture?'none needed: injected CPU transport':'existing lab GLM authorization, current user continuation;48 requests maximum'});
 const env={...process.env,NODE_EXTRA_CA_CERTS:'C:\\Users\\64313\\caddy-local-root.crt'};delete env.GLM_BRIDGE_MOCK;
 const child=spawn(process.execPath,[path.join(B,'worker.mjs'),fixture?'--fixture='+fixture:'--trace='+path.join(out,'TRANSPORT.jsonl')],{env,stdio:['pipe','pipe','pipe'],windowsHide:true});
 let id=0,count=0,status='COMPLETE',exitCode=null,exited=false,fatal=null;const pending=new Map();
 child.stderr.on('data',()=>event({type:'CHILD_STDERR_PRESENT',body_omitted:true}));
 const fail=code=>{fatal=code;for(const p of pending.values()){clearTimeout(p.timer);p.reject(Error(code));}pending.clear();};
 child.on('error',()=>fail('CHILD_PROCESS_ERROR'));
 child.on('exit',(code,signal)=>{exited=true;exitCode=code;event({type:'CHILD_EXIT',code,signal});fail('CHILD_EXIT');});
 readline.createInterface({input:child.stdout}).on('line',l=>{try{const m=JSON.parse(l),p=pending.get(m.id);if(p){clearTimeout(p.timer);pending.delete(m.id);m.error?p.reject(Error('MCP_PROTOCOL_ERROR')):p.resolve(m.result);}}catch{fail('MALFORMED_MCP_LINE');}});
 const rpc=(method,params)=>new Promise((resolve,reject)=>{if(fatal)return reject(Error(fatal));const n=++id,timer=setTimeout(()=>{pending.delete(n);reject(Error('RPC_TIMEOUT'));},5000);pending.set(n,{resolve,reject,timer});child.stdin.write(JSON.stringify({jsonrpc:'2.0',id:n,method,params})+'\n');});
 const tool=async(name,args)=>{const r=await rpc('tools/call',{name,arguments:args});if(r.isError)throw Error('MCP_TOOL_ERROR');return JSON.parse(r.content[0].text);};
 const timer=setTimeout(()=>{fail('WALL_DEADLINE');child.kill();},limit);
 async function generate(task,harness,stage,message,pair){
  if(count>=48||Date.now()-start>=limit)throw Error('BUDGET_EXHAUSTED');
  const index=count++,began=Date.now();event({type:'REQUEST',index,repeat:pair.repeat,pair_index:pair.pair_index,task_id:task.id,harness,stage,message});
  const s=await tool('glm_start',{message});event({type:'SESSION',index,session:s});let r;
  try{
   while(true){r=await tool('glm_status',{session_id:s.id});if(r.status!=='running')break;
    if(Date.now()-began>(fixture?5000:195000))throw Error('CALL_DEADLINE');
    await new Promise(x=>setTimeout(x,fixture?10:500));if(fatal)throw Error(fatal);
   }
   const row={index,repeat:pair.repeat,pair_index:pair.pair_index,task_id:task.id,harness,stage,result:r,elapsed_ms:Date.now()-began};
   fs.appendFileSync(path.join(out,'RESPONSES.jsonl'),JSON.stringify(row)+'\n');
   if(r.status!=='completed')throw Error(r.response?'RESPONSE_'+r.response.state.toUpperCase():'TRANSPORT_FAILURE');
   const text=executorFinalText(r);if(r.response.metadata.model!=='glm-5.3')throw Error('MODEL_MISMATCH');
   event({type:'CONTRACT_PASS',index,state:r.response.state,model:r.response.metadata.model});
   return text;
  }finally{if(!fatal)await tool('glm_close',{session_id:s.id});}
 }
 try{
  const init=await rpc('initialize',{});write('INITIALIZE.json',init);if(init.serverInfo.version!=='1.1.0')throw Error('OLD_BRIDGE_PROCESS');
  for(const pair of schedule){const t=source.tasks.find(t=>t.id===pair.task_id);for(const h of pair.harness_order){const draft=await generate(t,h,'draft',draftMessage(t,h),pair);await generate(t,h,'review',reviewMessage(t,draft),pair);}}
 }catch(e){status=e.message;event({type:'STOP',reason:status});}
 finally{
  clearTimeout(timer);for(const p of pending.values())clearTimeout(p.timer);pending.clear();
  const cleanupStart=Date.now();
  if(!exited){child.kill();await new Promise(resolve=>{if(exited)return resolve();const t=setTimeout(resolve,4500);child.once('exit',()=>{clearTimeout(t);resolve();});});}
  const result={status,calls:count,seconds:(Date.now()-start)/1000,API_calls:fixture?0:count,fixture,cleanup_confirmed:exited,child_exit_code:exitCode,cleanup_ms:Date.now()-cleanupStart,updates:0,local_model_loads:0,retries:0,bridge_unchanged:Object.keys(hashes).every(n=>sha(bridge+n)===hashes[n]),code_unchanged:Object.keys(codeHashes).every(n=>sha(path.join(B,n))===codeHashes[n])};
  write('RUN_STATUS.json',result);return result;
 }
}
if(process.argv[1]&&path.resolve(process.argv[1])===fileURLToPath(import.meta.url)){const r=await run(B);console.log(JSON.stringify(r));if(r.status!=='COMPLETE'||!r.cleanup_confirmed)process.exitCode=1;}
