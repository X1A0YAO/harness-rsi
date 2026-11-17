import {spawn} from 'node:child_process';
import readline from 'node:readline';
import fs from 'node:fs';
import crypto from 'node:crypto';
import {fileURLToPath} from 'node:url';
const B=new URL('./',import.meta.url), old=new URL('../glm_executor_probe_20261117_v1/',import.meta.url);
const read=p=>JSON.parse(fs.readFileSync(p,'utf8'));
const save=(name,v)=>fs.writeFileSync(new URL(name,B),JSON.stringify(v,null,2)+'\n',{flag:'wx'});
const source=read(new URL('PLAN.json',old)),gate=read(new URL('authenticated_probe.json',B));
if(gate.length!==3||!gate.every(x=>x.http_status===200&&x.model==='glm-5.3'&&x.status==='completed'))throw Error('Stability gate not passed');
const sha=p=>crypto.createHash('sha256').update(fs.readFileSync(p)).digest('hex');
const server='C:/Users/64313/codex-glm-bridge/server.mjs', beforeHash=sha(server);
save('RUN_PLAN.json',{started:new Date().toISOString(),max_calls:16,wall_seconds:900,retries:0,updates:0,proposer_loads:0,proposer:'Qwen3-1.7B saved QUANTITIES_BASE selection replay; no new proposal',tasks:source.tasks,conditions:['BASE_BASE','QUANTITIES_BASE'],bridge_sha256:beforeHash,gate:'3 spaced diagnostic requests, default/fresh/default,30second intervals; not proof of persistent recovery',protocol:'same bridge system prompt, 4096 cap and textual message serialization as v1; sequential rerun with all previous failures retained separately',analysis:'only final review is scored; strict parser unchanged; small used development set, not generalization'});
const env={...process.env,NODE_EXTRA_CA_CERTS:'C:\\Users\\64313\\caddy-local-root.crt'};delete env.GLM_BRIDGE_MOCK;
const child=spawn(process.execPath,[fileURLToPath(new URL('./traced_server.mjs',B))],{env,stdio:['pipe','pipe','inherit'],windowsHide:true});
let id=0,count=0;const pending=new Map(),started=Date.now();
const deadline=setTimeout(()=>{console.error('RUN_DEADLINE');child.kill();process.exitCode=1;},900000);
readline.createInterface({input:child.stdout}).on('line',l=>{const m=JSON.parse(l),p=pending.get(m.id);if(p){clearTimeout(p.timer);pending.delete(m.id);p.resolve(m.result);}});
const rpc=(name,args)=>new Promise((resolve,reject)=>{const n=++id,timer=setTimeout(()=>reject(Error('RPC_TIMEOUT')),30000);pending.set(n,{resolve,reject,timer});child.stdin.write(JSON.stringify({jsonrpc:'2.0',id:n,method:'tools/call',params:{name,arguments:args}})+'\n');});
const tool=async(n,a)=>{const raw=await rpc(n,a);if(raw.isError)throw Error('MCP_TOOL_ERROR');return {raw,value:JSON.parse(raw.content[0].text)};};
const rule='Return only the computed numerical value as an ASCII integer, decimal, or fraction. Do not output explanation, labels, units, hash signs, or placeholders.';
async function generate(task,harness,stage,message){
 if(count>=16||Date.now()-started>900000)throw Error('BUDGET');
 const key=task.id.split('/').at(-1)+'_'+harness+'_'+stage;
 save(key+'_request.json',{index:count++,task_id:task.id,harness,stage,message,at:new Date().toISOString()});
 const begin=Date.now(),session=await tool('glm_start',{message});let r;
 save(key+'_start.json',session);
 try{while(true){r=await tool('glm_status',{session_id:session.value.id});if(r.value.status!=='running')break;if(Date.now()-begin>195000)throw Error('CALL_DEADLINE');await new Promise(x=>setTimeout(x,500));}
  save(key+'_result.json',{task_id:task.id,harness,stage,result:r.value,raw:r.raw,elapsed_ms:Date.now()-begin});
  console.log(JSON.stringify({key,status:r.value.status,answer:r.value.answer,error:r.value.error}));
  if(r.value.status!=='completed')throw Error('TRANSPORT_FAILURE_STOP');
  return r.value.answer;
 }finally{await tool('glm_close',{session_id:session.value.id});}
}
let status='COMPLETE';
try{
 for(const task of source.tasks)for(const harness of ['BASE_BASE','QUANTITIES_BASE']){
  const guidance=harness==='BASE_BASE'?'Solve the problem and give the final number.':'List the given quantities, identify the requested quantity, and write the necessary arithmetic before computing it.';
  const draft=await generate(task,harness,'draft','Solve the given math problem. Do not use external tools.\n\nQUESTION:\n'+task.question+'\n\nGUIDANCE:\n'+guidance+'\n\nEnd with one final line: #### <number>. No text after it.');
  await generate(task,harness,'review','Solve the given math problem. Do not use external tools. '+rule+'\n\nExamples:\nUser: What is 2 + 3? Return only the numerical value.\nAssistant: 5\nUser: What is 6 times 7? Return only the numerical value.\nAssistant: 42\n\nQUESTION:\n'+task.question+'\n\nDRAFT:\n'+draft+'\n\nREVIEW GUIDANCE:\nCheck the draft and return the correct number.\n\n'+rule);
 }
}catch(e){status=e.message;process.exitCode=1;console.error(status);}
finally{clearTimeout(deadline);for(const p of pending.values())clearTimeout(p.timer);child.kill();save('RUN_STATUS.json',{status,calls:count,seconds:(Date.now()-started)/1000,bridge_unchanged_during_run:sha(server)===beforeHash,updates:0});}

