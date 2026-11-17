// Only this process's bridge child is owned. No ordinary research conversation is touched.
import {spawn} from 'node:child_process';
import readline from 'node:readline';
import fs from 'node:fs';
import {fileURLToPath} from 'node:url';
import {executorFinalText} from '../glm_response_contract_20261117_v1/client-contract.mjs';
const base=new URL('./',import.meta.url),cpuOut=process.argv.find(x=>x.startsWith('--cpu-out='))?.slice(10),fixture=process.argv.find(x=>x.startsWith('--fixture='))?.slice(10),out=cpuOut?new URL('file:///'+cpuOut.replaceAll('\\','/')+'/'):new URL('./glm_execution/',base);if(!!cpuOut!==!!fixture)throw Error('CPU_FIXTURE_SCOPE');fs.mkdirSync(out,{recursive:false});
const log=(n,v)=>fs.appendFileSync(new URL(n,out),JSON.stringify(v)+'\n');
const env={...process.env,NODE_EXTRA_CA_CERTS:'C:\\Users\\64313\\caddy-local-root.crt'};delete env.GLM_BRIDGE_MOCK;
// Reuse the already validated transport wrapper unchanged, but route trace to this run.
const child=spawn(process.execPath,fixture==='delayed'?[fileURLToPath(new URL('./cpu_delayed_bridge.mjs',base))]:[fileURLToPath(new URL('../glm_executor_contract_live_20261117_v1/worker.mjs',base)),fixture?'--fixture='+fixture:'--trace='+fileURLToPath(new URL('TRANSPORT.jsonl',out))],{env,stdio:['pipe','pipe','pipe'],windowsHide:true});
let rpcid=0,calls=0,exited=false,parentClosed=false;const pending=new Map();let fatal=null;
const emit=s=>{if(!parentClosed)process.stdout.write(s+'\n');};
const fail=code=>{fatal=code;for(const p of pending.values()){clearTimeout(p.timer);p.reject(Error(code));}pending.clear();};
process.stdin.on('end',()=>{parentClosed=true;child.kill();fail('PARENT_INPUT_CLOSED');});
child.stderr.on('data',()=>log('EVENTS.jsonl',{type:'STDERR_PRESENT',body_omitted:true}));child.on('error',()=>fail('BRIDGE_PROCESS_ERROR'));child.on('exit',()=>{exited=true;fail('BRIDGE_EXIT');});
readline.createInterface({input:child.stdout}).on('line',line=>{try{const r=JSON.parse(line),p=pending.get(r.id);if(p){pending.delete(r.id);clearTimeout(p.timer);r.error?p.reject(Error('MCP_PROTOCOL_ERROR')):p.resolve(r.result);}}catch{fail('MALFORMED_MCP_JSON');}});
const rpc=(method,params)=>new Promise((resolve,reject)=>{if(fatal)return reject(Error(fatal));const id=++rpcid,timer=setTimeout(()=>{pending.delete(id);reject(Error('MCP_TIMEOUT'));},5000);pending.set(id,{resolve,reject,timer});child.stdin.write(JSON.stringify({jsonrpc:'2.0',id,method,params})+'\n');});
const tool=async(name,args)=>{const r=await rpc('tools/call',{name,arguments:args});if(r.isError)throw Error('MCP_TOOL_ERROR');return JSON.parse(r.content[0].text);};
let initialized=false;
try{
 const init=await rpc('initialize',{});if(init.serverInfo.version!=='1.1.0')throw Error('OLD_BRIDGE_PROCESS');log('EVENTS.jsonl',{type:'INITIALIZE',value:init});initialized=true;
 for await(const line of readline.createInterface({input:process.stdin})){
  const m=JSON.parse(line);let s=null;
  if(m.cmd==='finish'){emit('@JSON@'+JSON.stringify({id:m.id,value:{calls},error:null}));break;}
  try{
   if(m.cmd!=='generate'||calls>=531||typeof m.message!=='string')throw Error('GLM_REQUEST_BUDGET_OR_SCHEMA');
   const index=calls++,began=Date.now();log('EVENTS.jsonl',{type:'REQUEST',index,at:new Date().toISOString(),message:m.message});
   s=await tool('glm_start',{message:m.message});let r;
   while(true){r=await tool('glm_status',{session_id:s.id});if(r.status!=='running')break;if(Date.now()-began>195000)throw Error('CALL_DEADLINE');await new Promise(x=>setTimeout(x,500));}
   log('RESPONSES.jsonl',{index,at:new Date().toISOString(),elapsed_ms:Date.now()-began,result:r});
   if(r.status!=='completed'){
    const isNetwork=r.response==null&&/connection failed \((ECONNRESET|ETIMEDOUT|ECONNREFUSED|EAI_AGAIN|ENETUNREACH|EHOSTUNREACH)\)|request timed out|response aborted \(ECONNRESET\)/.test(r.error??'');
    emit('@JSON@'+JSON.stringify({id:m.id,value:{index,status:r.status,network_retryable:isNetwork,result:r,elapsed_ms:Date.now()-began},error:null}));
   }else{
    const answer=executorFinalText(r);if(r.response.metadata.model!=='glm-5.3')throw Error('MODEL_MISMATCH');
    emit('@JSON@'+JSON.stringify({id:m.id,value:{index,status:'completed',answer,result:r,elapsed_ms:Date.now()-began,network_retryable:false},error:null}));
   }
  }catch(e){emit('@JSON@'+JSON.stringify({id:m.id,error:e.message,value:null}));break;}
  finally{if(s&&!fatal)await tool('glm_close',{session_id:s.id});}
 }
}finally{child.kill();for(const p of pending.values())clearTimeout(p.timer);if(!exited)await new Promise(resolve=>{const t=setTimeout(resolve,4500);child.once('exit',()=>{clearTimeout(t);resolve();});});log('EVENTS.jsonl',{type:'BRIDGE_EXIT_AUDIT',calls,initialized,cleanup_confirmed:exited,fixture:fixture??null});if(!exited)process.exitCode=1;}
