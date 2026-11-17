import {spawn} from 'node:child_process';
import readline from 'node:readline';
import fs from 'node:fs';
import assert from 'node:assert/strict';
const B=new URL('./',import.meta.url);
const code=`import {startServer} from 'file:///C:/Users/64313/codex-glm-bridge/server.mjs';import {EventEmitter} from 'node:events';
const message=text=>({type:'message',role:'assistant',status:'completed',content:[{type:'output_text',text}]});
const transport={request(url,options,cb){const req=new EventEmitter();req.end=data=>{const body=JSON.parse(data),mode=body.input.at(-1).content;setImmediate(()=>{
 if(mode==='request_error'){req.emit('error',Object.assign(Error('FAKE_SECRET'),{code:'ECONNRESET'}));return;}
 const res=new EventEmitter();res.statusCode=mode==='http_error'?401:200;cb(res);
 if(mode==='abort'){res.emit('aborted');return;}if(mode==='response_error'){res.emit('error',Object.assign(Error('FAKE_SECRET'),{code:'ECONNRESET'}));return;}
 let j={id:'saved-fixture',status:'completed',model:'glm-5.3',usage:{total_tokens:12},output:[{type:'reasoning',content:[{type:'output_text',text:'Reasoning MUST_NOT_ENTER_HISTORY'}]},message('45')],output_text:'Reasoning MIXED 45'};
 if(mode==='continue'){j.output=[message(body.input.some(x=>x.role==='assistant'&&x.content==='45')&&!JSON.stringify(body.input).includes('MUST_NOT_ENTER_HISTORY')?'history_ok':'history_bad')];}
 if(mode==='incomplete')j.status='incomplete';if(mode==='missing')j.output=[];
 if(mode==='refusal')j.output=[{...message(''),content:[{type:'refusal',refusal:'declined'}]}];
 if(mode==='http_error')j={error:{message:'FAKE_SECRET'}};
 res.emit('data',JSON.stringify(j));res.emit('end');});};return req;}};startServer({getKey:()=> 'FAKE_TEST_KEY',transport});`;
const env={...process.env};delete env.GLM_BRIDGE_MOCK;
const child=spawn(process.execPath,['--input-type=module','-e',code],{env,stdio:['pipe','pipe','inherit'],windowsHide:true});
let id=0;const pending=new Map();readline.createInterface({input:child.stdout}).on('line',l=>{const r=JSON.parse(l),p=pending.get(r.id);if(p){clearTimeout(p.timer);pending.delete(r.id);p.resolve(r.result);}});
const rpc=(method,params)=>new Promise((resolve,reject)=>{const n=++id,timer=setTimeout(()=>reject(Error('CPU_RPC_TIMEOUT')),3000);pending.set(n,{resolve,timer});child.stdin.write(JSON.stringify({jsonrpc:'2.0',id:n,method,params})+'\n');});
const call=async(name,args)=>{const raw=await rpc('tools/call',{name,arguments:args});assert.ok(!raw.isError);return JSON.parse(raw.content[0].text);};
async function poll(s){for(let i=0;i<100;i++){const r=await call('glm_status',{session_id:s.id});if(r.status!=='running')return r;await new Promise(r=>setTimeout(r,10));}throw Error('CPU_POLL_TIMEOUT');}
const records=[];
try{
 assert.equal((await rpc('initialize',{})).serverInfo.version,'1.1.0');
 const s=await call('glm_start',{message:'success'}),r=await poll(s);assert.equal(r.answer,'45');assert.equal(r.response.reasoning.length,1);assert.equal(r.response.metadata.usage.total_tokens,12);assert.equal(r.response.contract_version,'glm-responses-final-message-v1');records.push({case:'success',status:r.status,answer:r.answer,metadata_preserved:true});
 await call('glm_reply',{session_id:s.id,message:'continue'});assert.equal((await poll(s)).answer,'history_ok');records.push({case:'multi_turn_final_only_history',status:'PASS'});await call('glm_close',{session_id:s.id});
 for(const mode of ['incomplete','missing','refusal','request_error','http_error','abort','response_error']){
  const s=await call('glm_start',{message:mode}),r=await poll(s);assert.equal(r.status,'failed');assert.equal(r.answer,null);assert.ok(!JSON.stringify(r).includes('FAKE_SECRET'));records.push({case:mode,status:r.status,error:r.error,response_state:r.response?.state});await call('glm_close',{session_id:s.id});
 }
 fs.writeFileSync(new URL('CPU_MCP_RESULTS.json',B),JSON.stringify({status:'PASS_MCP_RESPONSE_AND_SESSION_CPU',records,real_API_calls:0},null,2),{flag:'wx'});console.log('PASS9 MCP cases, final-only history, failure states, metadata, error sanitization;0 API');
}finally{for(const p of pending.values())clearTimeout(p.timer);child.kill();}
