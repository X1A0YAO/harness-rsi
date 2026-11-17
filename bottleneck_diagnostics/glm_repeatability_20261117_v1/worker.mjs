import https from 'node:https';
import fs from 'node:fs';
import {EventEmitter} from 'node:events';
import {startServer} from 'file:///C:/Users/64313/codex-glm-bridge/server.mjs';
const fixture=process.argv.find(x=>x.startsWith('--fixture='))?.split('=')[1];
const trace=process.argv.find(x=>x.startsWith('--trace='))?.slice(8);
let counter=0;
if(fixture){
 if(!['success','incomplete','network','wrong_format'].includes(fixture))throw Error('UNKNOWN_FIXTURE');
 const transport={request(url,options,cb){const req=new EventEmitter();req.end=data=>{
  const body=JSON.parse(data);if(body.max_output_tokens!==4096)throw Error('BUDGET_CHANGED');
  const index=counter++;setImmediate(()=>{
   if(fixture==='network'){req.emit('error',Object.assign(Error('FAKE_SECRET'),{code:'ECONNRESET'}));return;}
   const res=new EventEmitter();res.statusCode=200;cb(res);
   const text=fixture==='wrong_format'?'Answer: 45':'45';
   const j={id:'CPU-'+index,status:fixture==='incomplete'?'incomplete':'completed',model:'glm-5.3',usage:{input_tokens:10,output_tokens:5,total_tokens:15},output:[{type:'reasoning',content:[{type:'output_text',text:'CPU_REASONING_MUST_STAY_SEPARATE'}]},{type:'message',role:'assistant',status:'completed',content:[{type:'output_text',text}]}],output_text:'MIXED_REASONING '+text};
   res.emit('data',JSON.stringify(j));res.emit('end');
  });};return req;}};
 startServer({transport,getKey:()=> 'FAKE_CPU_KEY'});
}else{
 if(!trace)throw Error('TRACE_REQUIRED');
 const transport={request(url,options,cb){
  const index=counter++,began=Date.now();let logged=false;const meta={index,started:new Date().toISOString()};
  const done=row=>{if(!logged){logged=true;fs.appendFileSync(trace,JSON.stringify({...meta,elapsed_ms:Date.now()-began,...row})+'\n');}};
  const req=https.request(url,options,res=>{
   let body='';res.setEncoding('utf8');res.on('data',c=>{body+=c;});
   res.on('end',()=>{try{const j=JSON.parse(body);done({http_status:res.statusCode,model:j.model,status:j.status,usage:j.usage,response_id:j.id});}catch{done({http_status:res.statusCode,error_code:'INVALID_JSON'});}});
   res.on('aborted',()=>done({error_code:'RESPONSE_ABORTED'}));res.on('error',e=>done({error_code:e.code||'RESPONSE_ERROR'}));cb(res);
  });
  req.on('socket',s=>{meta.reused_socket=!!req.reusedSocket;meta.tls_authorized=!!s.authorized;s.on('secureConnect',()=>{meta.tls_authorized=s.authorized;});});
  req.on('error',e=>done({error_code:e.code||'REQUEST_ERROR'}));return req;
 }};
 // Existing credential resolver runs only inside the bridge. Never log headers, key or request URL.
 startServer({transport});
}
