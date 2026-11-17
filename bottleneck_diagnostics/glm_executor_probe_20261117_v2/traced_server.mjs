import https from 'node:https';
import fs from 'node:fs';
import {startServer} from 'file:///C:/Users/64313/codex-glm-bridge/server.mjs';
let counter=0;
const log=r=>fs.appendFileSync(new URL('./transport_trace.jsonl',import.meta.url),JSON.stringify(r)+'\n');
const transport={request(url,options,callback){
 const index=counter++,start=Date.now();let logged=false;
 const meta={index,started:new Date().toISOString()};
 const done=r=>{if(!logged){logged=true;log({...meta,ms:Date.now()-start,...r});}};
 const req=https.request(url,options,res=>{
  let body='';res.setEncoding('utf8');
  res.on('data',c=>{body+=c;});
  res.on('end',()=>{try{const j=JSON.parse(body);done({http_status:res.statusCode,model:j.model,status:j.status,usage:j.usage,response_id:j.id,output:j.output,output_text:j.output_text});}catch{done({http_status:res.statusCode,error_code:'INVALID_JSON'});}});
  res.on('aborted',()=>done({error_code:'RESPONSE_ABORTED'}));
  res.on('error',e=>done({error_code:e.code||'RESPONSE_ERROR'}));
  callback(res);
 });
 req.on('socket',s=>{meta.reused_socket=!!req.reusedSocket;meta.tls_authorized=!!s.authorized;s.on('secureConnect',()=>{meta.tls_authorized=s.authorized;});});
 req.on('error',e=>done({error_code:e.code||'REQUEST_ERROR'}));return req;
}};
startServer({transport});

