import fs from 'node:fs';
import tls from 'node:tls';
import https from 'node:https';
import {setTimeout as pause} from 'node:timers/promises';
import readline from 'node:readline'
// Public adapter. Keep the credential outside the checkout and the task container.
const endpoint = new URL(process.env.PI_RSI_CHAT_URL);
if (endpoint.protocol !== 'https:' || endpoint.username || endpoint.password ||
    endpoint.search || endpoint.hash || !endpoint.pathname.endsWith('/chat/completions')) {
  throw Error('Expected an HTTPS chat/completions endpoint');
}
const hostname = endpoint.hostname;
const port = Number(endpoint.port || 443);
const resolveApiKey = () => fs.readFileSync(process.env.PI_RSI_KEY_FILE, 'utf8').trim();

const agent=new https.Agent({keepAlive:true,maxSockets:1,maxFreeSockets:1,maxCachedSessions:0})
let log
function connect(){
 return new Promise((resolve,reject)=>{
   const start=Date.now(), rec={start};log.tls.push(rec)
   const s=tls.connect({host:hostname,port,servername:hostname,rejectUnauthorized:true,family:4,minVersion:'TLSv1.3',ecdhCurve:'auto',ALPNProtocols:['http/1.1']})
   s.setTimeout(9000,()=>s.destroy(Object.assign(new Error(),{code:'ETIMEDOUT'})))
   s.on('connect',()=>rec.tcp=Date.now()-start)
   s.once('secureConnect',()=>{s.setTimeout(0);rec.ms=Date.now()-start;rec.authorized=s.authorized;rec.protocol=s.getProtocol();if(s.authorized)resolve(s);else {s.destroy();reject(new Error('unauthorized'))}})
   s.once('error',e=>{if(!rec.authorized){rec.error=e.code;rec.ms=Date.now()-start}reject(e)})
 })
}
async function preconnect(){
 for(let i=0;i<6;i++){
  try{return await connect()}catch(e){
   if(i==5||!['ECONNRESET','ETIMEDOUT','EPIPE','EAI_AGAIN'].includes(e.code))throw e
   await pause(800*2**i)
  }
 }
}
// Hand off an authenticated socket once only. Never retry a POST.
agent.createConnection=(_opts,cb)=>{preconnect().then(s=>cb(null,s),e=>cb(e))}
async function send(d){
 if(d.model!=='glm-5.4'||!(d.max_tokens>0&&d.max_tokens<=8192)||d.tools?.some(t=>t.type!=='function')||!d.stream)throw Error()
 const payload=JSON.stringify(d)
 const res=await new Promise((ok,fail)=>{
  const r=https.request({hostname,port,agent,path:endpoint.pathname,method:'POST',headers:{Authorization:'Bearer '+resolveApiKey(),'Content-Type':'application/json','Content-Length':Buffer.byteLength(payload)},signal:AbortSignal.timeout(300000)},ok)
  r.on('socket',s=>{log.attached=true;log.reuse=r.reusedSocket;log.authorized=s.authorized;if(!s.authorized)r.destroy(Error('unverified'))})
  r.once('finish',()=>log.sent=Date.now()-log.start)
  r.once('error',fail);r.end(payload)
 })
 log.http=res.statusCode;log.headers=Date.now()-log.start
 const parts=[];for await(const part of res){parts.push(part);log.bytes+=part.length}
 if(log.http!==200||!res.complete)throw Object.assign(Error(),{code:'HTTP_OR_EOF'})
 return Buffer.concat(parts).toString('base64')
}
for await(const line of readline.createInterface({input:process.stdin,crlfDelay:Infinity})){
 log={start:Date.now(),attached:false,tls:[],bytes:0}
 let body=''
 try{body=await send(JSON.parse(line))}catch(e){log.error=e.code||e.name}
 log.ms=Date.now()-log.start
 process.stdout.write(JSON.stringify({log,body})+'\n')
 if(log.error)break
}
agent.destroy()
