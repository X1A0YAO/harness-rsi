import fs from 'node:fs';
import tls from 'node:tls';
import https from 'node:https';
import {setTimeout as delay} from 'node:timers/promises';
const probe=process.argv[2]==='--probe';
// Public adapter. Keep the credential outside the checkout and the task container.
const endpoint = new URL(process.env.PI_RSI_CHAT_URL);
if (endpoint.protocol !== 'https:' || endpoint.username || endpoint.password ||
    endpoint.search || endpoint.hash || !endpoint.pathname.endsWith('/chat/completions')) {
  throw Error('Expected an HTTPS chat/completions endpoint');
}
const hostname = endpoint.hostname;
const port = Number(endpoint.port || 443);
const resolveApiKey = () => fs.readFileSync(process.env.PI_RSI_KEY_FILE, 'utf8').trim();
const data=probe?null:JSON.parse(fs.readFileSync(0,'utf8'));
if(!probe&&(data.model!=='glm-5.4'||!(data.max_tokens>0&&data.max_tokens<=8192)||data.tools?.some(t=>t.type!=='function')))process.exit(21);
async function handshake(){
 return new Promise((resolve,reject)=>{
   const socket=tls.connect({host:hostname,port,servername:hostname,rejectUnauthorized:true,ALPNProtocols:['http/1.1']});
   socket.setTimeout(6000,()=>socket.destroy(Object.assign(new Error('tls timeout'),{code:'ETIMEDOUT'})));
   socket.once('secureConnect',()=>{socket.setTimeout(0);resolve(socket)});
   socket.on('error',reject);
 });
}
const deadline=Date.now()+300000;let socket;
for (let i=1;i<=9&&!socket;i++){
 try{socket=await handshake()}catch(e){
   console.error("pre-HTTP",i,e.code);
   if(!['ECONNRESET','ETIMEDOUT','EPIPE','ECONNREFUSED','EAI_AGAIN'].includes(e.code))break;
   if(i<9)await delay(Math.min(12000,750*2**(i-1)));
 }
}
if(!socket||!socket.authorized){console.error("zero-http");process.exit(24)}
const agent=new https.Agent({keepAlive:false});
let sent=false;
agent.createConnection=()=>{if(sent)throw Error("single POST only");sent=true;return socket};
try{
 const payload=probe?'':JSON.stringify(data);
 const response=await new Promise((resolve,reject)=>{
  const r=https.request({hostname,port,agent,path:probe?endpoint.pathname.replace(/chat\/completions$/, 'models'):endpoint.pathname,method:probe?'GET':'POST',
  headers:{Authorization:'Bearer '+resolveApiKey(),'Content-Type':'application/json','Content-Length':Buffer.byteLength(payload)},
  signal:AbortSignal.timeout(Math.max(1,deadline-Date.now()))},resolve);
  r.on('error',reject);r.end(payload)
 });
 if(response.statusCode!==200){console.error('http',response.statusCode);process.exit(22)}
 const parts=[];for await(const p of response)parts.push(p);
 if(probe){console.log('GET models',response.statusCode,Buffer.concat(parts).toString().includes('glm-5.4'))}
 else process.stdout.write(Buffer.concat(parts));
}catch(e){console.error('after handshake',e.code||e.name);process.exit(23)}
finally{agent.destroy()}
