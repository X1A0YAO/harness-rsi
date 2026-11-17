import https from 'node:https';
import fs from 'node:fs';
const url=new URL('https://139.196.237.45.nip.io:9443/v1/models');
const rows=[];
for(let i=0;i<4;i++){
 const row=await new Promise(resolve=>{
  const start=Date.now();let settled=false;
  const finish=r=>{if(!settled){settled=true;resolve({attempt:i,ms:Date.now()-start,...r});}};
  const req=https.get(url,{timeout:15000,agent:false},res=>{res.resume();res.on('end',()=>finish({status:res.statusCode}));res.on('error',e=>finish({code:e.code||'RESPONSE_ERROR'}));res.on('aborted',()=>finish({code:'RESPONSE_ABORTED'}));});
  req.on('socket',s=>{s.on('secureConnect',()=>{rowTLS=true;});});let rowTLS=false;
  req.on('error',e=>finish({code:e.code||'UNKNOWN',tlsConnected:rowTLS}));req.on('timeout',()=>req.destroy(Object.assign(new Error('timeout'),{code:'LOCAL_TIMEOUT'})));
 }); rows.push(row); console.log(JSON.stringify(row));
}
fs.writeFileSync(new URL('./network_probe.json',import.meta.url),JSON.stringify(rows,null,2));
