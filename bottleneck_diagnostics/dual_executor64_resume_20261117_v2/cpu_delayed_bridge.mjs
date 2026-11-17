// Explicit CPU transport fixture only; no real credential resolver invocation or network.
import {EventEmitter} from 'node:events';
import {startServer} from 'file:///C:/Users/64313/codex-glm-bridge/server.mjs';
const transport={request(url,options,callback){const req=new EventEmitter();req.end=()=>setTimeout(()=>{const res=new EventEmitter();res.statusCode=200;callback(res);res.emit('data',JSON.stringify({status:'completed',model:'glm-5.3',output:[{type:'message',role:'assistant',status:'completed',content:[{type:'output_text',text:'45'}]}]}));res.emit('end');},5000);return req;}};
startServer({getKey:()=> 'FAKE_CPU_ONLY_KEY',transport});
