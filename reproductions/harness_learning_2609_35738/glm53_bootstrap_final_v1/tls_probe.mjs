/** Diagnose connectivity without sending an HTTP request or resolving a credential. */
import fs from "node:fs";
import tls from "node:tls";
import {fileURLToPath} from "node:url";
import path from "node:path";

const dir=process.env.GLM_EXISTING_BRIDGE_DIR || "C:/Users/64313/codex-glm-bridge";
const src=fs.readFileSync(path.join(dir,"server.mjs"),"utf8");
const fallback=src.match(/^const base=process\.env\.GLM_BASE_URL\s*\|\|\s*'([^']+)';/m);
const url=new URL(process.env.GLM_BASE_URL || fallback[1]);
if(url.protocol!=="https:") throw Error("HTTPS_REQUIRED");
const start=Date.now();
const outcome=await new Promise(resolve=>{
  const s=tls.connect({host:url.hostname,servername:url.hostname,port:Number(url.port||443)});
  const done=(result)=>{ resolve(result);s.destroy(); };
  s.setTimeout(10000,()=>done({status:"timeout"}));
  s.on("error",err=>done({status:"error",code:/^[A-Z0-9_]{1,64}$/.test(err.code||"")?err.code:"TLS_ERROR"}));
  s.on("secureConnect",()=>done({status:"connected",authorized:s.authorized}));
});
const output={...outcome,milliseconds:Date.now()-start,http_requests:0,model_requests:0};
const name=process.argv[2]||"TLS_PROBE.json";
if(!/^TLS_PROBE(?:_\d+)?\.json$/.test(name)) throw Error("INVALID_PROBE_FILENAME");
fs.writeFileSync(fileURLToPath(new URL(name,import.meta.url)),JSON.stringify(output,null,2)+"\n",{flag:"wx"});
console.log(JSON.stringify(output));
