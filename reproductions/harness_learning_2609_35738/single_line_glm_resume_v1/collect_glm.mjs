// Four independent GLM-5.3 proposals only after four complete local misses.
import {spawn} from "node:child_process";
import {createInterface} from "node:readline";
import fs from "node:fs";
import {fileURLToPath} from "node:url";
import {executorFinalText} from "../../../bottleneck_diagnostics/glm_response_contract_20261117_v1/client-contract.mjs";

const base = new URL("./", import.meta.url);
const out = new URL("glm/", base);
const prior = new URL("../single_line_probe_v1/execution/", base);
const local = JSON.parse(fs.readFileSync(new URL("LOCAL_COMPLETE.json", prior), "utf8"));
if (local.length !== 4 || local.some(row => row.passed !== false)) throw new Error("GLM trigger is closed");
fs.mkdirSync(out);
const prompt = JSON.parse(fs.readFileSync(new URL("PROMPT.json", prior), "utf8"));
const message = prompt.map(m => `[${m.role}]\n${m.content}`).join("\n\n");
const env = {...process.env, NODE_EXTRA_CA_CERTS:"C:\\Users\\64313\\caddy-local-root.crt"};
delete env.GLM_BRIDGE_MOCK;
const child = spawn(process.execPath, [
  fileURLToPath(new URL("../../../bottleneck_diagnostics/glm_executor_contract_live_20261117_v1/worker.mjs", base)),
  "--trace=" + fileURLToPath(new URL("TRANSPORT.jsonl", out))
], {env, stdio:["pipe","pipe","pipe"], windowsHide:true});
let id = 0, exited = false, attempted = 0;
const pending = new Map();
const append = (name,obj) => fs.appendFileSync(new URL(name,out), JSON.stringify(obj)+"\n");
const exit = new Promise(resolve => child.on("exit", () => {exited=true;resolve();}));
child.on("error", err => {
  for (const finish of pending.values()) finish({error:{message:err.code}});
});
child.stderr.on("data", () => append("EVENTS.jsonl",{event:"bridge_stderr_present"}));
createInterface({input:child.stdout}).on("line", line => {
  try {
    const response=JSON.parse(line);
    pending.get(response.id)?.(response);
  } catch {
    append("EVENTS.jsonl",{event:"invalid_rpc_line"});
  }
});
async function rpc(method, params) {
  const current=++id;
  const response = await new Promise((resolve,reject) => {
    const timer=setTimeout(() => {pending.delete(current);reject(Error("RPC deadline"));}, 5000);
    pending.set(current, value=> {clearTimeout(timer);pending.delete(current);resolve(value);});
    child.stdin.write(JSON.stringify({jsonrpc:"2.0",id:current,method,params})+"\n");
  });
  if (response.error) throw Error("Bridge RPC error");
  return response.result;
}
async function tool(name,args) {
  const r=await rpc("tools/call",{name,arguments:args});
  if (r.isError) throw Error("Bridge tool error");
  return JSON.parse(r.content[0].text);
}
const rows=[];
try {
  const init=await rpc("initialize",{});
  if (init.serverInfo.version!=="1.1.0") throw Error("Bridge version mismatch");
  for (let index=0;index<4;index++) {
    const start=Date.now();
    let session;
    attempted++;
    append("EVENTS.jsonl",{event:"request", index, message, started:new Date(start).toISOString()});
    try {
      session=await tool("glm_start",{message});
      let status;
      do {
        if (Date.now()-start>195000) throw Error("GLM proposal request deadline");
        status=await tool("glm_status",{session_id:session.id});
        if (status.status==="running") await new Promise(resolve=>setTimeout(resolve,750));
      } while (status.status==="running");
      append("RESPONSES.jsonl",{index, elapsed_ms:Date.now()-start, status});
      if (status.status==="completed") {
        if (status.response?.metadata?.model!=="glm-5.3") throw Error("GLM Proposer model mismatch");
        rows.push({index, reply:executorFinalText(status), status:"completed", usage:status.response.metadata.usage??null});
      } else {
        rows.push({index, reply:null, status:status.status, error:status.error??null});
        if(index===0 && !status.response && /connection failed|timed out|response aborted/i.test(status.error??"")) break;
      }
    } catch (err) {
      rows.push({index, reply:null, status:"transport_error", error:err.message});
      break;
    } finally {
      if (session) await tool("glm_close",{session_id:session.id});
    }
  }
} finally {
  child.stdin.end();
  const kill=setTimeout(()=>child.kill(),2000);
  const exitCap=setTimeout(()=>process.exit(2),8000);
  await exit;
  clearTimeout(kill);
  clearTimeout(exitCap);
  fs.writeFileSync(new URL("RESPONSES.json",out),JSON.stringify({model:"glm-5.3",attempted,rows,cleanup_confirmed:exited,provider_max_output_tokens:4096,prompt_mapping:"role labels inside one user message; native bridge system remains in place",local_admission_tokens_including_eos:768},null,2)+"\n",{flag:"wx"});
}
