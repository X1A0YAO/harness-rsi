/** One request per sealed slot on the configured Windows GLM Responses endpoint. */
import fs from "node:fs";
import https from "node:https";
import {createHash} from "node:crypto";
import {fileURLToPath, pathToFileURL} from "node:url";
import path from "node:path";

const here = path.dirname(fileURLToPath(import.meta.url));
const bridge = process.env.GLM_EXISTING_BRIDGE_DIR || "C:/Users/64313/codex-glm-bridge";
const server = path.join(bridge,"server.mjs");
const model = "glm-5.3";
const cap = 1536;
const budget = 4;
const hash = x => createHash("sha256").update(x).digest("hex");
const save = (name,obj) => fs.writeFileSync(path.join(here,name),JSON.stringify(obj,null,2)+"\n",{flag:"wx"});
const log = (name,obj) => fs.appendFileSync(path.join(here,name),JSON.stringify(obj)+"\n");
const read = name => JSON.parse(fs.readFileSync(path.join(here,name),"utf8"));

function wire(slot) {
  if (slot.messages?.length !== 2 || slot.messages[0]?.role !== "system" ||
      slot.messages[1]?.role !== "user" || slot.messages.some(x => Object.keys(x).length !== 2 ||
        typeof x.content !== "string" || !x.content)) throw Error("FROZEN_PROMPT_SCHEMA");
  return {model,input:slot.messages,max_output_tokens:cap,temperature:.6,top_p:.95,stream:false};
}

// Ignore top-level output_text and reasoning. Keep an admissible length-capped assistant prefix.
function classify(doc, completed) {
  if (!doc || typeof doc !== "object" || Array.isArray(doc)) return {status:"invalid_response"};
  if (doc.model !== model) return {status:"model_mismatch"};
  const out = doc.usage?.output_tokens;
  if (Number.isInteger(out) && out > cap) return {status:"provider_token_cap_exceeded"};
  const result = completed(doc);
  if (result.state === "completed") return {status:"completed",text:result.answer,truncated:false};
  const length = doc.incomplete_details?.reason ?? doc.finish_reason;
  const messages = Array.isArray(doc.output) ? doc.output.filter(x=>x?.type==="message") : [];
  const capped = ["max_output_tokens","max_tokens","length"].includes(length) ||
    (doc.status === "incomplete" && Number.isInteger(out) && out === cap && length == null);
  if (!doc.error && capped &&
      messages.length===1 && doc.output.every(x=>["message","reasoning"].includes(x?.type))) {
    const m=messages[0];
    if (m.role==="assistant" && [null,undefined,"final","final_answer"].includes(m.phase) &&
        Array.isArray(m.content) && m.content.length &&
        m.content.every(x=>x?.type==="output_text" && typeof x.text==="string")) {
      const text=m.content.map(x=>x.text).join("");
      if (text.trim()) return {status:"capped_with_text",text,truncated:true};
    }
  }
  return {status:result.state==="incomplete"?"capped_or_incomplete_without_text":"invalid_response",
          contract_error:result.error_code};
}

function extractLive(doc, parse) {
  const classified=classify(doc,parse);
  // Keep the provider payload fields required for an offline contract replay. Never log headers
  // or unsuccessful HTTP bodies, whose contents may echo deployment credentials.
  const envelope=Object.fromEntries(["id","model","status","usage","incomplete_details","finish_reason",
       "output","output_text"].filter(k=>Object.hasOwn(doc??{},k)).map(k=>[k,doc[k]]));
  if (doc?.error) envelope.error={present:true};
  return {...classified,usage:doc?.usage??null,provider_envelope:envelope};
}

async function request(url, body, auth, parse) {
  return await new Promise(resolve=>{
    let timer, done=false, tls=false;
    const finish = result => {
      if (done) return;
      done=true;
      clearTimeout(timer);
      resolve({...result,tls_authorized:tls});
    };
    const req=https.request(url,{method:"POST",agent:false,headers:{
      Authorization:"Bearer "+auth,"Content-Type":"application/json","Content-Length":Buffer.byteLength(body)
    }},res=>{
      tls=!!res.socket?.authorized;
      let payload="";
      res.setEncoding("utf8");
      res.on("data",chunk=>{
        if (res.statusCode<200 || res.statusCode>=300) return;
        payload+=chunk;
        if(payload.length>2_000_000) req.destroy(Object.assign(Error(),{code:"RESPONSE_TOO_LARGE"}));
      });
      res.on("aborted",()=>finish({status:"transport_error",error_code:"RESPONSE_ABORTED",http_status:res.statusCode}));
      res.on("error",()=>finish({status:"transport_error",error_code:"RESPONSE_ERROR",http_status:res.statusCode}));
      res.on("end",()=>{
        const http_status=res.statusCode;
        if (http_status<200 || http_status>=300) return finish({status:"http_error",http_status});
        try { finish({http_status,...extractLive(JSON.parse(payload),parse)}); }
        catch { finish({status:"invalid_response",http_status,contract_error:"RESPONSE_JSON_OR_SCHEMA"}); }
      });
    });
    const safeCode=x=>typeof x==="string" && /^[A-Z0-9_]{1,64}$/.test(x)?x:"REQUEST_ERROR";
    req.on("error",e=>finish({status:"transport_error",error_code:safeCode(e.code)}));
    timer=setTimeout(()=>req.destroy(Object.assign(Error(),{code:"DEADLINE_150S"})),150000);
    req.end(body);
  });
}

async function main() {
  const uri = file => pathToFileURL(path.join(bridge,file)).href;
  const {extractResponse}=await import(uri("responses-contract.mjs"));
  const spec=read("teacher/RESULTS.json");
  const lock=read("FROZEN.json");
  const exit=read("TEACHER_EXIT.json");
  const slotsFile=fs.readFileSync(path.join(here,"REQUESTS.json"));
  if(lock.status!=="PASS" || lock.glm_requests!==budget || lock.glm_output_tokens_per_call!==cap ||
    exit.exit_code!==0 || !exit.model_process_exited || hash(slotsFile)!==spec.requests_sha256)
    throw Error("STALE_CPU_GATE");
  const slots=JSON.parse(slotsFile);
  if(slots.length!==budget || new Set(slots.map(x=>x.key)).size!==budget) throw Error("INVALID_SLOT_ROSTER");
  for(const slot of slots) wire(slot);
  if(process.argv.includes("--mock")) {
    const mock={model,status:"completed",usage:{output_tokens:5},output:[
      {type:"reasoning",content:[{text:"reasoning never submitted as patch"}]},
      {type:"message",role:"assistant",status:"completed",content:[{type:"output_text",text:"final only"}]}
    ],output_text:"untrusted fallback"};
    if(classify(mock,extractResponse).text!=="final only" ||
       classify({...mock,status:"incomplete",incomplete_details:{reason:"max_output_tokens"}},extractResponse).status!=="capped_with_text" ||
       classify({...mock,usage:{output_tokens:cap+1}},extractResponse).status!=="provider_token_cap_exceeded" ||
       classify({...mock,usage:{output_tokens:cap},status:"incomplete"},extractResponse).status!=="capped_with_text" ||
       classify({...mock,status:"incomplete",incomplete_details:{reason:"max_output_tokens"},output:[]},extractResponse)
          .status!=="capped_or_incomplete_without_text" ||
       classify({...mock,model:"wrong"},extractResponse).status!=="model_mismatch" ||
       slots.some(x=>JSON.stringify(wire(x).input)!==JSON.stringify(x.messages))) throw Error("MOCK_CONTROL_FAILED");
    save("WIRE_CPU_CHECKS.json",{status:"PASS",slots:budget,model_requests:0,wire_cap:cap});
    return;
  }
  if(read("WIRE_CPU_CHECKS.json").status!=="PASS") throw Error("WIRE_MOCK_REQUIRED");
  const saved=fs.readFileSync(server,"utf8").match(/^const base=process\.env\.GLM_BASE_URL\s*\|\|\s*'([^']+)';/m);
  if(!saved) throw Error("CONFIGURED_GATEWAY_CONTRACT_CHANGED");
  const url=new URL((process.env.GLM_BASE_URL || saved[1]).replace(/\/$/,"")+"/responses");
  if(url.protocol!=="https:" || url.username || url.password) throw Error("HTTPS_GATEWAY_REQUIRED");
  const {resolveApiKey}=await import(uri("auth.mjs"));
  let auth;
  try { auth=resolveApiKey(); } catch { throw Error("CONFIGURED_CREDENTIAL_UNAVAILABLE"); }
  if(typeof auth!=="string" || !auth) throw Error("CONFIGURED_CREDENTIAL_UNAVAILABLE");
  // A latch prevents accidental re-submission, including after interruption.
  save("GLM_STARTED.json",{slots:budget,model,cap,utc:new Date().toISOString()});
  const rows=[];
  for(const slot of slots) {
    const body=JSON.stringify(wire(slot));
    const sent=Date.now();
    log("WIRE.jsonl",{key:slot.key,sha256:hash(body),outbound:JSON.parse(body),started_utc:new Date(sent).toISOString()});
    const result=await request(url,body,auth,extractResponse);
    rows.push({key:slot.key,...result,elapsed_ms:Date.now()-sent});
    log("GLM_RESPONSES.jsonl",rows.at(-1));
    process.stdout.write(slot.key+" "+result.status+" "+(result.http_status??result.error_code??"")+"\n");
  }
  save("GLM_RESPONSES.json",{model,requested:budget,usage_tokenizer:"provider GLM tokenizer, exact revision undisclosed",
    reasoning_budget_included_in_provider_output_tokens:true,random_seed_sent:false,slots:rows});
}

main().catch(err=>{ console.error(err?.message?.match(/^[A-Z0-9_]+$/)?.[0] || "COLLECTOR_FAILURE");process.exitCode=1; });
