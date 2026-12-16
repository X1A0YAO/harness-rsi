import asyncio,base64,hashlib,os,re,subprocess,time
from pi_rsi.config import *
from pi_rsi.pi_worker import Budget,public_events
from harbor.agents.base import BaseAgent
from harbor.agents.capabilities import AgentCapabilities
D=Path(__file__).resolve().parent
HOME=Path(os.environ["PI_TB_HOME"])
P="/tmp/pirsi-check"
TARGET="node_modules/@earendil-works/pi-agent-core/dist/agent-loop.js"

def send(payload,folder,i):
    need(payload['model']=='glm-5.4' and i<=8,"model/budget")
    save(folder/f"call{i}.json",payload)
    t=time.time()
    # The public adapter runs Node directly on the host with site-provided TLS settings.
    r=subprocess.run(["node",str(D/"gateway.mjs")], input=dump(payload).encode(),
                     capture_output=True, timeout=312)
    save(folder/f"transport{i}.json",dict(code=r.returncode,seconds=time.time()-t,err=r.stderr.decode(errors='replace')[-200:]))
    need(r.returncode==0,"gateway failure")
    (folder/f"reply{i}.sse").write_bytes(r.stdout)
    return r.stdout

def relay(cid,folder,job,instruction,stub=None):
    b=Budget(job["solver"],job["seed"],lambda obj,tm: stub(obj,tm) if stub else send(obj,folder,b.calls))
    if job["round"]==6 and job["task"]=="freecad-impeller" and job["source"].startswith("2718de5c4a682071d7f4"):
        b.limits=dict(b.limits,calls=7)
    sha=hashlib.sha256(job['files'][TARGET].encode()).hexdigest()
    def result(status,**kw):
        return dict(task=job["task"],seed=job["seed"],source=job["source"],pi_revision=job["pi_revision"],
          solver=job["solver"]["snapshot"],calls=b.calls,tokens=b.tokens,input_tokens=b.inputs,exhausted=b.exhausted,
          transcript=b.transcript,status=status,source_sha=sha,**kw)
    need(re.fullmatch("[a-f0-9]{12,64}",cid),"container id")
    pre=["docker","exec","-i",cid,P+"/node/bin/node"]
    syntax=subprocess.run(pre+["--check",P+"/pi/"+TARGET],capture_output=True)
    if syntax.returncode:
        return result("invalid_program",error=syntax.stderr.decode()[-500:],loaded=False)
    with subprocess.Popen(pre+[P+"/listen.mjs"],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=(folder/"relay.err").open("wb")) as proc:
        def write(obj):
            proc.stdin.write((dump(obj)+"\n").encode());proc.stdin.flush()
        write(instruction)
        while True:
            raw=proc.stdout.readline(32*1024*1024)
            need(raw,"guest protocol failed")
            event=json.loads(raw)
            if "req" not in event:break
            code,body=b.request(event["req"])
            save(folder/f"meter{b.calls}-{code}.json",result("pending",error=b.error)) if not (folder/f"meter{b.calls}-{code}.json").exists() else None
            if b.error:
                proc.kill()
                raise RuntimeError("solver "+b.error)
            if b.exhausted: code=400
            write(dict(code=code,body=base64.b64encode(body).decode()))
    save(folder/"pi.json",event)
    trace=public_events(event["out"])
    loaded="LOADED "+sha in event["err"] or (folder/"load.json").exists()
    ok=loaded and b.calls and (event["code"]==0 or b.exhausted)
    return result("scored" if ok else "invalid_program",loaded=loaded,
        behavior=digest([b.transcript,trace]),trace=trace,error=event['err'][-500:])

class Live(BaseAgent):
    capabilities=AgentCapabilities(skills=True)
    @staticmethod
    def name():return "pi-tb41"
    def version(self):return "1.10.0"
    async def setup(self,environment):
        self.folder=Path(os.environ["PI_JOB"])
        self.job=read(self.folder/"job.json")
        if self.skills_dir:
            need(self.job["task"]=="cumulative-layout-shift" and self.skills_dir=="/app/barber-shop-site/.agents/skills","unexpected task skills")
            r=await environment.exec("mkdir -p /tmp/pirsi-check/home/.agents/skills && cp -r /app/barber-shop-site/.agents/skills/. /tmp/pirsi-check/home/.agents/skills/",timeout_sec=40)
            need(not r.return_code,"missing declared task skills")
            save(self.folder/"skills.json",dict(path=self.skills_dir,installed=True))
        await environment.upload_file(HOME/"probe/pi-runtime.tar","/tmp/pi.tar")
        r=await environment.exec("mkdir -p "+P+" && tar --no-same-owner -xf /tmp/pi.tar -C "+P,timeout_sec=100)
        need(not r.return_code,"tar setup")
        for f in ("listen.mjs","hook.mjs"):
            await environment.upload_file(D/f,P+"/"+f)
        await environment.upload_file(self.folder/"agent-loop.js",P+"/pi/"+TARGET)
    async def run(self,instruction,environment,context):
        cid=(await environment._run_docker_compose_command(["ps","-q","main"])).stdout.strip()
        need(re.fullmatch("[a-f0-9]{12,64}",cid),"ambiguous container")
        network=subprocess.check_output(["docker","inspect","--format","{{.HostConfig.NetworkMode}}",cid],text=True).strip()
        if network!="none":
            own=network.removeprefix("container:") if network.startswith("container:") else cid
            need(re.fullmatch("[a-f0-9]{12,64}",own),"unknown network")
            nets=json.loads(subprocess.check_output(["docker","inspect","--format","{{json .NetworkSettings.Networks}}",own]))
            need(nets and all(subprocess.check_output(["docker","network","inspect","--format","{{.Internal}}",n],text=True).strip()=="true" for n in nets),"network must be internal")
        save(self.folder/"public.json",dict(text=instruction,network=network,cid=cid))
        r=await asyncio.to_thread(relay,cid,self.folder,self.job,instruction)
        save(self.folder/"agent.json",r)
