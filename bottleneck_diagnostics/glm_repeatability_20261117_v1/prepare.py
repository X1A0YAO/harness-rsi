"""Prepare a new bounded worker from prior CPU/live-validated sources; never edit history."""
import hashlib,json
from pathlib import Path
B=Path(__file__).resolve().parent;OLD=B.parent/'glm_executor_contract_live_20261117_v1'
def write(name,text):
    with (B/name).open('x',encoding='utf8',newline='\n') as f:f.write(text)
def replace(text,old,new):
    assert text.count(old)==1,old
    return text.replace(old,new)
def main():
    plan=json.loads((OLD/'RUN_PLAN.json').read_text());schedule=[]
    for rep in range(3):
        for ti,t in enumerate(plan['tasks']):
            hs=plan['conditions'] if (rep+ti)%2==0 else list(reversed(plan['conditions']))
            schedule.append({'pair_index':len(schedule),'repeat':rep+1,'task_id':t['id'],'harness_order':hs})
    write('SCHEDULE.json',json.dumps(schedule,indent=2)+'\n')
    for n in ('worker.mjs','protocol.mjs'):
        write(n,(OLD/n).read_text())
    text=(OLD/'run.mjs').read_text()
    text=replace(text," const start=Date.now(),limit=fixture?30000:900000;"," const schedule=read(path.join(B,'SCHEDULE.json'));\n if(schedule.length!==12||schedule.some((p,i)=>p.pair_index!==i||p.repeat!==Math.floor(i/4)+1||p.task_id!==source.tasks[i%4].id||JSON.stringify(p.harness_order)!==JSON.stringify(((Math.floor(i/4)+i%4)%2===0)?CONDITIONS:[...CONDITIONS].reverse())))throw Error('INVALID_SCHEDULE');\n const scheduleHash=sha(path.join(B,'SCHEDULE.json'));\n if(!fixture && read(path.join(B,'CPU_SCORE_RESULTS.json')).status!=='PASS')throw Error('CPU_SCORE_GATE_REQUIRED');\n const codeHashes=Object.fromEntries(['run.mjs','worker.mjs','protocol.mjs','SCHEDULE.json'].map(n=>[n,sha(path.join(B,n))]));\n const start=Date.now(),limit=fixture?30000:900000;")
    text=text.replace('max_calls:16','max_calls:48').replace('count>=16','count>=48').replace(';16 requests maximum',';48 requests maximum')
    text=replace(text,"fixture,tasks:source.tasks,conditions:CONDITIONS,source_sha256:hashes","fixture,tasks:source.tasks,conditions:CONDITIONS,schedule,schedule_sha256:scheduleHash,code_sha256:codeHashes,source_sha256:hashes")
    text=replace(text,'async function generate(task,harness,stage,message){','async function generate(task,harness,stage,message,pair){')
    text=replace(text,"type:'REQUEST',index,task_id:task.id,harness,stage,message","type:'REQUEST',index,repeat:pair.repeat,pair_index:pair.pair_index,task_id:task.id,harness,stage,message")
    text=replace(text,'const row={index,task_id:task.id,harness,stage,result:r,elapsed_ms:Date.now()-began};','const row={index,repeat:pair.repeat,pair_index:pair.pair_index,task_id:task.id,harness,stage,result:r,elapsed_ms:Date.now()-began};')
    text=replace(text,"  for(const t of source.tasks)for(const h of CONDITIONS){const draft=await generate(t,h,'draft',draftMessage(t,h));await generate(t,h,'review',reviewMessage(t,draft));}","  for(const pair of schedule){const t=source.tasks.find(t=>t.id===pair.task_id);for(const h of pair.harness_order){const draft=await generate(t,h,'draft',draftMessage(t,h),pair);await generate(t,h,'review',reviewMessage(t,draft),pair);}}")
    text=replace(text,'bridge_unchanged:Object.keys(hashes).every(n=>sha(bridge+n)===hashes[n])','bridge_unchanged:Object.keys(hashes).every(n=>sha(bridge+n)===hashes[n]),code_unchanged:Object.keys(codeHashes).every(n=>sha(path.join(B,n))===codeHashes[n])')
    write('run.mjs',text)
    test=(OLD/'test_cpu.mjs').read_text().replace('fixtures of','fixtures of')
    test=replace(test,"const records=[];","const schedule=read(path.join(B,'SCHEDULE.json'));assert.equal(schedule.length,12);assert.equal(schedule.filter(p=>p.harness_order[0]==='BASE_BASE').length,6);\nconst records=[];")
    test=test.replace('?16:1','?48:1')
    test=replace(test,'assert.ok(r.cleanup_confirmed&&r.bridge_unchanged);','assert.ok(r.cleanup_confirmed&&r.bridge_unchanged&&r.code_unchanged);')
    test=replace(test," if(fixture==='success'){"," assert.deepEqual(responses.filter(x=>x.stage==='review').map(x=>[x.repeat,x.task_id,x.harness]),['success','wrong_format'].includes(fixture)?schedule.flatMap(p=>p.harness_order.map(h=>[p.repeat,p.task_id,h])):[]);\n if(fixture==='success'){")
    write('test_cpu.mjs',test)
    write('PREPARATION.json',json.dumps({'source_directory':OLD.name,'source_sha256':{n:hashlib.sha256((OLD/n).read_bytes()).hexdigest() for n in ('run.mjs','worker.mjs','protocol.mjs','test_cpu.mjs')},'schedule_sha256':hashlib.sha256((B/'SCHEDULE.json').read_bytes()).hexdigest(),'max_API_requests':48,'max_pipelines':24,'repeats':3,'all_old_files_preserved':True},indent=2)+'\n')
    print('Prepared new directory; sealed12 balanced pairs;48 request ceiling; no model/API')
if __name__=='__main__':main()
