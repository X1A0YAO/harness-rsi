"""Actual process cancellation and CPU optimizer/RNG serialization, no GPU/model/API."""
import ast,json,os,sys,time
os.environ['CUDA_VISIBLE_DEVICES']=''
from fm_common import B,save,read
from bounded_rpc import RPC
def main():
    checks=[]
    def check(n,v):
        if not v:raise AssertionError(n)
        checks.append(n)
    out=B/'cpu_bounded_hang';out.mkdir()
    p=RPC([sys.executable,'-u','-c','import signal,time;signal.signal(signal.SIGTERM,signal.SIG_IGN);time.sleep(600)'],out,'qwen')
    time.sleep(.1);p.cleanup_deadline=time.monotonic()+.8;began=time.monotonic();r=p.close();check('hung_owned_process_deadline_cleanup',r['cleanup_confirmed'] and time.monotonic()-began<1.5)
    win='D:\\Proj\\harness-rsi\\bottleneck_diagnostics\\'+B.name
    for fixture in ('success','delayed'):
        out=B/('cpu_bounded_'+fixture);out.mkdir();r=RPC(['/mnt/c/Program Files/nodejs/node.exe',win+'\\glm_rpc.mjs','--cpu-out='+win+'\\cpu_bounded_node_'+fixture,'--fixture='+fixture],out,'glm')
        if fixture=='success':
            v=r.call('generate',{'message':'CPU bounded contract check'},timeout=15);check('bounded_RPC_completed_final_only',v['answer']=='45');r.call('finish',timeout=5)
        else:
            # Send one pending fake request then close EOF; do not wait for 5second reply.
            r.proc.stdin.write((json.dumps({'id':1,'cmd':'generate','message':'CPU delayed cancellation'})+'\n').encode());r.proc.stdin.flush();time.sleep(.3)
        r.cleanup_deadline=time.monotonic()+3;result=r.close();check('Node_EOF_cleanup_'+fixture,result['cleanup_confirmed'] and result['cleanup_seconds']<3.5)
        records=[json.loads(x) for x in (B/('cpu_bounded_node_'+fixture)/'EVENTS.jsonl').read_text().splitlines()];check('internal_bridge_exit_audit_'+fixture,records[-1]['cleanup_confirmed'])
    import torch
    check('CPU_no_CUDA',not torch.cuda.is_initialized())
    param=torch.nn.Parameter(torch.tensor([1.,-1.]));optimizer=torch.optim.AdamW([param],lr=1e-5,weight_decay=0.,foreach=False,fused=False)
    param.square().sum().backward();optimizer.step();optimizer.zero_grad(set_to_none=True)
    state={'weights':[param.detach().clone()],'optimizer':optimizer.state_dict(),'torch_rng':torch.get_rng_state()};path=B/'cpu_optimizer_state.pt';torch.save(state,path);loaded=torch.load(path,map_location='cpu',weights_only=True)
    check('CPU_full_optimizer_and_RNG_roundtrip',torch.equal(loaded['weights'][0],param.detach()) and torch.equal(loaded['torch_rng'],state['torch_rng']) and int(loaded['optimizer']['state'][0]['step'])==1)
    for p in B.glob('*.py'):ast.parse(p.read_text(),filename=str(p))
    save(B/'CPU_CLEANUP_RESULTS.json',{'status':'PASS_BOUNDED_CLEANUP_AND_STATE_CPU','checks':checks,'real_GPU_loads':0,'real_API_calls':0,'test_only_CPU_optimizer_steps':1})
    print(json.dumps({'status':'PASS_BOUNDED_CLEANUP_AND_STATE_CPU','checks':len(checks),'GPU':0,'API':0}))
if __name__=='__main__':main()
