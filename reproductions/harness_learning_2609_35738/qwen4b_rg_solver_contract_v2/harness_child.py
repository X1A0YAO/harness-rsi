"""CPU-only code executor. Its input contains source/question, never grade entries."""
import asyncio,contextlib,json,os,resource,signal,socket,sys,tempfile,traceback,types

def emit(x):
    sys.__stdout__.write('@RPC@'+json.dumps(x,ensure_ascii=False,allow_nan=False)+'\n');sys.__stdout__.flush()

def main():
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='':raise RuntimeError('Child GPU exposure')
    request=json.loads(sys.stdin.readline())
    if set(request)!={'code','question','timeout_s'}:raise PermissionError('Closed public execution schema')
    resource.setrlimit(resource.RLIMIT_AS,(2*1024**3,2*1024**3))
    resource.setrlimit(resource.RLIMIT_CPU,(20,20))
    def timeout(*args):raise TimeoutError('candidate wall limit')
    signal.signal(signal.SIGALRM,timeout);signal.alarm(request['timeout_s'])
    def denied(*args,**kwargs):raise RuntimeError('Child network denied')
    socket.socket.connect=denied;socket.create_connection=denied;socket.getaddrinfo=denied
    calls=[]
    async def llm_acall(*,model,messages,return_reasoning=False,return_message=False,**kw):
        if len(calls)>=2:raise RuntimeError('At most 2 Solver calls per task')
        if not isinstance(messages,list) or any(not isinstance(m,dict) or set(m)!={'role','content'} or not isinstance(m['content'],str) for m in messages):raise ValueError('Unsupported local message schema')
        if not 0<=float(kw.get('temperature',.7))<=2 or not 0<float(kw.get('top_p',.95))<=1 or not 1<=int(kw.get('top_k',20))<=20 or int(kw.get('max_tokens',384))<1:raise ValueError('Unsupported sampling request')
        if return_message:
            kw['return_message']=True
        if return_reasoning:
            kw['return_reasoning']=True
        m={'kind':'solver','messages':messages,'kwargs':kw};calls.append(m);emit(m)
        response=json.loads(sys.stdin.readline())
        expect='message' if return_message else 'reasoning' if return_reasoning else 'text'
        if set(response)!={'shape','value'} or response['shape']!=expect:
            raise RuntimeError('Invalid Solver RPC response')
        value=response['value']
        if expect=='message':
            if not isinstance(value,dict) or value.get('role')!='assistant' or not isinstance(value.get('content'),str):
                raise RuntimeError('Invalid Solver assistant message')
        elif expect=='reasoning':
            if not isinstance(value,list) or len(value)!=3 or not isinstance(value[0],str):
                raise RuntimeError('Invalid Solver reasoning tuple')
            value=tuple(value)
        elif not isinstance(value,str):
            raise RuntimeError('Invalid Solver text')
        return value
    stub=types.ModuleType('harness_evolve.llm');stub.llm_acall=llm_acall
    sys.modules['harness_evolve.llm']=stub
    from harness_evolve.utils.harness_loader import load_harness_module
    from harness_evolve.utils.exec_guard import guarded_exec,guarded_eval
    with tempfile.TemporaryDirectory(prefix='hl_public_only_') as cwd:
        os.chdir(cwd)
        tempfile.tempdir=cwd
        sys.dont_write_bytecode=True
        try:
            with contextlib.redirect_stdout(sys.stderr):
                candidate=load_harness_module(request['code'],inject={'exec':guarded_exec,'eval':guarded_eval})
        except BaseException as e:
            emit({'kind':'result','status':'load_err','error':repr(e),'calls':len(calls)});return
        try:
            with contextlib.redirect_stdout(sys.stderr):
                result=asyncio.run(candidate.solve('local/frozen-qwen3-4b',request['question'],thinking=False))
            if not isinstance(result,dict):raise TypeError('solve must return dict')
            emit({'kind':'result','status':'ok','result':result,'calls':len(calls)})
        except BaseException as e:
            emit({'kind':'result','status':'runtime_err','error':repr(e),'traceback':traceback.format_exc(),'calls':len(calls)})

if __name__=='__main__':main()
