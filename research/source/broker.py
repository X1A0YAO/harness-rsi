import json,socket,subprocess,time,signal
from pathlib import Path
from isolated import Invalid
D=Path(__file__).resolve().parent
def require(test,msg):
 if not test:raise Invalid(msg)
def exchange(src,task,handle,log,deadline,mode='run'):
 cmd=['bwrap','--unshare-all','--die-with-parent','--new-session','--cap-drop','ALL','--clearenv','--setenv','PYTHONHASHSEED','42','--ro-bind','/usr','/usr','--symlink','usr/lib','/lib','--symlink','usr/lib64','/lib64','--ro-bind',str(D/'box.py'),'/runner.py','--remount-ro','/','/usr/bin/python3','-S','-B','/runner.py']
 a,b=socket.socketpair()
 with a,b,subprocess.Popen(cmd,stdin=b,stdout=b,stderr=subprocess.PIPE,close_fds=True) as p:
  b.close()
  try:
   with a.makefile('rb') as reader:
    payload=[src,mode,task]
    while True:
     require(time.monotonic()<deadline,'time limit')
     a.settimeout(min(12,deadline-time.monotonic()))
     try:
      a.sendall(json.dumps(payload,allow_nan=False).encode()+b'\n')
      raw=reader.readline(524289)
     except (OSError,TimeoutError) as ex:raise Invalid('sandbox I/O '+str(ex))
     if not raw:
      rc=p.wait(timeout=3);err=p.stderr.read(1024)
      if err:raise RuntimeError(str(err))
      raise Invalid('sandbox exit '+str(rc))
     require(len(raw)<=524288,'packet limit')
     try:op,args,lines=json.loads(raw)
     except (ValueError,RecursionError):raise Invalid('bad packet')
     log(dict(event='request',op=op,args=args,lines=lines))
     if op=='error':raise Invalid(str(args))
     if op=='end':
      require(len(args)==1,'terminal shape')
      return args[0]
     payload=handle(op,args)
     log(dict(event='response',op=op,value=payload))
  finally:
   if p.poll() is None:p.kill()
def valid_messages(ms):
 require(isinstance(ms,list) and 0<len(ms)<=128,'messages')
 for m in ms:
  require(type(m)==dict and m.get('role') in ['system','user','assistant','tool'] and type(m.get('content'))==str and set(m)<=set(['role','content','tool_calls']),'message type')
  if 'tool_calls' in m:
   require(m['role']=='assistant' and isinstance(m['tool_calls'],list),'calls')
   for t in m['tool_calls']:
    require(type(t)==dict and t.get('type')=='function' and type(t.get('function'))==dict,'function')
    f=t['function'];require(type(f.get('name'))==str and type(f.get('arguments'))==dict,'arguments')
class Meter:
 def __init__(self,count,draw,sql):
  self.count,self.draw,self.sql=count,draw,sql
  self.calls=self.inputs=self.tokens=self.queries=0
 def handle(self,op,args):
  if op=='sql':
   require(len(args)==1 and type(args[0])==str,'sql argument')
   require(self.queries<4,'SQL limit');self.queries+=1
   return self.sql(args[0])
  require(op=='solver' and len(args)==2,'unknown operation')
  ms,width=args;valid_messages(ms)
  require(self.calls<4,'call limit')
  require(type(width)==int and 0<width<=2560-self.tokens,'generation limit')
  size=self.count(ms);require(0<size<=8192 and self.inputs+size<=16384,'input limit')
  self.calls+=1;self.inputs+=size
  value,n=self.draw(ms,width,self.calls-1)
  if not 0<n<=width:raise RuntimeError('accounting mismatch')
  self.tokens+=n
  return value
 def cost(self):return dict(calls=self.calls,inputs=self.inputs,tokens=self.tokens,sql=self.queries)
def terminal(y):
 require(type(y)==list and all(type(s)==str for s in y),'no valid final answer')
 return y
def load(src):exchange(src,None,None,lambda x:None,time.monotonic()+15,'load')
if __name__=='__main__':
 h=(D/'H0.py').read_text();load(h)
 try:exchange('',None,None,lambda x:None,time.monotonic()+15,'control')
 except Invalid as ex:assert 'exit 9' in str(ex),str(ex)
 else:raise AssertionError
 for op,n,sz,width,error in [('solver',5,1,1,'call'),('sql',5,1,1,'SQL'),('solver',2,1,2560,'generation'),('solver',3,8192,1,'input'),('solver',1,8193,1,'input')]:
  m=Meter(lambda x:sz,lambda x,w,j:('ok',w),lambda q:'ok')
  action='tools.sql("x")' if op=='sql' else 'solver([dict(role="user",content="x")],%d)'%width
  try:exchange('def solve(task,solver,tools):\n for i in range(%d): %s\n return []'%(n,action),{},m.handle,lambda x:None,time.monotonic()+15)
  except Invalid as ex:assert error in str(ex),str(ex)
  else:raise AssertionError
  print('blocked',error,m.cost())
 for bad in [None,{},[1]]:
  try:terminal(bad)
  except Invalid:continue
  raise AssertionError
 print('PASS single return terminal, no access to scores, file denial, limits')
