import ast,ctypes as c,json,math,re,resource,sys,os
for k,n in [(resource.RLIMIT_CPU,2),(resource.RLIMIT_AS,128<<20),(resource.RLIMIT_FSIZE,128<<10),(resource.RLIMIT_CORE,0)]:
 resource.setrlimit(k,(n,n))
src,fn,args=json.loads(sys.stdin.readline())
lib=c.CDLL('libseccomp.so.2')
lib.seccomp_init.restype=c.c_void_p
ctx=c.c_void_p(lib.seccomp_init(0x00050001))
assert ctx.value
for name in 'read write exit exit_group brk mmap mremap munmap mprotect madvise futex clock_gettime rt_sigreturn getpid gettid'.split():
 nr=lib.seccomp_syscall_resolve_name(name.encode())
 assert nr>=0 and lib.seccomp_rule_add(ctx,0x7fff0000,nr,0)==0
assert lib.seccomp_load(ctx)==0
if fn=='control':
 try:os.open('/missing',os.O_RDONLY)
 except PermissionError:sys.exit(9)
lines=set()
def trace(frame,event,arg):
 if frame.f_code.co_filename=='<candidate>' and event=='line':lines.add(frame.f_lineno)
 return trace
allowed={'re':re,'math':math,'json':json}
def imp(name,*a):
 if name not in allowed:raise ImportError(name)
 return allowed[name]
names='abs all any bool bytes chr dict enumerate filter float int isinstance len list map max min next ord range reversed round set sorted str sum tuple zip Exception KeyError TypeError ValueError IndexError RuntimeError'.split()
env={'__builtins__':dict({k:vars(__builtins__)[k] for k in names},__import__=imp),**allowed}
try:
 tree=ast.parse(src)
 for a in ast.walk(tree):
  if isinstance(a,ast.Attribute) and (a.attr.startswith('_') or a.attr in ('format_map','modules','sys','os')):raise ValueError('private attribute')
  if isinstance(a,ast.Name) and a.id.startswith('__'):raise ValueError('private name')
  if isinstance(a,ast.ImportFrom) and (a.module not in allowed or any(z.name.startswith('_') for z in a.names)):raise ValueError('import')
  if isinstance(a,ast.Import) and any(z.name not in allowed for z in a.names):raise ValueError('import')
 exec(compile(tree,'<candidate>','exec'),env)

 assert callable(env['solve'])
 def rpc(op,*payload):
  print(json.dumps([op,payload,sorted(lines)],allow_nan=False),flush=True)
  return json.loads(sys.stdin.readline())
 def solver(messages,max_tokens=640):return rpc('solver',messages,max_tokens)
 class Tools:
  def sql(self,statement):return rpc('sql',statement)
 sys.settrace(trace)
 answer=env['solve'](args,solver,Tools()) if fn=='run' else None
 sys.settrace(None)
 print(json.dumps(['end',[answer],sorted(lines)],allow_nan=False),flush=True)
except BaseException as err:
 sys.settrace(None)
 print(json.dumps(['error',[type(err).__name__+' '+str(err)[:200]],sorted(lines)]),flush=True)
