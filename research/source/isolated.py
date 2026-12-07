import json,subprocess,tempfile,hashlib,re
from pathlib import Path
here=Path(__file__).resolve().parent
def sha(s):return hashlib.sha256(s.encode()).hexdigest()
class Invalid(Exception):pass
def invoke(src,fn,args):
 cmd=['bwrap','--unshare-all','--die-with-parent','--new-session','--cap-drop','ALL','--clearenv','--setenv','PYTHONHASHSEED','42','--ro-bind','/usr','/usr','--symlink','usr/lib','/lib','--symlink','usr/lib64','/lib64','--ro-bind',str(here/'inside.py'),'/runner.py','--remount-ro','/','/usr/bin/python3','-S','-B','/runner.py']
 with tempfile.TemporaryFile() as f:
  try:r=subprocess.run(cmd,input=json.dumps([src,fn,args]).encode(),stdout=f,stderr=subprocess.PIPE,timeout=5,close_fds=True)
  except subprocess.TimeoutExpired:raise Invalid('sandbox timeout')
  if r.stderr.startswith(b'bwrap:') or b'Traceback' in r.stderr:raise RuntimeError(r.stderr[:500])
  if r.returncode:raise Invalid('isolated exit '+str(r.returncode))
  f.seek(0)
  try:return json.loads(f.read(131072))
  except ValueError:raise Invalid('invalid sandbox output')
def extract(text,truncated):
 if truncated:raise Invalid('generation truncated')
 m=re.fullmatch(r'\s*```(?:python|py)?[ \t]*\r?\n([\s\S]*?\n)```\s*',text)
 return m[1] if m else text
def checked(src,fn,*args):
 r=invoke(src,fn,args)
 if not r['ok']:raise Invalid(r['error'])
 y=r['value']
 if fn=='before':
  x=args[0]
  if not isinstance(y,list) or len(y)!=len(x):raise Invalid('message shape')
  for a,b in zip(x,y):
   if not isinstance(b,dict) or not isinstance(b.get('content'),str) or dict(b,content=a['content'])!=a:raise Invalid('message protocol')
 if fn=='after' and not isinstance(y,str):raise Invalid('reply type')
 return r
if __name__=='__main__':
 h=(here/'H0.py').read_text();x=[dict(role='user',content='abc')]
 assert checked(h,'before',x,[],0)['value']==x and checked(h,'after','abc',x,[],0)['value']=='abc'
 pos=h.replace('return reply','return normalize(reply)')+'\ndef normalize(x):\n    return x.upper()\n'
 a=checked(pos,'after','abc',x,[],0)
 assert a['value']=='ABC' and len(a['lines'])==2
 for bad in ['syntax !','pass',h.replace('return reply','return 7')]:
  try:checked(bad,'after','abc',x,[],0)
  except Invalid:continue
  raise AssertionError
 try:invoke('', 'control',[])
 except Invalid as err:assert str(err)=='isolated exit 9',str(err)
 else:raise AssertionError
 print('PASS isolated syscall filter, H0, helper execution',a,'and invalid controls')
