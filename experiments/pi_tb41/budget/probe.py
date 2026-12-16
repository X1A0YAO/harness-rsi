import subprocess,os,json,base64,time,pathlib,sys
from pathlib import Path
D=Path(__file__).resolve().parent
def gateway():
 return subprocess.Popen(['node',str(D/'gateway.mjs')],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL)
def log(path,d):
 with path.open('x') as f:json.dump(d,f)
def send(p,d,folder,k):
 log(folder/f'call{k}.json',d)
 p.stdin.write(json.dumps(d,ensure_ascii=False).encode()+b'\n');p.stdin.flush()
 response=json.loads(p.stdout.readline())
 meta=response['log']
 log(folder/f'transport{k}.json',meta)
 if meta.get('error'):raise RuntimeError(meta['error'])
 raw=base64.b64decode(response['body'])
 (folder/f'reply{k}.sse').write_bytes(raw)
 lines=[l[5:].strip() for l in raw.splitlines() if l.startswith(b'data:') and l[5:].strip()]
 assert lines[-1]==b'[DONE]' and meta['authorized'] and meta['http']==200
 events=[json.loads(l) for l in lines[:-1]]
 assert {e['model'] for e in events if e.get('model')}=={'glm-5.4'} and not any('error' in e for e in events)
 usage=next(e['usage'] for e in reversed(events) if e.get('usage'))
 assert 0<usage['completion_tokens']<=d['max_tokens'] and any(c.get('finish_reason') for e in events for c in e.get('choices',[]))
 log(folder/f'usage{k}.json',usage)
 return raw
if __name__=='__main__':
 dest=D/'stability';dest.mkdir()
 for pair in range(4):
  p=gateway()
  try:
   for k in (1+pair*2,2+pair*2):
    d=dict(model='glm-5.4',messages=[dict(role='user',content=f'Connectivity probe {k}. Return just OK.')],max_tokens=64,temperature=0.,seed=42+k,stream=True,stream_options=dict(include_usage=True))
    send(p,d,dest,k);print('validated',k,flush=True)
    time.sleep(1)
  finally:p.stdin.close();p.wait(timeout=10)
 log(dest/'pass.json',dict(complete=8,expected=8))
