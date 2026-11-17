"""Bounded alternative to failed full-archive transport; verify every Git blob."""
import concurrent.futures, hashlib, json, pathlib, time, urllib.request
B=pathlib.Path(__file__).resolve().parent
T=json.loads((B/'RG_TREE.json').read_text()); start=time.monotonic()
RG=B/'vendor/reasoning-gym';RG.mkdir(parents=True,exist_ok=False)
commit='21e6d2a9a581b3e11aafe711abfd37402f8482d5'
rows=[x for x in T['tree'] if x['type']=='blob' and (x['path'].startswith('reasoning_gym/') or x['path'] in ('LICENSE','pyproject.toml','README.md'))]
# Large corpus assets unused by maze/count_primes are explicitly absent, not replaced.
want=[x for x in rows if x.get('size',0)<1000000 or x['path'].endswith('.py')]
def fetch(x):
    if time.monotonic()-start>240:raise TimeoutError('source acquisition hard budget')
    u=f'https://raw.githubusercontent.com/open-thought/reasoning-gym/{commit}/'+x['path']
    b=urllib.request.urlopen(u,timeout=25).read(x['size']+1)
    h=hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()
    if len(b)!=x['size'] or h!=x['sha']:raise RuntimeError('Git blob mismatch '+x['path'])
    p=RG/x['path'];p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(b)
    return {'path':x['path'],'git_sha':h,'bytes':len(b),'sha256':hashlib.sha256(b).hexdigest()}
results=[];errors=[]
with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
    fs={pool.submit(fetch,x):x for x in want}
    for f in concurrent.futures.as_completed(fs):
        try:results.append(f.result())
        except BaseException as e:errors.append({'path':fs[f]['path'],'error':repr(e)})
(B/'RG_ACQUISITION.json').write_text(json.dumps({'elapsed_s':time.monotonic()-start,'downloaded':results,
    'omitted_unused_large_assets':[x for x in rows if x not in want],'errors':errors},indent=2))
if errors:raise RuntimeError(f'{len(errors)} source acquisition errors, no automatic retry')
(RG/'.source_commit').write_text(commit)
print('Verified',len(results),'source blobs; no models loaded.')
