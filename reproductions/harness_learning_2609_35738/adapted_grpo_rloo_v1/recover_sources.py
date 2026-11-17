import base64,hashlib,json,pathlib
B=pathlib.Path(__file__).resolve().parent
rows=json.loads((B/'recovery_blobs/INDEX.json').read_text())
for r in rows:
    b=base64.b64decode((B/'recovery_blobs'/r['blob']).read_text())
    if len(b)!=r['bytes'] or hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()!=r['sha']:
        raise RuntimeError('Recovered source identity mismatch')
    p=B/'vendor/reasoning-gym'/r['path']
    if p.exists():raise RuntimeError('Do not overwrite acquired source')
    p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(b)
(B/'vendor/reasoning-gym/.source_commit').write_text('21e6d2a9a581b3e11aafe711abfd37402f8482d5')
(B/'RG_RECOVERY.json').write_text(json.dumps({'method':'GitHub connector fetch_file immutable commit; Git blob verification','recovered':rows},indent=2))
print('Recovered',len(rows),'verified immutable source files.')
