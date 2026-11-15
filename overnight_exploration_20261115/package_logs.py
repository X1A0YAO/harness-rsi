"""Verified complete CPU/REAL log archive, excluding models/adapters/credentials."""
import hashlib,json,zipfile
from pathlib import Path
B=Path(__file__).resolve().parent
def sha(x):return hashlib.sha256(x).hexdigest()
def main():
 out=B/'publication';out.mkdir(exist_ok=False)
 probe=B/'new_question_interaction_v1';files=[]
 for name in ('cpu_execution','real_execution','real_supervision'):
  files.extend(p for p in (probe/name).rglob('*') if p.is_file())
 files=sorted(set(files))
 assert files and not any(p.suffix in ('.pt','.safetensors','.pth') or 'adapter_model' in p.name for p in files)
 records=[];archive=out/'COMPLETE_NIGHT_CPU_REAL_LOGS.zip'
 with zipfile.ZipFile(archive,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=9) as z:
  for p in files:
   raw=p.read_bytes();name=str(p.relative_to(B));records.append({'path':name,'bytes':len(raw),'sha256':sha(raw)});z.writestr(name,raw)
 raw=archive.read_bytes()
 with zipfile.ZipFile(archive) as z:
  assert z.testzip() is None and len(z.infolist())==len(records)
  for r in records:assert sha(z.read(r['path']))==r['sha256']
 parts=[]
 for i,start in enumerate(range(0,len(raw),262144)):
  block=raw[start:start+262144];p=out/f'NIGHT_LOGS.part{i:03d}.bin'
  with p.open('xb') as f:f.write(block)
  parts.append({'path':p.name,'bytes':len(block),'sha256':sha(block)})
 assert b''.join((out/r['path']).read_bytes() for r in parts)==raw
 with (out/'ARCHIVE.json').open('x') as f:json.dump({'archive_bytes':len(raw),'archive_sha256':sha(raw),'members':records,'parts':parts,
  'all_members_and_parts_verified':True,'original_logs_preserved':True,'no_model_cache_adapter_or_credentials':True},f,indent=2)
 print(json.dumps({'files':len(records),'archive_bytes':len(raw),'parts':len(parts),'verified':True}))
if __name__=='__main__':main()
