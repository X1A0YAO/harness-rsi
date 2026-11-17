"""Explicit new-directory-only publication inventory; no index/reset/add operations."""
import hashlib,json
from pathlib import Path
B=Path(__file__).resolve().parent;ROOT=B.parents[1]
def record(p):
    b=p.read_bytes()
    return {'path':p.relative_to(ROOT).as_posix(),'bytes':len(b),'sha':hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest(),'sha256':hashlib.sha256(b).hexdigest()}
def main():
    files=[p for p in sorted(B.rglob('*')) if p.is_file() and p.suffix in ('.md','.json','.jsonl','.log','.mjs','.py') and '__pycache__' not in p.parts and p.name not in ('PUBLICATION_MANIFEST.json','SYNC_RECEIPT.json')]
    records=[record(p) for p in files]
    manifest=B/'PUBLICATION_MANIFEST.json'
    with manifest.open('x',encoding='utf8') as f:json.dump({'scope':'New final-message contract live acceptance;16API requests; CPU fixture traces included; no credentials or historical changes','files':records},f,indent=2,ensure_ascii=False)
    records.append(record(manifest));print(json.dumps(records))
if __name__=='__main__':main()
