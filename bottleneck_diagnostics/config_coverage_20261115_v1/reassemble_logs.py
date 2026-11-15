"""Reassemble verified published parts without overwriting an existing archive."""
import hashlib,json,os
from pathlib import Path
B=Path(__file__).resolve().parent
def main():
    manifest=json.loads((B/'MULTIPART_ARCHIVE.json').read_text());dest=B/manifest['original_file']
    if dest.exists():
        if hashlib.sha256(dest.read_bytes()).hexdigest()!=manifest['original_sha256']:raise RuntimeError('Existing file differs; not overwritten')
        print('Original archive already present and SHA256 verified');return
    tmp=B/(dest.name+'.assembling');h=hashlib.sha256();offset=0
    with tmp.open('xb') as f:
        for part in manifest['parts']:
            raw=(B/part['file']).read_bytes()
            if offset!=part['offset'] or len(raw)!=part['bytes'] or hashlib.sha256(raw).hexdigest()!=part['sha256']:raise RuntimeError('Part verification failed')
            f.write(raw);h.update(raw);offset+=len(raw)
        f.flush();os.fsync(f.fileno())
    if offset!=manifest['original_bytes'] or h.hexdigest()!=manifest['original_sha256']:raise RuntimeError('Whole archive verification failed')
    # Hard-link create is exclusive: a concurrent destination is never overwritten.
    os.link(tmp,dest);tmp.unlink();print('Reassembled archive; exact original SHA256 verified')
if __name__=='__main__':main()
