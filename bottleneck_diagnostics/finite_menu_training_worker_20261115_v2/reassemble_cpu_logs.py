"""Restore archived CPU logs to a new zip, without overwriting existing data."""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('publication_folder', type=Path)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    m = json.loads((a.publication_folder/'ARCHIVE.json').read_text())
    chunks = []
    for row in m['parts']:
        raw = (a.publication_folder/row['path']).read_bytes()
        assert len(raw) == row['bytes'] and hashlib.sha256(raw).hexdigest() == row['sha256']
        chunks.append(raw)
    raw = b''.join(chunks)
    assert len(raw) == m['archive_bytes'] and hashlib.sha256(raw).hexdigest() == m['archive_sha256']
    with a.out.open('xb') as f: f.write(raw)
    with zipfile.ZipFile(a.out) as z:
        assert z.testzip() is None
        for row in m['members']:
            assert hashlib.sha256(z.read(row['path'])).hexdigest() == row['sha256']
    print(json.dumps({'status': 'RESTORED_AND_VERIFIED', 'archive': str(a.out), 'members': len(m['members'])}))
