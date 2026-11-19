"""Package the read-only diagnostic with the prior additive evidence workflow."""
import importlib.util
import json

from diagnose import BOOT,HERE
from common import read


def main():
    if not read(HERE/'EXIT.json')['model_process_exited']:
        raise RuntimeError('Diagnostic is incomplete')
    spec=importlib.util.spec_from_file_location('bootstrap_archive',BOOT/'bundle.py')
    archive=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(archive)
    archive.HERE=HERE
    archive.main()
    manifest=HERE/'publication/UPLOAD_MANIFEST.json'
    entries=read(manifest)
    for f in sorted(HERE.glob('*_2048_*.txt')):
        entries.append({'path':f.relative_to(archive.ROOT).as_posix(),**archive.identifiers(f.read_bytes())})
    manifest.write_text(json.dumps(entries,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')


if __name__=='__main__':
    main()
