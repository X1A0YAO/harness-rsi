"""Package the additive offline diagnosis and direct source diffs."""
import importlib.util
import json

from symbol_probe import BOOT,HERE
from common import read


def main():
    if read(HERE/'EXIT.json')['exit_code']:
        raise RuntimeError('Diagnostic is incomplete')
    spec=importlib.util.spec_from_file_location('bootstrap_archive',BOOT/'bundle.py')
    archive=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(archive)
    archive.HERE=HERE
    archive.main()
    manifest=HERE/'publication/UPLOAD_MANIFEST.json'
    entries=read(manifest)
    for f in sorted(HERE.glob('*_symbols.diff')):
        entries.append({'path':f.relative_to(archive.ROOT).as_posix(),**archive.identifiers(f.read_bytes())})
    manifest.write_text(json.dumps(entries,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')


if __name__=='__main__':
    main()
