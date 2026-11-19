"""Package the new evidence alongside the previous immutable run."""
import importlib.util

from rerun import BOOT,HERE
from common import read


def main():
    if not read(HERE/'EXIT.json')['model_process_exited']:
        raise RuntimeError('Model worker still running')
    spec=importlib.util.spec_from_file_location('bootstrap_archive',BOOT/'bundle.py')
    archive=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(archive)
    archive.HERE=HERE
    archive.main()


if __name__=='__main__':
    main()
