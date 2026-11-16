"""Reserve one attempt only after external explicit approval; never approves itself."""
import argparse
import os
import time

from fm_common import B, authority, digest, save


def reserve(scope_path, auth_path):
    scope = authority(scope_path, auth_path)
    if (B/'REAL_RESERVATION.json').exists():
        raise RuntimeError('Attempt already consumed; no retry')
    if any(__import__('pathlib').Path(scope[key]).exists() for key in ('out', 'supervision_out')):
        raise RuntimeError('Prior REAL artifacts; no retry')
    save(B/'REAL_RESERVATION.json', {'scope_sha256': digest(scope), 'started_unix': time.time(),
                                   'pid': os.getpid(), 'attempt': 1, 'retries': 0})


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--scope', default=str(B/'DRAFT_SCOPE.json'))
    p.add_argument('--authorization', default=str(B/'AUTHORIZATION_PENDING.json'))
    a = p.parse_args()
    reserve(a.scope, a.authorization)
