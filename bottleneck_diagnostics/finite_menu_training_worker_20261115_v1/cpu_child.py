"""Bounded supervisor test child; contains no model code."""
import argparse
import time
from fm_common import STATUS, save

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--summary')
    p.add_argument('--scope-hash')
    p.add_argument('--sleep', type=float, default=0)
    a = p.parse_args()
    time.sleep(a.sleep)
    if a.summary:
        save(a.summary, {'status': STATUS, 'source_scope_sha256': a.scope_hash, 'CPU_fixture': True})
