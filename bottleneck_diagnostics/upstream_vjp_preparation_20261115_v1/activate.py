"""Consume one separately approved attempt before fresh memory admission."""
import argparse,time
from vjp_common import B,authority,read,sha,digest,dump
def main(approval):
    scope=authority(B/'PENDING_SCOPE.json',approval)
    if (B/'real_execution').exists() or (B/'real_supervision').exists():raise RuntimeError('Existing outputs; no retry')
    dump(B/'REAL_RESERVATION.json',{'attempt':1,'started_unix':time.time(),'scope_sha256':digest(scope),'approval_sha256':sha(approval),'approval_path':str(__import__('pathlib').Path(approval).resolve()),'retries':0})
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--approval',default=str(B/'AUTHORIZATION_PENDING.json'));main(p.parse_args().approval)
