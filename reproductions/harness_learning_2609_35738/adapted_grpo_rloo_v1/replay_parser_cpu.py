"""Verify attribution to original model output rather than local patch integration."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
from common import B,UP,read,dump
from he_rl.proposer_io import parse_proposal
from he_rl.reward.validity import static_check
parent=(UP/'harness_evolve/seeds/reasoning_gym_baseline.py').read_text();rows=[]
for file in sorted((B/'real_execution').glob('*_candidate.json')):
    c=read(file);g=read(B/'real_execution'/c['generation_file'])
    p=parse_proposal(g['text'],parent,edit_parser={'strip_think':False,'dedup_blocks':False})
    status=p.status
    if status=='ok':_,status,_=static_check(p.candidate_code,parent_code=parent)
    same=p.candidate_code==c['code'] and status==c['status']
    rows.append({'key':c['key'],'official_replay_status':status,'saved_status':c['status'],'candidate_code_exact_match':p.candidate_code==c['code'],'match':same})
if len(rows)!=12 or not all(r['match'] for r in rows):raise RuntimeError('Original parser replay mismatch')
dump(B/'PARSER_REPLAY.json',{'status':'PASS','candidates':rows,'additional_model_requests':0,'additional_updates':0})
print('12/12 original parser/static replays exactly match preserved outputs.')
