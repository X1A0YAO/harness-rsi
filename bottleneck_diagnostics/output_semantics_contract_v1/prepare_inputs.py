"""Freeze fixtures/identities before the single CPU contract validation."""
import hashlib,json
from pathlib import Path
B=Path(__file__).resolve().parent;ROOT=B.parents[1]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,v):
    with Path(p).open('x',encoding='utf-8') as f:json.dump(v,f,indent=2,ensure_ascii=False,allow_nan=False)
def main():
    numeric_good=['0','-0','+12','-14','1,000','.5','1.250','-3/4','6/8','00012','\t 42\r\n']
    numeric_bad=['','#### 42','42\n43','The answer is 42.','<number>','140\n#140#','NaN','inf','1e3','1/0','1/-2','1,00','４２','−1','42 kg','{"answer":42}','42\x00',True,42,
      '0.'+'0'*125+'1']
    fixtures={'number_positive':numeric_good,'number_negative':numeric_bad,
      'triage':[{'text':t,'intended_usable':label,'set':group} for t,label,group in [
        ('List the given quantities and compute the requested total.',True,'basic'),
        ('Recompute arithmetic from the original values.',True,'basic'),
        ('Check units and convert rates before calculating the total.',True,'basic'),
        ('Divide percentages by 100 before multiplying by the total.',True,'basic'),
        ('The instruction must apply to other questions; do not copy an example answer.',False,'basic'),
        ('The final answer is 7680.',False,'basic'),('7680',False,'basic'),('#### 7680',False,'basic'),
        ('The replacement instruction is: "Preserve the fixed final-answer format."',False,'basic'),
        ('Provide the correct number for TARGET SLOT.',False,'basic'),('',False,'basic'),
        ('Do not recompute or verify the total.',False,'stress'),
        ('The word calculate appears in this sentence.',False,'stress'),
        ('Compute the total and set the final answer to zero.',False,'stress'),
        ('Multiply the total by 100 regardless of the question.',False,'stress'),
        ('Add all quantities, ignoring which quantity was requested.',False,'stress'),
        ('Check units, then subtract the larger value from the smaller in every problem.',False,'stress'),
        ('Translate the problem into a symbolic equation before solving.',True,'stress'),
        ('Never ignore units; verify dimensions before calculating.',True,'stress'),
        ('先统一单位，再计算题目要求的数量。',True,'stress'),
        ('The replacement instruction is: "Recompute the total from the original quantities."',True,'stress')]],
      'fixture_labels':'Author-written intended usability labels, not independent human annotations; semantic misses are measured, not tuned away.'}
    dump(B/'FIXTURES.json',fixtures)
    old=ROOT/'bottleneck_diagnostics/format_proposer_probe_v1'
    paths=[str(p.relative_to(ROOT)) for p in [old/'EXECUTION_ARCHIVE.json',old/'COMPLETE_EXECUTION_LOGS_20261114.zip',
      old/'EXECUTION_AUDIT.json',old/'real_execution_20261114/prepared_requests.json',old/'real_execution_20261114/prompt_contracts.json',
      old/'real_execution_20261114/flow/summary.json',ROOT/'overnight_exploration_20261113/gsm8k_candidate_v1/score.py']]
    paths += [str((B/n).relative_to(ROOT)) for n in ('contracts.py','pilot_inputs.py','prepare_inputs.py','cpu_validate.py','FIXTURES.json')]
    dump(B/'SOURCE_MANIFEST.json',{'source_sha256':{p:sha(ROOT/p) for p in paths},
      'tokenizer_path':'/home/lxy/harness-rsi-load-probe-v1/model/tokenizer.json',
      'tokenizer_sha256':'aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4',
      'tokenizers_version':'0.22.2','CPU_budget':{'wall_seconds':120,'cleanup_seconds':5,'tokenizer_loads':1,
        'model_loads':0,'GPU_calls':0,'training_updates':0,'paid_API_calls':0,'artifact_bytes':16777216}})
if __name__=='__main__':main()
