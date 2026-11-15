"""Bounded question-only task selection and Rust prompt preparation, no model."""
import ast,hashlib,json,os,re,resource,time,unicodedata
from pathlib import Path
from night_common import B,ROOT,MODEL_SCOPE,CONFIGS,read,sha,dump,digest,setup
START=time.monotonic()
def guard():
 if time.monotonic()-START>120 or resource.getrusage(resource.RUSAGE_SELF).ru_maxrss>384*1024:raise RuntimeError('CPU data120s/384MiB cap')
def normal(s):return ' '.join(re.findall(r'\w+',unicodedata.normalize('NFKC',s).casefold()))
def main():
 for p in B.glob('*.py'):ast.parse(p.read_text(),filename=str(p))
 setup();source=ROOT/'overnight_exploration_20261113/gsm8k_candidate_v1';manifest=read(source/'SOURCE_MANIFEST.json');corpus={}
 for row in manifest['files']:
  if not row['upstream_path'].endswith(('train.jsonl','test.jsonl')):continue
  p=source/'sources'/row['upstream_path']
  if sha(p)!=row['sha256']:raise RuntimeError('Corpus source changed')
  for i,value in enumerate(map(json.loads,p.read_text().splitlines())):corpus[f'gsm8k/{p.stem}/{i:05d}']=value
 used=set();files={};metadata={};extensions={'.json','.jsonl','.md','.txt','.log','.py','.csv','.ps1','.sh','.before'}
 roots=('bottleneck_diagnostics','overnight_exploration_20261113','overnight_exploration_20261114','overnight_exploration_20261115',
        'round1_results','round2_ppo_kl_pilot','round3_credit_assignment','paper','runs','sim_results')
 for root in roots:
  for parent,dirs,names in os.walk(ROOT/root):
   dirs[:]=[d for d in dirs if d not in ('sources','__pycache__','.git','node_modules') and not d.startswith(('.venv','.cache')) and (Path(parent)/d)!=B]
   for name in names:
    p=Path(parent)/name
    if p.suffix not in extensions:continue
    if p==source/'gold_audit.jsonl':metadata[str(p.relative_to(ROOT))]={'sha256':sha(p),'reason':'Exhaustive CPU source parsing, not model exposure or reservation'};continue
    if p.stat().st_size>64*1024**2:raise RuntimeError('Unscanned large history file')
    raw=p.read_bytes();hits=set(re.findall(rb'gsm8k/(?:train|test)/[0-9]{5}',raw))
    if hits:files[str(p.relative_to(ROOT))]=hashlib.sha256(raw).hexdigest();used.update(x.decode() for x in hits)
    guard()
 excluded={normal(corpus[key]['question']) for key in used if key in corpus}
 excluded.update(normal(row['question']) for key,row in corpus.items() if '/test/' in key)
 from tokenizers import Tokenizer
 spec=read(MODEL_SCOPE)['model'];asset=Path(spec['native_path'])/'tokenizer.json'
 if sha(asset)!='aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4':raise RuntimeError('Tokenizer SHA')
 tok=Tokenizer.from_file(str(asset));native=read(Path(spec['native_path'])/'tokenizer_config.json')
 from utility_prompts import templates
 class Codec:
  special_text=tuple(v['content'] for v in native['added_tokens_decoder'].values())
  def encode(self,text):return tok.encode(text,add_special_tokens=False).ids
  def chat(self,system,body):return '<|im_start|>system\n'+system+'<|im_end|>\n<|im_start|>user\n'+body+'<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
 eligible=[];seen=set()
 for key,row in corpus.items():
  text=normal(row['question'])
  if '/train/' not in key or key in used or text in excluded or text in seen:continue
  seen.add(text)
  if len(tok.encode(row['question'],add_special_tokens=False).ids)>384:continue
  eligible.append((hashlib.sha256(('night-review-interaction-v1|42|'+text).encode()).hexdigest(),key,row))
 selected=sorted(eligible)[:8]
 if len(selected)!=8:raise RuntimeError('Insufficient eligible tasks')
 public=[{'id':key,'question':row['question'],'normalized_question_sha256':hashlib.sha256(normal(row['question']).encode()).hexdigest(),
          'record_sha256':digest(row)} for _,key,row in selected]
 data={'support':public,'query':[],'purpose':'Project-record-new zero-update interaction diagnostic; development after this run','source_revision':manifest['revision']}
 dump(B/'DATA.json',data)
 from bottleneck_diagnostics.output_semantics_contract_v1.contracts import _metric
 gold={key:str(_metric.final_answer(row['answer'])) for _,key,row in selected}
 if any(v=='None' or _metric.parse_number(v) is None for v in gold.values()):raise RuntimeError('Gold parsing; no replacements')
 dump(B/'GOLD.json',gold)
 schedule=[]
 for block,row in enumerate(public):
  for cfg in CONFIGS[block%4:]+CONFIGS[:block%4]:schedule.append({'pipeline':len(schedule),'task_id':row['id'],'task_block':block,'configuration':cfg})
 dump(B/'SCHEDULE.json',schedule);dump(B/'PREPARED_TEMPLATES.json',templates(Codec(),data))
 reserved=read(ROOT/'bottleneck_diagnostics/finite_menu_training_preparation_20261115_v1/assets/DATA.json')
 reserved_ids={r['id'] for key in ('evaluation_support','evaluation_query') for r in reserved[key]}
 if set(gold)&used or set(gold)&reserved_ids:raise RuntimeError('Historical/reserved overlap')
 dump(B/'DATA_SOURCE.json',{'source_manifest_sha256':sha(source/'SOURCE_MANIFEST.json'),'historical_ids':sorted(used),
   'matched_source_sha256':files,'metadata_exceptions':metadata,'excluded_reserved_evaluation_ids':sorted(reserved_ids),
   'selected_ids':[r['id'] for r in public],'question_only_selection':True,'selection_salt':'night-review-interaction-v1|42|',
   'plan_sha256_before_model_work':sha(B/'PLAN.md'),'official_test_and_normalized_duplicates_excluded':True})
 guard();dump(B/'DATA_PREPARATION_RESULT.json',{'status':'PASS_FROZEN_NEW_EIGHT_DATA_NO_MODELS','historical_IDs_excluded':len(used),
   'elapsed_seconds':time.monotonic()-START,'peak_RSS_KiB':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'model_loads':0,'updates':0})
 print({'status':'PASS_FROZEN_NEW_EIGHT_DATA_NO_MODELS','historical_ids_excluded':len(used),'tasks':8,'CPU_seconds':time.monotonic()-START})
if __name__=='__main__':main()
