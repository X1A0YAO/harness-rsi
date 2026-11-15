"""Question-only deterministic sampling; no model/gold-dependent selection."""
import os,re,json,unicodedata
from utility_common import B,ROOT,MODEL_SCOPE,H0,H1,read,sha,dump,digest,setup
def normal(s):return ' '.join(re.findall(r'\w+',unicodedata.normalize('NFKC',s).casefold()))
def main():
    setup();source=ROOT/'overnight_exploration_20261113/gsm8k_candidate_v1';manifest=read(source/'SOURCE_MANIFEST.json');corpus={}
    for f in manifest['files']:
        if not f['upstream_path'].endswith(('train.jsonl','test.jsonl')):continue
        p=source/'sources'/f['upstream_path']
        if sha(p)!=f['sha256']:raise RuntimeError('Corpus SHA')
        for i,row in enumerate(map(json.loads,p.read_text().splitlines())):corpus[f'gsm8k/{p.stem}/{i:05d}']=row
    roots=['bottleneck_diagnostics','overnight_exploration_20261113','overnight_exploration_20261114','round1_results','round2_ppo_kl_pilot','round3_credit_assignment','paper','runs','sim_results']
    used=set();files={};skipped=[];metadata_only={};extensions={'.json','.jsonl','.md','.txt','.log','.py','.csv','.ps1','.sh'}
    for folder in roots:
        for parent,dirs,names in os.walk(ROOT/folder):
            dirs[:]=[d for d in dirs if d not in ('sources','__pycache__','.git','node_modules') and not d.startswith(('.venv','.cache')) and (Path(parent)/d)!=B]
            for name in names:
                p=Path(parent)/name
                if p.suffix not in extensions:continue
                if p==source/'gold_audit.jsonl':
                    metadata_only[str(p.relative_to(ROOT))]={'sha256':sha(p),'reason':'Exhaustive source-corpus gold parsing audit, not model requests or reserved experimental split'};continue
                if p.stat().st_size>64*1024**2:skipped.append(str(p.relative_to(ROOT)));continue
                raw=p.read_bytes();hits=set(re.findall(rb'gsm8k/(?:train|test)/[0-9]{5}',raw))
                if hits:files[str(p.relative_to(ROOT))]=sha(p);used.update(x.decode() for x in hits)
    if skipped:raise RuntimeError('Unscanned huge textual evidence; fail closed')
    excluded={normal(corpus[k]['question']) for k in used if k in corpus}
    excluded.update(normal(row['question']) for k,row in corpus.items() if '/test/' in k)
    from tokenizers import Tokenizer
    spec=read(MODEL_SCOPE)['model'];asset=spec['native_path']+'/tokenizer.json'
    if sha(asset)!='aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4':raise RuntimeError('Tokenizer SHA')
    tok=Tokenizer.from_file(asset);eligible=[];seen=set();long=0
    for key,row in corpus.items():
        if '/train/' not in key:continue
        text=normal(row['question'])
        if key in used or text in excluded or text in seen:continue
        seen.add(text)
        if len(tok.encode(row['question'],add_special_tokens=False).ids)>384:long+=1;continue
        eligible.append((__import__('hashlib').sha256(('42|'+text).encode()).hexdigest(),key,row))
    selected=sorted(eligible)[:24]
    if len(selected)!=24:raise RuntimeError('Insufficient eligible data')
    public=[{'id':key,'question':row['question'],'normalized_question_sha256':__import__('hashlib').sha256(normal(row['question']).encode()).hexdigest(),
      'record_sha256':digest(row)} for _,key,row in selected]
    from bottleneck_diagnostics.output_semantics_contract_v1.contracts import _metric
    gold={key:str(_metric.final_answer(row['answer'])) for _,key,row in selected}
    if any(v=='None' or _metric.parse_number(v) is None for v in gold.values()):raise RuntimeError('Original gold not representable')
    dump(B/'DATA.json',{'source_revision':manifest['revision'],'support':public[:8],'query':public[8:],'definition':'project-record new official-train tasks; not pretraining unseen'})
    dump(B/'GOLD.json',gold);dump(B/'EXCLUSION_AUDIT.json',{'historical_ids':sorted(used),'matched_text_source_sha256':files,'source_metadata_not_model_exposure':metadata_only,
      'normalized_old_and_official_test_questions':len(excluded),'eligible':len(eligible),'over384_tokens_excluded':long,
      'selected_ids':[x['id'] for x in public],'no_overlap':not set(gold).intersection(used),'selection_uses_answers':False,'semantic_paraphrase_dedup_not_claimed':True})
    dump(B/'DATA_SOURCE.json',{'source_manifest_sha256':sha(source/'SOURCE_MANIFEST.json'),'corpus_sha256':{f['upstream_path']:f['sha256'] for f in manifest['files'] if f['upstream_path'].endswith(('train.jsonl','test.jsonl'))},
      'H0':H0,'H1':H1,'protocol_sha256_before_any_scores':sha(B/'PROTOCOL.md'),'selection_seed':42})
    print({'status':'DATA_FROZEN_QUESTION_ONLY_SELECTION','historical_ids_excluded':len(used),'support':8,'query':16,'eligible':len(eligible)},flush=True)
if __name__=='__main__':
    from pathlib import Path
    main()
