import hashlib,json,os,re,sys,unicodedata
from pathlib import Path
from fm_common import B,ROOT,PREP,read,save,sha,digest,setup

def normal(s):return ' '.join(re.findall(r'\w+',unicodedata.normalize('NFKC',s).casefold()))
def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    setup();out=B/'assets';out.mkdir()
    source=ROOT/'overnight_exploration_20261113/gsm8k_candidate_v1'
    manifest=read(source/'SOURCE_MANIFEST.json');corpus={};pins={}
    for rec in manifest['files']:
        if not rec['upstream_path'].endswith(('train.jsonl','test.jsonl')):continue
        p=source/'sources'/rec['upstream_path'];assert sha(p)==rec['sha256'];pins[str(p.relative_to(ROOT))]=sha(p)
        for i,line in enumerate(p.read_text().splitlines()):corpus[f'gsm8k/{p.stem}/{i:05d}']=json.loads(line)
    used=set();scanned={};ext={'.json','.jsonl','.md','.txt','.log','.py','.csv','.ps1','.sh','.before'}
    # Scan all project text outside downloaded sources, transport and this new namespace.
    for parent,dirs,names in os.walk(ROOT):
        dirs[:]=[d for d in dirs if d not in ('.git','sources','publication','node_modules','__pycache__') and not d.startswith(('.venv','.cache')) and Path(parent)/d!=B]
        for name in names:
            p=Path(parent)/name
            if p.suffix not in ext or p==source/'gold_audit.jsonl':continue
            if p.stat().st_size>64*1024**2:raise RuntimeError('Unscanned large historical text '+str(p))
            raw=p.read_bytes();hits=set(re.findall(rb'gsm8k/(?:train|test)/[0-9]{5}',raw))
            if hits:used.update(x.decode() for x in hits);scanned[str(p.relative_to(ROOT))]=hashlib.sha256(raw).hexdigest()
    excluded={normal(corpus[k]['question']) for k in used if k in corpus}
    excluded.update(normal(v['question']) for k,v in corpus.items() if '/test/' in k)
    from tokenizers import Tokenizer
    spec=read(B/'MODEL_SPEC.json');tp=Path(spec['native_path'])/'tokenizer.json'
    assert sha(tp)=='aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4'
    tok=Tokenizer.from_file(str(tp))
    class Codec:
        eos_id=151645
        special_text=tuple(x for x in tok.get_vocab() if x.startswith('<|') and x.endswith('|>'))
        def encode(self,text):return tok.encode(text,add_special_tokens=False).ids
        def decode(self,ids):return tok.decode(list(ids),skip_special_tokens=False)
        def chat(self,system,user):return '<|im_start|>system\n'+system+'<|im_end|>\n<|im_start|>user\n'+user+'<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
    eligible=[];seen=set()
    for k,r in corpus.items():
        n=normal(r['question'])
        if '/train/' not in k or k in used or n in excluded or n in seen:continue
        seen.add(n)
        if len(Codec().encode(r['question']))>384:continue
        eligible.append((hashlib.sha256(('eval64-v1|42|'+n).encode()).hexdigest(),k,r))
    selected=sorted(eligible)[:80];assert len(selected)==80
    public=[{'id':k,'question':r['question'],'normalized_question_sha256':hashlib.sha256(normal(r['question']).encode()).hexdigest(),'record_sha256':digest(r)} for _,k,r in selected]
    support,query=public[:16],public[16:]
    save(out/'DATA.json',{'source_revision':manifest['revision'],'train_development':[],'evaluation_support':support,'evaluation_query':query})
    save(out/'EVALUATION_EPISODES.json',[{'episode':i,'support_ids':[r['id'] for r in support[2*i:2*i+2]],'query_ids':[r['id'] for r in query[8*i:8*i+8]]} for i in range(8)])
    from bottleneck_diagnostics.output_semantics_contract_v1.contracts import _metric
    gold={k:str(_metric.final_answer(r['answer'])) for _,k,r in selected}
    save(out/'EVALUATION_SUPPORT_GOLD.json',{r['id']:gold[r['id']] for r in support})
    save(out/'EVALUATION_QUERY_GOLD.json',{r['id']:gold[r['id']] for r in query})
    from utility_prompts import templates
    save(out/'EXECUTOR_TEMPLATES.json',templates(Codec(),{'support':support,'query':query}))
    save(out/'COMPLETIONS.json',read(PREP/'assets/COMPLETIONS.json'))
    assert len({r['normalized_question_sha256'] for r in public})==80
    save(B/'DATA_AUDIT.json',{'source_revision':manifest['revision'],'corpus_sha256':pins,'historical_ids_excluded':sorted(used),'matched_source_sha256':scanned,'eligible':len(eligible),'selection':'first80 by SHA256(eval64-v1|42|normalized question), first16 support, next64 query','selection_uses_gold_or_scores':False,'semantic_paraphrase_dedup_claimed':False,'pretraining_unseen_claimed':False,'prior8_included':False,'CPU_gold_sidecars_created_after_selection':True})
    old=ROOT/'bottleneck_diagnostics/finite_menu_training_worker_20261116_v6';summary=read(old/'real_execution/EXPERIMENT_SUMMARY.json')
    paths={'initial':'initial_adapter.pt','terminal':'terminal_adapter_optimizer.pt'}
    save(B/'ADAPTER_SOURCES.json',{k:{'path':str((old/'real_execution'/n).relative_to(ROOT)),'file_sha256':sha(old/'real_execution'/n),'parameter_sha256':summary[k+'_adapter_sha256']} for k,n in paths.items()})
    assert not any(m in sys.modules for m in ('torch','transformers','peft','bitsandbytes'))
    print('PASS assets: 16 new support, 64 new query, disjoint history and normalized texts')
if __name__=='__main__':main()
