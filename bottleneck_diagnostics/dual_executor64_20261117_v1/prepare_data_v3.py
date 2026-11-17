"""CPU preparation: source verification, conservative old-ID exclusion and split sealing."""
import ast,gzip,json,os,random,re,tarfile,time
from pathlib import Path
from fm_common import B,ROOT,ASSETS,read,save,sha,digest,setup
PAT=re.compile(rb'gsm8k/train/(\d{1,5})(?!\d)')
def main():
    started=time.time();ASSETS.mkdir(exist_ok=False)
    source=ROOT/'overnight_exploration_20261113/gsm8k_candidate_v1/sources/grade_school_math/data/train.jsonl'
    assert sha(source)=='17f347dc51477c50d4efb83959dbb7c56297aba886e5544ee2aaed3024813465'
    old_ids=set();files=[];archive_errors=[]
    def consume(data):old_ids.update(int(x) for x in PAT.findall(data))
    for parent in (ROOT/'bottleneck_diagnostics',ROOT/'overnight_exploration_20261113',ROOT/'overnight_exploration_20261114'):
        if not parent.exists():continue
        for directory,dirs,names in os.walk(parent):
            dirs[:]=[d for d in dirs if d not in ('sources','__pycache__','.git','node_modules','site-packages') and not d.startswith('.venv') and Path(directory)/d!=B]
            for name in names:
                p=Path(directory)/name
                if p.parent.name=='gsm8k_candidate_v1' and name in ('fixtures.jsonl','gold_audit.jsonl','gold_audit.jsonl.gz'):continue
                if p.suffix not in ('.json','.jsonl','.md','.log','.py','.csv','.txt','.gz'):continue
                if p.stat().st_size>64*1024**2 and not name.endswith('.tar.gz'):continue
                try:
                    if name.endswith('.tar.gz'):
                        with tarfile.open(p,'r:gz') as tar:
                            for m in tar:
                                if m.isfile() and not ('gsm8k_candidate_v1' in m.name and Path(m.name).name in ('fixtures.jsonl','gold_audit.jsonl')) and m.size<5*1024**2 and Path(m.name).suffix in ('.json','.jsonl','.md','.log','.py','.csv','.txt'):
                                    consume(tar.extractfile(m).read())
                    elif p.suffix=='.gz':
                        with gzip.open(p,'rb') as f:consume(f.read(64*1024**2))
                    else:consume(p.read_bytes())
                    files.append({'path':p.relative_to(ROOT).as_posix(),'sha256':sha(p)})
                except (OSError,tarfile.TarError,EOFError) as exc:archive_errors.append({'path':str(p.relative_to(ROOT)),'error':type(exc).__name__})
    if archive_errors:raise RuntimeError('Unverified history archive, cannot claim old-ID exclusion: '+str(archive_errors))
    raw=[json.loads(x) for x in source.read_text().splitlines()]
    norm=lambda s:' '.join(s.casefold().split())
    seen={norm(raw[i]['question']) for i in old_ids if 0<=i<len(raw)}
    eligible=[i for i,t in enumerate(raw) if i not in old_ids and norm(t['question']) not in seen]
    chosen=random.Random(20261117).sample(eligible,112)
    assert len({norm(raw[i]['question']) for i in chosen})==112
    setup();from bottleneck_diagnostics.output_semantics_contract_v1.contracts import _metric
    def task(i):return {'id':f'gsm8k/train/{i:05d}','question':raw[i]['question']}
    data={'evaluation_query':[task(i) for i in chosen[:64]],'evaluation_support':[task(i) for i in chosen[64:96]],'train_development':[task(i) for i in chosen[96:]]}
    for k,tasks in data.items():
        gold={t['id']:str(_metric.final_answer(raw[int(t['id'].split('/')[-1])]['answer'])) for t in tasks}
        assert all(v!='None' for v in gold.values());save(ASSETS/(k.upper()+'_GOLD.json'),gold)
    save(ASSETS/'DATA.json',data)
    episodes=[]
    for ep in range(8):
        episodes.append({'episode':ep,'query_ids':[r['id'] for r in data['evaluation_query'][ep*8:ep*8+8]],'support_ids':{ex:[r['id'] for r in data['evaluation_support'][ep*4+ei*2:ep*4+ei*2+2]] for ei,ex in enumerate(('qwen','glm'))}})
    save(ASSETS/'EPISODES.json',episodes)
    save(ASSETS/'TRAIN_SCHEDULE.json',[{'group':i,'episode':i//2,'executor':('qwen','glm')[i%2],'task_id':data['train_development'][i]['id']} for i in range(16)])
    old=B.parent/'finite_menu_training_worker_20261116_v6'
    for name in ('MODEL_SPEC.json',):save(B/name,read(old/name))
    save(ASSETS/'COMPLETIONS.json',read(old/'assets/COMPLETIONS.json'))
    spec=read(B/'MODEL_SPEC.json')
    os.environ['CUDA_VISIBLE_DEVICES']='';os.environ['HF_HUB_OFFLINE']='1';os.environ['TRANSFORMERS_OFFLINE']='1'
    from probe_runtime import load_codec
    torch,codec=load_codec(spec,cpu=True)
    from utility_prompts import templates
    t=templates(codec,{'support':data['train_development']+data['evaluation_support'],'query':data['evaluation_query']});save(ASSETS/'EXECUTOR_TEMPLATES.json',t)
    saved=read(B.parent/'eval64_frozen_20261116_v3/ADAPTER_SOURCES.json')['terminal'];assert sha(ROOT/saved['path'])==saved['file_sha256'];save(B/'INITIAL_CHECKPOINT.json',dict(saved,origin='v6 terminal after6 actual updates; not base; new optimizer history empty'))
    save(B/'DATA_AUDIT.json',{'status':'PASS','source_sha256':sha(source),'source_revision':'3101c7d5072418e28b9008a6636bde82a006892c','seed':20261117,'corpus_count':len(raw),'history_scan_files':len(files),'excluded_old_ID_count':len(old_ids),'eligible_count':len(eligible),'selected_indices':chosen,'unique_questions':112,'query_support_train_disjoint':True,'query64_not_used_in_previous_scan':True,'source_full_corpus_exclusions':['gsm8k_candidate_v1/sources','fixtures.jsonl','gold_audit.jsonl.gz'],'scan_error_count':0,'history_files':files,'seconds':time.time()-started,'GPU_initialized':torch.cuda.is_initialized(),'new_API_calls':0})
    print(json.dumps({'status':'PASS_DATA_CPU','old_IDs':len(old_ids),'eligible':len(eligible),'selected':112,'history_files':len(files),'seconds':time.time()-started,'GPU_initialized':torch.cuda.is_initialized()}))
if __name__=='__main__':main()
