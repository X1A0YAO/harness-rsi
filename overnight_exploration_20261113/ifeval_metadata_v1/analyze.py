"""Stdlib JSON/AST metadata audit only. Never imports the upstream verifier."""
import ast,collections,csv,datetime,hashlib,itertools,json,re,time,unicodedata
from pathlib import Path
B=Path(__file__).resolve().parent;SRC=B/'sources';START=time.monotonic()
assert not (B/'RESULTS.json').exists()
assert datetime.datetime.now(datetime.timezone.utc)<datetime.datetime(2026,11,14,tzinfo=datetime.timezone.utc)
manifest=json.loads((B/'SOURCE_MANIFEST.json').read_text())
assert manifest['status']=='PASS_SOURCE_ACQUISITION_ONLY'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
for r in manifest['files']:
    p=SRC/r['upstream_path'];assert p.stat().st_size==r['bytes'] and sha(p)==r['sha256']
def dump(name,value):
    with (B/name).open('x',encoding='utf-8') as f:json.dump(value,f,indent=2,ensure_ascii=False)
REG=ast.parse((SRC/'instruction_following_eval/instructions_registry.py').read_text())
constants={}
def string(node):
    if isinstance(node,ast.Constant) and isinstance(node.value,str):return node.value
    if isinstance(node,ast.Name):return constants[node.id]
    if isinstance(node,ast.BinOp) and isinstance(node.op,ast.Add):return string(node.left)+string(node.right)
    raise ValueError('Unsupported registry key syntax')
registry={}
for node in REG.body:
    if isinstance(node,ast.Assign) and len(node.targets)==1 and isinstance(node.targets[0],ast.Name):
        name=node.targets[0].id
        if isinstance(node.value,ast.Constant) and isinstance(node.value.value,str):constants[name]=node.value.value
        elif name=='INSTRUCTION_DICT':
            assert isinstance(node.value,ast.Dict)
            for k,v in zip(node.value.keys,node.value.values):
                assert isinstance(v,ast.Attribute) and isinstance(v.value,ast.Name) and v.value.id=='instructions'
                registry[string(k)]=v.attr
assert registry
code=ast.parse((SRC/'instruction_following_eval/instructions.py').read_text());classes={}
for cls in code.body:
    if not isinstance(cls,ast.ClassDef):continue
    builds=[f for f in cls.body if isinstance(f,ast.FunctionDef) and f.name=='build_description']
    if not builds:continue
    f=builds[0];pos=f.args.posonlyargs+f.args.args
    defaults=[None]*(len(pos)-len(f.args.defaults))+f.args.defaults
    items=list(zip(pos,defaults))+list(zip(f.args.kwonlyargs,f.args.kw_defaults))
    names={a.arg for a,d in items if a.arg!='self'}
    required={a.arg for a,d in items if a.arg!='self' and d is None}
    rng_calls=sorted({x.func.attr for x in ast.walk(cls) if isinstance(x,ast.Call) and isinstance(x.func,ast.Attribute)
        and isinstance(x.func.value,ast.Name) and x.func.value.id=='random'})
    classes[cls.name]={'build_args':names,'required':required,'has_kwargs':f.args.kwarg is not None,'random_calls':rng_calls}
data_path=SRC/'instruction_following_eval/data/input_data.jsonl'
rows=[json.loads(x) for x in data_path.read_text().splitlines() if x.strip()]
assert rows and all(set(x)=={'key','prompt','instruction_id_list','kwargs'} for x in rows)
keys=set();family_count=collections.Counter();instruction_count=collections.Counter();grouped={};exclusions=[];warnings=[]
null_fields=[];missing_args=[];unknown_args=[];none_defaults_used=[]
for r in rows:
    key=r['key'];assert type(key) is int and key not in keys;keys.add(key)
    assert isinstance(r['prompt'],str) and r['prompt'].strip()
    ids=r['instruction_id_list'];kwargs=r['kwargs']
    assert isinstance(ids,list) and ids and len(ids)==len(kwargs) and all(isinstance(x,str) and x in registry for x in ids)
    assert all(isinstance(x,dict) for x in kwargs)
    fam=sorted({x.split(':')[0] for x in ids});family_count.update(fam);instruction_count.update(ids)
    reasons=[]
    if re.search(r'https?://|www\.',r['prompt'],re.I):reasons.append('URL_in_prompt')
    for ident,kw in zip(ids,kwargs):
        cls=classes[registry[ident]]
        if cls['required']-set(kw):missing_args.append({'key':key,'instruction':ident,'missing':sorted(cls['required']-set(kw))})
        if not cls['has_kwargs'] and set(kw)-cls['build_args']:unknown_args.append({'key':key,'instruction':ident,'unknown':sorted(set(kw)-cls['build_args'])})
        for k,v in kw.items():
            if v is None:null_fields.append({'key':key,'instruction':ident,'field':k})
        if cls['random_calls'] and cls['build_args']-set(kw):none_defaults_used.append({'key':key,'instruction':ident,'omitted':sorted(cls['build_args']-set(kw))})
        if ident=='length_constraints:number_words':
            n=kw.get('num_words');relation=kw.get('relation')
            assert type(n) is int and n>=0 and relation in ('at least','less than'),(key,kw)
            if relation=='at least' and n>200:reasons.append('minimum_word_requirement_gt_200')
    norm=' '.join(unicodedata.normalize('NFKC',r['prompt']).casefold().split())
    gid=hashlib.sha256(norm.encode()).hexdigest()
    group=grouped.setdefault(gid,{'group_hash':gid,'rows':[],'families':set(),'reasons':set(),'metadata':set(),'order':hashlib.sha256(('harness-rsi-ifeval-metadata-v1|'+norm).encode()).hexdigest()})
    group['rows'].append(key);group['families'].update(fam);group['reasons'].update(reasons)
    group['metadata'].add(json.dumps([ids,kwargs],sort_keys=True))
    if reasons:exclusions.append({'key':key,'reasons':sorted(set(reasons))})
assert not missing_args and not unknown_args,{'missing':missing_args[:3],'unknown':unknown_args[:3]}
duplicates=[]
for g in grouped.values():
    if len(g['rows'])>1:duplicates.append({'group_hash':g['group_hash'],'keys':g['rows'],'metadata_variants':len(g['metadata'])})
    if len(g['metadata'])>1:g['reasons'].add('duplicate_group_metadata_variants')
eligible=[g for g in grouped.values() if not g['reasons']];eligible.sort(key=lambda g:g['order'])
families=sorted(family_count);adj={f:set() for f in families}
for g in grouped.values():
    for a,b in itertools.combinations(g['families'],2):adj[a].add(b);adj[b].add(a)
components=[];unseen=set(families)
while unseen:
    stack=[min(unseen)];component=set()
    while stack:
        f=stack.pop()
        if f in component:continue
        component.add(f);unseen.discard(f);stack.extend(adj[f]-component)
    components.append(sorted(component))
availability=[]
for f in families:
    out=[g for g in eligible if f in g['families']];inside=[g for g in eligible if f not in g['families']]
    availability.append({'family':f,'eligible_OOD_groups':len(out),'eligible_non_OOD_groups':len(inside),
       'meets_48_OOD_128_non_OOD':len(out)>=48 and len(inside)>=128,
       'OOD_groups_also_containing_familiar_families':sum(len(g['families'])>1 for g in out)})
candidates=[x['family'] for x in availability if x['meets_48_OOD_128_non_OOD']]
selected=candidates[0] if candidates else None;splits={};used=set()
if selected:
    inside=[g for g in eligible if selected not in g['families']];out=[g for g in eligible if selected in g['families']]
    def take(name,pool,n):
        chosen=pool[:n];del pool[:n]
        assert len(chosen)==n
        splits[name]=[{'group_hash':g['group_hash'],'keys':sorted(g['rows']),'families':sorted(g['families'])} for g in chosen]
        for g in chosen:assert g['group_hash'] not in used;used.add(g['group_hash'])
    for name,n in [('pilot',16),('train',64),('dev',16),('iid_query',32)]:take(name,inside,n)
    for name,n in [('transfer_support',16),('ood_query',32)]:take(name,out,n)
    assert all(selected not in g['families'] for name in ('pilot','train','dev','iid_query') for g in splits[name])
    assert all(selected in g['families'] for name in ('transfer_support','ood_query') for g in splits[name])
split_payload={'status':'CANDIDATE_METADATA_SPLIT_NOT_EXPERIMENT_AUTHORIZATION' if selected else 'NO_SPLIT_CAPACITY',
 'selected_held_out_family':selected,'selection_rule':'Lexicographically first eligible family; fixed SHA256 group order',
 'data_sha256':sha(data_path),'revision':manifest['revision'],'splits':splits,
 'unused_eligible_group_keys':[sorted(g['rows']) for g in eligible if g['group_hash'] not in used],
 'limits':'Named family absent from train, but OOD prompts may include familiar families; not a pretraining-contamination guarantee.'}
dump('CANDIDATE_SPLITS.json',split_payload);dump('EXCLUSIONS.json',exclusions)
with (B/'metadata_index.csv').open('x',newline='',encoding='utf-8') as f:
    w=csv.writer(f);w.writerow(['key','prompt_group_hash','families','candidate_eligible','exclusion_reasons'])
    for g in sorted(grouped.values(),key=lambda g:min(g['rows'])):
        for key in sorted(g['rows']):w.writerow([key,g['group_hash'],';'.join(sorted(g['families'])),int(not g['reasons']),';'.join(sorted(g['reasons']))])
assert time.monotonic()-START<170
result={'status':'PASS_METADATA_ONLY','raw_records':len(rows),'unique_prompt_groups':len(grouped),
 'duplicate_groups':duplicates,'registered_instruction_types':len(registry),'observed_instruction_types':len(instruction_count),
 'families':dict(sorted(family_count.items())),'instruction_counts':dict(sorted(instruction_count.items())),
 'eligible_groups':len(eligible),'excluded_records':len(exclusions),'exclusion_reason_counts':dict(collections.Counter(x for r in exclusions for x in r['reasons'])),
 'null_argument_fields':null_fields,'missing_required_build_args':missing_args,'unknown_build_args':unknown_args,
 'random_checker_omitted_build_args':none_defaults_used,
 'family_graph_components':components,'family_availability':availability,'selected_family':selected,
 'candidate_split_group_counts':{k:len(v) for k,v in splits.items()},'retained_unused_eligible_groups':len(eligible)-len(used),
 'input_sha256':{'SOURCE_MANIFEST.json':sha(B/'SOURCE_MANIFEST.json')},
 'data_sha256':{n:sha(B/n) for n in ('CANDIDATE_SPLITS.json','EXCLUSIONS.json','metadata_index.csv')},
 'source_sha256':sha(Path(__file__)),'plan_sha256':sha(B/'PLAN.md'),
 'elapsed_seconds':time.monotonic()-START,'counts':{'model_calls':0,'GPU_calls':0,'training_updates':0,'verifier_calls':0,'upstream_modules_executed':0,'paid_API_calls':0},
 'limitations':['Static schema/AST only, verifier and dependencies not validated.','Word/URL subset is not full IFEval.',
 'Candidate split capacity does not prove task learnability or transfer.','No tokenizer/input-length gate performed.','Family co-occurrence prevents conflating single-family holdout with wholly disjoint family sets.']}
dump('RESULTS.json',result)
print(json.dumps({k:result[k] for k in ('status','raw_records','unique_prompt_groups','registered_instruction_types','observed_instruction_types','families','eligible_groups','excluded_records','exclusion_reason_counts','family_graph_components','family_availability','selected_family','candidate_split_group_counts','random_checker_omitted_build_args','null_argument_fields')},indent=2))
