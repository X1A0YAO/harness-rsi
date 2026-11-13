"""All-row metadata/gold audit plus a frozen finite handwritten parser check."""
import ast,collections,datetime,hashlib,json,re,socket,time,unicodedata
from pathlib import Path
from score import final_answer,parse_number,score,VERSION
B=Path(__file__).resolve().parent;START=time.monotonic()
assert not (B/'RESULTS.json').exists()
assert datetime.datetime.now(datetime.timezone.utc)<datetime.datetime(2026,11,14,tzinfo=datetime.timezone.utc)
def no_network(*args,**kwargs):raise RuntimeError('Offline audit forbids networking')
socket.socket.connect=no_network;socket.getaddrinfo=no_network
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
manifest=json.loads((B/'SOURCE_MANIFEST.json').read_text())
for x in manifest['files']:assert sha(B/'sources'/x['upstream_path'])==x['sha256']
original=B/'sources/grade_school_math/dataset.py'
tree=ast.parse(original.read_text());allowed={'ANS_RE','INVALID_ANS','extract_answer','is_correct'}
nodes=[x for x in tree.body if (isinstance(x,ast.FunctionDef) and x.name in allowed) or
       (isinstance(x,ast.Assign) and any(isinstance(t,ast.Name) and t.id in allowed for t in x.targets))]
assert len(nodes)==4
ns={'re':re};exec(compile(ast.Module(body=nodes,type_ignores=[]),str(original),'exec'),ns)
fixtures=[
 ('correct','A calculation.\n#### 42',True,True),
 ('wrong','#### 43',True,False),
 ('equivalent_decimal','#### 42.0',True,True),
 ('equivalent_fraction','#### 84/2',True,True),
 ('leading_plus','#### +42',True,True),
 ('leading_zero','#### 042',True,True),
 ('negative_wrong','#### -42',True,False),
 ('multiple_markers','#### 42\n#### 43',False,False),
 ('nonfinal_marker','#### 42\nActually the answer is43.',False,False),
 ('numeric_prefix_prose','#### 42abc',False,False),
 ('units_suffix','#### 42 dollars',False,False),
 ('empty','',False,False),
 ('whitespace','   \n',False,False),
 ('no_marker','42',False,False),
 ('nan','#### NaN',False,False),
 ('infinity','#### inf',False,False),
 ('zero_denominator','#### 42/0',False,False),
 ('expression','#### 6*7',False,False),
 ('malformed_grouping','#### 4,2',False,False),
 ('malformed_decimal','#### 42..0',False,False)]
fixture_rows=[]
with (B/'fixtures.jsonl').open('x') as log:
    for label,text,valid,correct in fixtures:
        result=score(text,parse_number('42'))
        row={'label':label,'response':text,'expected_format':valid,'expected_correct':correct,
         'candidate':result,'official_compatible_correct':ns['is_correct'](text,{'answer':'#### 42'})}
        log.write(json.dumps(row)+'\n');log.flush()
        assert result['format_valid']==valid and result['numeric_correct']==correct,label
        fixture_rows.append(row)
allrows=[];groups=collections.defaultdict(list);group_values=collections.defaultdict(set);split_stats={};gold_calls=0
with (B/'gold_audit.jsonl').open('x') as log:
    for split in ('train','test'):
        source=B/'sources/grade_school_math/data'/f'{split}.jsonl'
        records=[json.loads(x) for x in source.read_text().splitlines() if x]
        answer_types=collections.Counter()
        for i,record in enumerate(records):
            assert time.monotonic()-START<55
            assert set(record)=={'question','answer'} and isinstance(record['question'],str) and record['question'].strip()
            norm=' '.join(unicodedata.normalize('NFKC',record['question']).split())
            group=hashlib.sha256(norm.encode()).hexdigest();identifier=f'gsm8k/{split}/{i:05d}'
            official=ns['extract_answer'](record['answer']);value=final_answer(record['answer']);gold_calls+=2
            assert value is not None and value==parse_number(official),'Gold dialect/official parser mismatch'
            answer_types['integer' if value.denominator==1 else 'noninteger']+=1
            row={'id':identifier,'source_split':split,'line_index':i,'group_hash':group,
             'question_sha256':hashlib.sha256(record['question'].encode()).hexdigest(),
             'question_characters':len(record['question']),'gold_parsers_agree':True,
             'gold_answer_sha256':hashlib.sha256(record['answer'].encode()).hexdigest()}
            allrows.append(row);groups[group].append(row);group_values[group].add(str(value));log.write(json.dumps(row)+'\n')
        split_stats[split]={'rows':len(records),'gold_value_types':dict(answer_types)}
conflicts={h:sorted(values) for h,values in group_values.items() if len(values)>1}
assert not conflicts,'Conflicting gold labels in identical normalized question groups; stop'
cross={h for h,g in groups.items() if len({x['source_split'] for x in g})>1}
within=[{'group_hash':h,'ids':[x['id'] for x in g]} for h,g in groups.items() if len(g)>1]
ordered={split:sorted(h for h,g in groups.items() if h not in cross and all(x['source_split']==split for x in g)) for split in ('train','test')}
allocation={};offsets={'train':0,'test':0}
for name,source,count in [('pilot','train',16),('train','train',64),('dev','train',16),('transfer_support','train',16),
                          ('iid_query','test',32),('transfer_query','test',32)]:
    pos=offsets[source];chosen=ordered[source][pos:pos+count];assert len(chosen)==count
    allocation[name]=[{'group_hash':h,'ids':[x['id'] for x in groups[h]],'source_split':source} for h in chosen]
    offsets[source]+=count
selected=[h for values in allocation.values() for h in (x['group_hash'] for x in values)]
assert len(selected)==len(set(selected))==176
with (B/'CANDIDATE_SPLITS.json').open('x') as f:json.dump({'status':'METADATA_ONLY_NOT_MODEL_AUTHORIZATION',
 'revision':manifest['revision'],'selection':'Sorted SHA256(NFKC whitespace-normalized question); exclude cross-official-split groups',
 'splits':allocation,'OOD_claim':False,'score_based_selection':False},f,indent=2)
result={'status':'PASS_CPU_SEMANTIC_ANSWER_CANDIDATE_AUDIT','source_revision':manifest['revision'],
 'source_manifest_sha256':sha(B/'SOURCE_MANIFEST.json'),'official_dataset_py_sha256':sha(original),
 'source_rows':len(allrows),'unique_question_groups':len(groups),'source_splits':split_stats,
 'duplicate_groups':within,'conflicting_gold_groups':len(conflicts),'cross_source_split_groups':len(cross),'candidate_groups':176,
 'unused_eligible_groups':sum(map(len,ordered.values()))-176,'candidate_metric_version':VERSION,
 'fixture_cases':len(fixtures),'fixtures_passed':len(fixture_rows),
 'fixture_metric_disagreements':sum(x['candidate']['numeric_correct']!=x['official_compatible_correct'] for x in fixture_rows),
 'CPU_parser_calls':{'gold_official_extract':gold_calls//2,'gold_candidate_final':gold_calls//2,
 'gold_official_number_normalization':gold_calls//2,'fixture_candidate_score':len(fixtures),
 'fixture_target_number_parse':len(fixtures),'fixture_official_is_correct':len(fixtures),
 'fixture_nested_official_extract':2*len(fixtures),'counts_are_named_invocations_not_Executor_rewards':True},
 'counts':{'model_loads':0,'tokenizer_loads':0,'Executor_calls':0,'GPU_calls':0,'training_updates':0,'paid_API_calls':0},
 'elapsed_seconds':time.monotonic()-START,'data_outputs_sha256':{n:sha(B/n) for n in ('fixtures.jsonl','gold_audit.jsonl','CANDIDATE_SPLITS.json')},
 'source_sha256':{n:sha(B/n) for n in ('PLAN.md','acquire.py','audit.py','score.py','run.sh')},
 'limitations':'No model scores, reasoning validity, official family OOD, novel benchmark, pretraining decontamination or learned Harness transfer.'}
with (B/'RESULTS.json').open('x') as f:json.dump(result,f,indent=2)
assert sum(p.stat().st_size for p in B.rglob('*') if p.is_file())<=16*1024**2
print(json.dumps(result,indent=2))
