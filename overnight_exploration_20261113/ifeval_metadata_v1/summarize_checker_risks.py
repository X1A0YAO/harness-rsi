import ast,hashlib,json
from pathlib import Path
B=Path(__file__).resolve().parent;S=B/'sources'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
manifest=json.loads((B/'SOURCE_MANIFEST.json').read_text())
for x in manifest['files']:assert sha(S/x['upstream_path'])==x['sha256']
result=json.loads((B/'RESULTS.json').read_text());assert result['status']=='PASS_METADATA_ONLY'
for n,h in result['data_sha256'].items():assert sha(B/n)==h
tree=ast.parse((S/'instruction_following_eval/instructions.py').read_text());findings=[]
for cls in tree.body:
    if not isinstance(cls,ast.ClassDef):continue
    for node in ast.walk(cls):
        if isinstance(node,ast.ExceptHandler) and isinstance(node.type,ast.Attribute) and isinstance(node.type.value,ast.Name) and node.type.value.id=='langdetect' and node.type.attr=='LangDetectException':
            last=node.body[-1]
            if isinstance(last,ast.Return) and isinstance(last.value,ast.Constant) and last.value.value is True:
                findings.append({'class':cls.name,'except_line':node.lineno,'return_true_line':last.lineno})
registry={'ResponseLanguageChecker':'language:response_language','CapitalLettersEnglishChecker':'change_case:english_capital',
          'LowercaseLettersEnglishChecker':'change_case:english_lowercase'}
assert all(x['class'] in registry for x in findings)
for x in findings:x['instruction_id']=registry[x['class']]
bad={x['instruction_id'] for x in findings}
splits=json.loads((B/'CANDIDATE_SPLITS.json').read_text())['splits']
selected={key for name in ('transfer_support','ood_query') for g in splits[name] for key in g['keys']}
data=[json.loads(x) for x in (S/'instruction_following_eval/data/input_data.jsonl').read_text().splitlines()]
affected=sorted(r['key'] for r in data if r['key'] in selected and bad.intersection(r['instruction_id_list']))
payload={'status':'STATIC_SOURCE_RISK_ONLY','findings':findings,'selected_OOD_support_items':len(selected),
 'items_with_these_checkers':len(affected),'affected_keys':affected,
 'source_manifest_sha256':sha(B/'SOURCE_MANIFEST.json'),'candidate_split_sha256':sha(B/'CANDIDATE_SPLITS.json'),
 'source_sha256':sha(Path(__file__)),'verifier_calls':0,'model_calls':0,
 'limitation':'Exception branches verified statically. No actual detector exception, verifier exploit rate or model reward hacking measured.'}
with (B/'STATIC_RISK_COUNTS.json').open('x') as f:json.dump(payload,f,indent=2)
print(json.dumps(payload,indent=2))
