"""CPU-only construction of a pending 16-request interface probe."""
import json
from pathlib import Path
from contracts import CATALOGUE
ROOT=Path(__file__).resolve().parents[2]
OLD=ROOT/'bottleneck_diagnostics/format_proposer_probe_v1'
VALUE_RULE=('Return only the computed numerical value as an ASCII integer, decimal, or fraction. '
 'Do not output explanation, labels, units, hash signs, or placeholders.')

def prepare(tokenizer):
    encode=lambda s:tokenizer.encode(s,add_special_tokens=False).ids
    old=json.loads((OLD/'real_execution_20261114/prepared_requests.json').read_text())
    contracts=json.loads((OLD/'real_execution_20261114/prompt_contracts.json').read_text())
    planned=[];diffs=[]
    def add(source,ids,axis,arm):
        q=json.loads(json.dumps(source));q['receipt']=len(planned);q['input_ids']=list(ids);q['max_new_tokens']=64
        q['metadata']={**q['metadata'],'axis':axis,'arm':arm};planned.append(q)
    for i in range(4):
        source=old[2*i];contract=next(c for c in contracts if c['axis']=='A' and c['task_id']==source['metadata']['task_id'])
        tail=contract['old_tail'];old_rule='End with one final line: #### <number>. No text after it.'
        assert tail.count(old_rule)==1
        tail_ids=encode(tail);assert source['input_ids'][-len(tail_ids):]==tail_ids
        prefix=source['input_ids'][:-len(tail_ids)];new_tail=tail.replace(old_rule,VALUE_RULE,1)
        add(source,source['input_ids'],'A','F0');add(source,prefix+encode(new_tail),'A','VALUE')
        diffs.append({'axis':'A','task_id':source['metadata']['task_id'],'unchanged_prefix_ids':prefix,
          'old_tail':tail,'new_tail':new_tail,'only_output_rule_changed':True})
    for i in range(4):
        source=old[9+2*i];m=source['metadata'];slot=m['slot']
        contract=next(c for c in contracts if c['axis']=='B' and c['candidate']==m['candidate'] and c['slot']==slot)
        first=contract['new_first_static_piece'];prefix=encode(first)
        assert source['input_ids'][:len(prefix)]==prefix
        left,header=first.split('<|im_start|>user\n',1)
        assert header.endswith('PARENT DRAFT:\n')
        menu='\n'.join(k+': '+text for k,(s,text) in CATALOGUE.items() if s==slot)
        replacement=('Choose exactly one allowed operation ID for TARGET SLOT. Return only that ID. '
          'Do not answer an example question. The executable instruction is fixed by the controller.\n'
          'ALLOWED OPERATIONS:\n'+menu+'\nPARENT DRAFT:\n')
        changed=left+'<|im_start|>user\n'+replacement
        add(source,source['input_ids'],'B','FREE_TEXT');add(source,encode(changed)+source['input_ids'][len(prefix):],'B','OP_ID')
        diffs.append({'axis':'B','candidate':m['candidate'],'slot':slot,'old_first_piece':first,'new_first_piece':changed,
          'unchanged_remaining_ids':source['input_ids'][len(prefix):],'same_historical_stream':source['stream_id']})
    assert len(planned)==16 and all(1<=len(q['input_ids'])<=2048 for q in planned)
    assert sum(q['max_new_tokens'] for q in planned)==1024
    return planned,diffs
