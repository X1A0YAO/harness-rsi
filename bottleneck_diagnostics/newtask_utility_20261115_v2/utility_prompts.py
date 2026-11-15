"""Frozen segmented prompts; no result-dependent length repair."""
from utility_common import setup,H0,H1,digest
setup()
from bottleneck_diagnostics.output_semantics_contract_v1.contracts import CATALOGUE
RULE='Return only the computed numerical value as an ASCII integer, decimal, or fraction. Do not output explanation, labels, units, hash signs, or placeholders.'
SYSTEM='Solve the given math problem. Do not use external tools.'
EXAMPLES=('<|im_start|>user\nWhat is 2 + 3? Return only the numerical value.<|im_end|>\n<|im_start|>assistant\n5<|im_end|>\n'
 '<|im_start|>user\nWhat is 6 times 7? Return only the numerical value.<|im_end|>\n<|im_start|>assistant\n42<|im_end|>\n')
SLOT='__UTILITY_SLOT_f81c__';DRAFT='__UTILITY_DRAFT_a428__'
def templates(codec,data):
    out={};instructions={k:list(codec.encode(v[1])) for k,v in CATALOGUE.items()}
    for phase in ('support','query'):
        for row in data[phase]:
            question=row['question']
            if any(x in question for x in (SLOT,DRAFT)+tuple(codec.special_text)):raise RuntimeError('Question/control collision')
            body='QUESTION:\n'+question+'\n\nGUIDANCE:\n'+SLOT+'\n\nEnd with one final line: #### <number>. No text after it.'
            a,b=codec.chat(SYSTEM,body).split(SLOT);draft=[list(codec.encode(x)) for x in (a,b)]
            body='QUESTION:\n'+question+'\n\nDRAFT:\n'+DRAFT+'\n\nREVIEW GUIDANCE:\n'+SLOT+'\n\n'+RULE
            system=SYSTEM+' '+RULE;chat=codec.chat(system,body);boundary='<|im_start|>system\n'+system+'<|im_end|>\n'
            if not chat.startswith(boundary):raise RuntimeError('Chat boundary')
            chat=boundary+EXAMPLES+chat[len(boundary):];a,tail=chat.split(DRAFT);b,c=tail.split(SLOT)
            review=[list(codec.encode(x)) for x in (a,b,c)]
            mx_d=sum(map(len,draft))+max(len(v) for k,v in instructions.items() if k.startswith('DRAFT_'))
            mx_r=sum(map(len,review))+512+max(len(v) for k,v in instructions.items() if k.startswith('REVIEW_'))
            if max(mx_d,mx_r)>2048:raise RuntimeError('CPU prompt envelope exceeded; no replacement')
            out[row['id']]={'phase':'initial' if phase=='support' else 'query','draft_pieces':draft,'review_pieces':review,'max_draft_input':mx_d,'max_review_input':mx_r}
    return {'tasks':out,'instructions':instructions,'H0':H0,'H1':H1}
def executor_ids(frozen,key,ops,stage,draft=()):
    t=frozen['tasks'][key];slot='draft_instruction' if stage=='draft' else 'review_instruction';instruction=frozen['instructions'][ops[slot]]
    p=t['draft_pieces'] if stage=='draft' else t['review_pieces']
    value=p[0]+instruction+p[1] if stage=='draft' else p[0]+list(draft)+p[1]+instruction+p[2]
    if not 1<=len(value)<=2048 or len(draft)>512:raise RuntimeError('Actual input cap; no resize')
    return value
def safe_prefix(codec,ids,n):
    for end in range(min(n,len(ids)),-1,-1):
        text=codec.decode(ids[:end])
        if '\ufffd' not in text:return text
    raise RuntimeError('No UTF8 prefix')
def feedback(codec,data,observations):
    if [r['task_id'] for r in observations]!=[r['id'] for r in data['support']]:raise PermissionError('Only ordered H0 support feedback')
    return [{'id':task['id'],'question_prefix':safe_prefix(codec,list(codec.encode(task['question'])),64),
      'parent_final_prefix':safe_prefix(codec,r['review']['result']['kept_ids'],16),
      'strict':r['review']['answer_interface']['accepted'],'numeric_correct':r['review']['metric']['numeric_correct']} for task,r in zip(data['support'],observations)]
def proposer_ids(codec,shared,slot):
    items=[(k,text) for k,(owner,text) in CATALOGUE.items() if owner==slot]
    body=('Choose exactly one allowed operation ID for TARGET SLOT. Return only that ID. Do not answer an example question. '
      'The executable instruction is fixed by the controller.\nALLOWED OPERATION IDS:\n'+'\n'.join(k for k,_ in items)+
      '\nOPERATION MEANINGS IN THE SAME ORDER:\n'+'\n'.join(t for _,t in items)+'\nPARENT DRAFT:\n'+CATALOGUE[H0['draft_instruction']][1]+
      '\nPARENT REVIEW:\n'+CATALOGUE[H0['review_instruction']][1]+'\nSUPPORT FEEDBACK:\n'+
      __import__('json').dumps(shared,ensure_ascii=True,separators=(',',':'))+'\nTARGET SLOT: '+slot+'\nReturn only the operation ID.')
    ids=list(codec.encode(codec.chat('Improve reusable answering instructions. Do not solve an individual example.',body)))
    if not 1<=len(ids)<=2048:raise RuntimeError('Proposer input over2048; no runtime shrinking')
    return ids
