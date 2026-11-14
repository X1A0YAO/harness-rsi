"""Precompute both interventions from immutable historical inputs, before loading."""
import json
from probe_common import B,OLD,digest,freeze,read,rows,setup_paths
setup_paths()
from protocol import Registry,Catalog,Renderer
from feedback import FeedbackRenderer

class SupportOnly(Registry):
    def __init__(self):super().__init__();self.query=()

class DeletedSentence(FeedbackRenderer):
    def __init__(self,codec,registry,sentence):super().__init__(codec,registry);self.sentence=sentence
    def layout(self,name,correctness):
        pieces,caps=super().layout(name,correctness);pieces=list(pieces)
        if pieces[0].count(self.sentence)!=1:raise RuntimeError('Actor sentence boundary')
        original=pieces[0];pieces[0]=original.replace(self.sentence,'',1)
        if pieces[0].count('\n')!=original.count('\n'):raise RuntimeError('Separator changed')
        return pieces,caps

def prepare(codec,design):
    registry=SupportOnly();catalog=Catalog(registry);base=Renderer(codec)
    actor=FeedbackRenderer(codec,registry)
    deleted=DeletedSentence(codec,registry,design['proposer_axis']['P1_delete_exact_header_sentence'])
    historic=rows(OLD/'gpu_execution/flow/requests.jsonl');by_id={q['receipt']:q for q in historic}
    events=rows(OLD/'gpu_execution/flow/events.jsonl')
    results={e['receipt']:e['result'] for e in events if e['event']=='generation_result'}
    contexts=[e for e in rows(OLD/'gpu_execution/backend_trace.jsonl') if e['event']=='shared_context']
    if len(contexts)!=1:raise RuntimeError('Historical shared context count')
    context=contexts[0]['context'];shared=freeze(context)
    if tuple(x['task_id'] for x in context['feedback'])!=registry.support:raise RuntimeError('Feedback task scope')
    planned=[];checks=[]
    def add(ids,role,metadata,stream=None):
        q={'receipt':len(planned),'role':role,'phase':'initial','task_ids':list(registry.support) if role=='proposer' else [metadata['task_id']],
          'input_ids':list(ids),'max_new_tokens':64 if role=='proposer' else 512,'metadata':metadata,'stream_id':stream,
          'policy':{'sample':role=='proposer','temperature':1,'top_p':1,'top_k':0,'eos_id':codec.eos_id,
            'suppress_ids':sorted(codec.special_ids-{codec.eos_id})}}
        if not 1<=len(ids)<=2048 or any(not codec.valid_id(x) for x in ids):raise RuntimeError('Prompt cap/IDs')
        planned.append(q)
    for frozen in design['format_axis']['fixed_historical_drafts']:
        key=frozen['task_id'];draft=tuple(results[frozen['draft_receipt']]['kept_ids'])
        if digest(list(draft))!=frozen['draft_kept_ids_sha256']:raise RuntimeError('Historical draft changed')
        task=catalog.public_task(key,'initial');pieces=base.pieces(task,'review')
        prefix=pieces[0]+draft+pieces[1]+base.parent.review_instruction
        original=prefix+pieces[2]
        if list(original)!=by_id[frozen['review_receipt']]['input_ids'] or digest(list(original))!=frozen['F0_review_prompt_ids_sha256']:
            raise RuntimeError('F0 original IDs do not reproduce')
        tail=codec.decode(pieces[2]);f0=design['format_axis']['F0'];f1=design['format_axis']['F1']
        if tail.count(f0)!=1 or tuple(codec.encode(tail))!=pieces[2]:raise RuntimeError('Format static tail boundary')
        changed=tail.replace(f0,f1,1);alternative=prefix+tuple(codec.encode(changed))
        if alternative[:len(prefix)]!=original[:len(prefix)]:raise RuntimeError('Nonintervention prefix changed')
        checks.append({'axis':'A','task_id':key,'prefix_ids_sha256':digest(list(prefix)),
          'old_tail':tail,'new_tail':changed,'F0_ids_sha256':digest(list(original)),'F1_ids_sha256':digest(list(alternative))})
        for arm,ids in (('F0',original),('F1',alternative)):
            add(ids,'executor',{'axis':'A','arm':arm,'task_id':key,'draft_receipt':frozen['draft_receipt']})
    for pair in design['proposer_axis']['paired_streams']:
        slot=pair['slot'];original=actor.proposer(shared,slot);alternative=deleted.proposer(shared,slot)
        if list(original)!=by_id[pair['historical_receipt']]['input_ids'] or digest(list(original))!=pair['prompt_ids_sha256']:
            raise RuntimeError('P0 original IDs do not reproduce')
        flags=[x['numeric_correct'] for x in context['feedback']]
        old_p,old_c=actor.layout(slot,flags);new_p,new_c=deleted.layout(slot,flags)
        sentence=design['proposer_axis']['P1_delete_exact_header_sentence']
        if old_c!=new_c or old_p[1:]!=new_p[1:] or old_p[0].replace(sentence,'',1)!=new_p[0]:raise RuntimeError('Actor intervention leaked')
        checks.append({'axis':'B','candidate':pair['candidate'],'slot':slot,'shared_context_sha256':digest(context),
          'old_first_static_piece':old_p[0],'new_first_static_piece':new_p[0],
          'P0_ids_sha256':digest(list(original)),'P1_ids_sha256':digest(list(alternative)),'stream_id':pair['stream_id']})
        for arm,ids in (('P0',original),('P1',alternative)):
            add(ids,'proposer',{'axis':'B','arm':arm,'candidate':pair['candidate'],'slot':slot,'shared_context_sha256':digest(context)},pair['stream_id'])
    if len(planned)!=16 or sum(len(q['input_ids']) for q in planned)>32768:raise RuntimeError('Prepared request conservation')
    if sum(q['max_new_tokens'] for q in planned)!=4608:raise RuntimeError('Output reservation changed')
    return planned,checks,registry,catalog,actor,context
