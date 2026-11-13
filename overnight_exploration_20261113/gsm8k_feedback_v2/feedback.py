"""Parent/support context as bounded token segments; no model or sampling code."""
import itertools,json,re
from protocol import Renderer as BaseRenderer,SLOTS,freeze

VERSION='gsm8k-feedback-token-segments-v2'
ACTOR_SYSTEM='Improve reusable answering instructions. Do not solve an individual example.'
HEADER=('Write only a replacement instruction for TARGET SLOT, at most64tokens. Preserve the fixed final-answer '
        'format. These are parent/support observations recorded before either new slot is sampled. '
        'The instruction must apply to other questions; do not copy an example answer.\n')

class FeedbackRenderer(BaseRenderer):
    def __init__(self,codec,registry):
        super().__init__(codec);self.support_ids=tuple(registry.support)
        if len(self.support_ids)!=4:raise ValueError('Exactly four frozen pilot supports')
    def safe_prefix(self,values,cap):
        ids=tuple(values)
        if any(type(x) is not int or not self.codec.valid_id(x) for x in ids) or set(ids).intersection(self.codec.special_ids):
            raise ValueError('Invalid parent feedback IDs')
        if '\ufffd' in self.codec.decode(ids):raise ValueError('Complete feedback already invalid UTF8')
        selected=ids[:cap];requested=len(selected)
        while selected and '\ufffd' in self.codec.decode(selected):selected=selected[:-1]
        return selected,{'source_tokens':len(ids),'requested_tokens':requested,'kept_tokens':len(selected),'UTF8_tail_trim_tokens':requested-len(selected)}
    def shared(self,registry,catalog,parent_observations):
        if tuple(registry.support)!=self.support_ids or tuple(x['task_id'] for x in parent_observations)!=self.support_ids:
            raise PermissionError('Only frozen ordered support feedback')
        observations=[]
        for observation in parent_observations:
            key=observation['task_id'];task=catalog.public_task(key,'initial')
            full=tuple(observation['final_ids'])
            if len(full)>512:raise ValueError('Parent output exceeds declared generation cap')
            question,qstats=self.safe_prefix(self.codec.encode(task['question']),96)
            answer,astats=self.safe_prefix(full,48)
            observations.append({'task_id':key,'question_ids':list(question),'answer_ids':list(answer),
              'numeric_correct':bool(observation['metric']['numeric_correct']),
              'question_prefix_stats':qstats,'answer_prefix_stats':astats})
        return freeze({'schema':VERSION,'parent':{name:list(self.parent.slot(name)) for name in SLOTS},'feedback':observations})
    def layout(self,name,correctness):
        if name not in SLOTS or len(correctness)!=4:raise ValueError('Actor layout scope')
        payloads=[('parent_draft',64),('parent_review',64)]
        body=HEADER+'PARENT DRAFT:\n@@parent_draft@@\nPARENT REVIEW:\n@@parent_review@@\nSUPPORT OBSERVATIONS:\n'
        for i,(key,correct) in enumerate(zip(self.support_ids,correctness)):
            body+='TASK '+key+'\nQUESTION PREFIX:\n@@question_'+str(i)+'@@\nPARENT FINAL PREFIX:\n@@answer_'+str(i)+'@@\nNUMERIC CORRECT: '+('true' if correct else 'false')+'\n'
            payloads.extend([('question_'+str(i),96),('answer_'+str(i),48)])
        body+='TARGET SLOT: '+name+'\nReturn only the replacement instruction.'
        template=self.codec.chat(ACTOR_SYSTEM,body)
        pattern='('+ '|'.join(re.escape('@@'+label+'@@') for label,_ in payloads)+')'
        pieces=re.split(pattern,template)
        if len(pieces)!=2*len(payloads)+1:raise ValueError('Template marker collision')
        caps=dict(payloads)
        if set(x[2:-2] for x in pieces[1::2])!=set(caps):raise ValueError('Missing segment markers')
        return pieces,caps
    def actor_bound(self):
        totals=[]
        for name in SLOTS:
            for flags in itertools.product((False,True),repeat=4):
                pieces,caps=self.layout(name,flags)
                overhead=sum(len(self.codec.encode(text)) for text in pieces[::2])
                totals.append({'slot':name,'correctness':list(flags),'fixed_tokens':overhead,
                  'payload_cap_sum':sum(caps.values()),'upper_bound':overhead+sum(caps.values())})
        return max(x['upper_bound'] for x in totals),totals
    def proposer(self,shared,name):
        context=json.loads(shared)
        if set(context)!={'schema','parent','feedback'} or context['schema']!=VERSION:raise ValueError('Closed v2 context schema')
        if context['parent']!={slot:list(self.parent.slot(slot)) for slot in SLOTS}:raise ValueError('Parent identity changed')
        if tuple(x['task_id'] for x in context['feedback'])!=self.support_ids:raise PermissionError('No query actor context')
        flags=[x['numeric_correct'] for x in context['feedback']]
        pieces,caps=self.layout(name,flags)
        values={'parent_draft':self.parent.draft_instruction,'parent_review':self.parent.review_instruction}
        for i,row in enumerate(context['feedback']):values.update({'question_'+str(i):tuple(row['question_ids']),'answer_'+str(i):tuple(row['answer_ids'])})
        for label,ids in values.items():
            if len(ids)>caps[label] or set(ids).intersection(self.codec.special_ids) or any(type(x) is not int or not self.codec.valid_id(x) for x in ids):
                raise ValueError('Bounded actor segment invalid')
            if '\ufffd' in self.codec.decode(ids):raise ValueError('Invalid UTF8 segment')
        complete=[]
        for i,text in enumerate(pieces):
            if i%2:complete.extend(values[text[2:-2]])
            else:complete.extend(self.codec.encode(text))
        if len(complete)>2048:raise RuntimeError('Actor cap; never resample or resize children')
        return tuple(complete)
