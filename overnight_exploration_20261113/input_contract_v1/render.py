"""Explicit segmented Qwen inputs. No model or sampler lives in this module."""
from dataclasses import dataclass
import hashlib,json

SLOT_CAP=64;DRAFT_CAP=512;INPUT_CAP=2048
VERSION='qwen-segmented-draft-review-v1'
SYSTEM='Follow the user task. Return only the requested answer, without analysis.'
PARENT={'draft_instruction':'Answer the task directly and follow every explicit constraint.',
        'review_instruction':'Check the draft against the task and return the corrected final answer.'}
ALTERNATIVE={'draft_instruction':'Plan the required format and constraints before composing a concise answer.',
 'review_instruction':'Verify every explicit requirement, remove unrelated text, and output only the revised answer.'}
M_SLOT='__HARNESS_SLOT_7fb3a4a9__';M_DRAFT='__DRAFT_IDS_413c8e2a__'

def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),ensure_ascii=False).encode()).hexdigest()

@dataclass(frozen=True)
class Slot:
    text:str
    ids:tuple

class Renderer:
    def __init__(self,tokenizer):
        self.tok=tokenizer
        self.special=set(tokenizer.all_special_ids)
        self.special_text=tuple(tokenizer.all_special_tokens)
        self.parent={k:self.slot(v)[0] for k,v in PARENT.items()}
    def encode(self,text):
        return tuple(self.tok.encode(text,add_special_tokens=False))
    def decode(self,ids):
        return self.tok.decode(list(ids),skip_special_tokens=False,clean_up_tokenization_spaces=False)
    def slot(self,text,parent=None):
        ids=self.encode(text)
        valid=bool(text.strip()) and len(ids)<=SLOT_CAP and not any(x in self.special for x in ids)
        valid=valid and not any(x in text for x in (M_SLOT,M_DRAFT))
        if not valid:
            if parent is None:raise ValueError('Invalid parent/fixed slot')
            return parent,False
        assert self.decode(ids)==text,'Slot decoding changed text'
        return Slot(text,ids),True
    def chat(self,body):
        return self.tok.apply_chat_template([{'role':'system','content':SYSTEM},
          {'role':'user','content':body}],tokenize=False,add_generation_prompt=True,enable_thinking=False)
    def skeleton(self,task,stage):
        if any(x in task for x in (M_SLOT,M_DRAFT)+self.special_text):
            raise ValueError('Task collides with reserved/control marker; no dropping allowed')
        if stage=='draft':body='TASK:\n'+task+'\n\nDRAFT GUIDANCE:\n'+M_SLOT
        elif stage=='review':body='TASK:\n'+task+'\n\nDRAFT:\n'+M_DRAFT+'\n\nREVIEW GUIDANCE:\n'+M_SLOT+'\n\nReturn only the final answer.'
        else:raise ValueError(stage)
        return self.chat(body)
    def fixed_pieces(self,task,stage):
        text=self.skeleton(task,stage)
        if stage=='draft':
            assert text.count(M_SLOT)==1
            a,b=text.split(M_SLOT);return (self.encode(a),self.encode(b))
        assert text.count(M_DRAFT)==text.count(M_SLOT)==1
        a,tail=text.split(M_DRAFT);b,c=tail.split(M_SLOT)
        return (self.encode(a),self.encode(b),self.encode(c))
    def executor(self,task,stage,slot,draft_ids=()):
        assert isinstance(slot,Slot) and len(slot.ids)<=SLOT_CAP
        pieces=self.fixed_pieces(task,stage)
        if stage=='draft':
            assert not draft_ids
            ids=pieces[0]+slot.ids+pieces[1]
            text=self.skeleton(task,stage).replace(M_SLOT,slot.text)
        else:
            draft_ids=tuple(draft_ids)
            assert len(draft_ids)<=DRAFT_CAP and not self.special.intersection(draft_ids)
            ids=pieces[0]+draft_ids+pieces[1]+slot.ids+pieces[2]
            text=self.skeleton(task,stage).replace(M_DRAFT,self.decode(draft_ids)).replace(M_SLOT,slot.text)
        assert len(ids)<=INPUT_CAP,'Full input cap exceeded; do not resample'
        assert self.decode(ids)==text,'Segmented input changed rendered text'
        return ids,text
    def bound(self,task,stage):
        overhead=sum(map(len,self.fixed_pieces(task,stage)))
        return overhead+SLOT_CAP+(DRAFT_CAP if stage=='review' else 0)
    def proposer(self,task,target_slot):
        assert target_slot in self.parent
        # There is deliberately no child-Harness argument or mutable shared state.
        body=('Write a replacement for exactly one instruction slot of a two-stage answering harness. '
          'Return only the replacement instruction, not an answer to the task. '
          'Keep it within64tokens. Preserve the task and all evaluation rules.\n'
          'TASK:\n'+task+'\nPARENT DRAFT GUIDANCE:\n'+PARENT['draft_instruction']+
          '\nPARENT REVIEW GUIDANCE:\n'+PARENT['review_instruction']+'\nTARGET SLOT: '+target_slot)
        ids=self.encode(self.chat(body));assert len(ids)<=INPUT_CAP
        return ids
    def request_hash(self,ids,identity):
        return digest({'renderer':VERSION,'token_ids':list(ids),'executor_identity':identity})
