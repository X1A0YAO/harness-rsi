"""Frozen candidate text/dataflow. No models, sampling libraries or GPU imports."""
import hashlib,json,sys
from dataclasses import dataclass
from pathlib import Path
B=Path(__file__).resolve().parent;C=B.parent/'gsm8k_candidate_v1'
SLOTS=('draft_instruction','review_instruction')
PARENT={'draft_instruction':'Solve the problem and give the final number.',
 'review_instruction':'Check the draft and return the correct number.'}
MANUAL={'draft_instruction':'List quantities, compute stepwise, then check the result.',
 'review_instruction':'Recompute the arithmetic and verify the requested quantity.'}
OUTPUT='End with one final line: #### <number>. No text after it.'
SYSTEM='Solve the given math problem. Do not use external tools.'
VERSION='gsm8k-segmented-pilot-v1'
MS='__SLOT_e395e891__';MD='__DRAFT_1293a6d0__'
CAPS={'episodes':28,'calls':60,'input_tokens':122880,'output_tokens':28928}

def digest(v):return hashlib.sha256(json.dumps(v,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()).hexdigest()
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def freeze(v):return json.dumps(v,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()
def load_old():
    old=B.parent/'contract_v2';proof=json.loads((old/'RESULTS.json').read_text())
    assert sha(old/'journal.py')==proof['source_sha256']['journal.py']
    sys.path.insert(0,str(old))
    from journal import JournalLedger,read_journal
    return JournalLedger,read_journal
JournalLedger,read_journal=load_old()

class Registry:
    def __init__(self):
        path=C/'CANDIDATE_SPLITS.json'
        assert sha(path)=='06c038d25416cfeb596f2f69013a601d9731a6862ee6cbbda4b70ac535079a19'
        groups=json.loads(path.read_text())['splits']['pilot']
        assert len(groups)==16 and all(len(x['ids'])==1 for x in groups)
        self.support=tuple(x['ids'][0] for x in groups[:4]);self.query=tuple(x['ids'][0] for x in groups[4:8])
        self.sha256=digest({'candidate_sha':sha(path),'support':self.support,'query':self.query,'policy':VERSION})
    def split(self,key,phase):
        if key in self.support and phase=='initial':return 'pilot'
        if key in self.query and phase=='query':return 'iid_query'
        raise PermissionError('Actual task ID cannot serve requested pilot phase')

class Catalog:
    """Question-only public records; gold stays in the scoring path."""
    def __init__(self,registry):
        self.registry=registry;manifest=json.loads((C/'SOURCE_MANIFEST.json').read_text())
        proof=json.loads((C/'RESULTS.json').read_text())
        assert sha(C/'score.py')==proof['source_sha256']['score.py']
        rows={}
        for x in manifest['files']:
            if x['upstream_path'].endswith(('train.jsonl','test.jsonl')):
                path=C/'sources'/x['upstream_path'];assert sha(path)==x['sha256']
                split=path.stem
                for i,row in enumerate(map(json.loads,path.read_text().splitlines())):rows[f'gsm8k/{split}/{i:05d}']=row
        self._records={k:rows[k] for k in registry.support+registry.query}
        self.kind='ACTUAL_SOURCE_CATALOG_NO_MODEL_SCORES'
    def public_task(self,key,phase):
        self.registry.split(key,phase)
        return {'id':key,'question':self._records[key]['question']}
    def score(self,key,response,phase):
        self.registry.split(key,phase)
        if str(C) not in sys.path:sys.path.insert(0,str(C))
        from score import score,final_answer
        gold=final_answer(self._records[key]['answer']);assert gold is not None
        return score(response,gold)

@dataclass(frozen=True)
class Harness:
    draft_instruction:tuple
    review_instruction:tuple
    def slot(self,name):return getattr(self,name)
    @property
    def identity(self):return digest({name:list(self.slot(name)) for name in SLOTS})

class Renderer:
    def __init__(self,codec):
        self.codec=codec
        self.parent=self.harness(PARENT);self.manual=self.harness(MANUAL)
    def valid_slot(self,text):
        ids=tuple(self.codec.encode(text))
        good=bool(text.strip()) and len(ids)<=64 and '\x00' not in text and '\ufffd' not in text
        good=good and not any(x in text for x in (MS,MD)+tuple(self.codec.special_text))
        good=good and not set(ids).intersection(self.codec.special_ids)
        return ids,good
    def harness(self,texts):
        slots={}
        for name in SLOTS:
            ids,good=self.valid_slot(texts[name]);assert good,'Invalid fixed parent/manual slot'
            slots[name]=ids
        return Harness(**slots)
    def chat(self,body):return self.codec.chat(SYSTEM,body)
    def pieces(self,task,stage):
        question=task['question']
        if any(x in question for x in (MS,MD)+tuple(self.codec.special_text)):raise ValueError('Task/control collision')
        if stage=='draft':body='QUESTION:\n'+question+'\n\nGUIDANCE:\n'+MS+'\n\n'+OUTPUT
        elif stage=='review':body='QUESTION:\n'+question+'\n\nDRAFT:\n'+MD+'\n\nREVIEW GUIDANCE:\n'+MS+'\n\n'+OUTPUT
        else:raise ValueError(stage)
        text=self.chat(body)
        if stage=='draft':a,b=text.split(MS);return (tuple(self.codec.encode(a)),tuple(self.codec.encode(b)))
        a,tail=text.split(MD);b,c=tail.split(MS)
        return tuple(tuple(self.codec.encode(x)) for x in (a,b,c))
    def executor(self,task,harness,stage,draft=()):
        if not isinstance(harness,Harness) or any(len(harness.slot(name))>64 or set(harness.slot(name)).intersection(self.codec.special_ids) for name in SLOTS):
            raise ValueError('Invalid bounded Harness')
        p=self.pieces(task,stage)
        if stage=='draft':ids=p[0]+harness.draft_instruction+p[1]
        else:
            assert len(draft)<=512 and not set(draft).intersection(self.codec.special_ids)
            ids=p[0]+tuple(draft)+p[1]+harness.review_instruction+p[2]
        if len(ids)>2048:raise RuntimeError('Input cap; do not filter/retry')
        return ids
    def shared(self,registry,catalog,parent_observations):
        if tuple(x['task_id'] for x in parent_observations)!=registry.support:raise PermissionError('Only frozen support feedback')
        feedback=[]
        for observation in parent_observations:
            task=catalog.public_task(observation['task_id'],'initial')
            feedback.append({'task_id':task['id'],
             'question_prefix':self.codec.decode(tuple(self.codec.encode(task['question']))[:96]),
             'parent_final_prefix':self.codec.decode(tuple(observation['final_ids'])[:48]),
             'numeric_correct':bool(observation['metric']['numeric_correct'])})
        return freeze({'parent':{name:self.codec.decode(self.parent.slot(name)) for name in SLOTS},'feedback':feedback})
    def proposer(self,shared,name):
        if name not in SLOTS:raise ValueError(name)
        context=json.loads(shared)
        body=('Replace exactly one guidance slot for a reusable math-answering harness. Return only the new '
          'instruction, at most64tokens. Keep the shared final-answer output rule. Do not answer a particular '
          'question. Use only this parent/support feedback; the instruction must generalize to other questions.\n'
          +json.dumps(context,ensure_ascii=False,separators=(',',':'))+'\nTARGET SLOT: '+name)
        ids=tuple(self.codec.encode(self.chat(body)))
        if len(ids)>2048:raise RuntimeError('Actor input cap; no feedback resizing')
        return ids
