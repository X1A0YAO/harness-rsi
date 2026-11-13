"""Single-writer contract snapshots. No model, verifier or recovery execution."""
import copy,hashlib,json,os,sys
from pathlib import Path
B=Path(__file__).resolve().parent
OLD=B.parent/'contract_v1'
expected=json.loads((OLD/'RESULTS.json').read_text())['source_sha256']['core.py']
assert hashlib.sha256((OLD/'core.py').read_bytes()).hexdigest()==expected
sys.path.insert(0,str(OLD))
from core import Ledger,Harness,SLOTS,sampling_request,check_access
SPLIT_SHA='bd948ed9bdb3f099f06736bec317172afffc8c97ab2175fd6bc5807c2e7cd126'
def encode(value):return json.dumps(value,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False)
def digest(value):return hashlib.sha256(encode(value).encode()).hexdigest()
class Registry:
    def __init__(self,path):
        data=Path(path).read_bytes();assert hashlib.sha256(data).hexdigest()==SPLIT_SHA
        self.mapping={}
        for split,groups in json.loads(data)['splits'].items():
            for g in groups:
                for key in g['keys']:
                    assert type(key) is int and key not in self.mapping;self.mapping[key]=split
        self.sha256=SPLIT_SHA
    def split(self,key,phase):
        if type(key) is not int or key not in self.mapping:raise PermissionError('Unknown actual task ID')
        split=self.mapping[key];check_access(phase,split);return split
    def requests(self,parent,context,rollout,seed):
        ids=context.get('support_task_ids')
        if not isinstance(ids,list) or not ids:raise ValueError('Nonempty actual task IDs required')
        for key in ids:
            if self.split(key,context['phase'])!=context['split']:raise PermissionError('Task ID/split mismatch')
        # Immutable serialized copies, built together before any sampling operation.
        return tuple(encode(sampling_request(parent,copy.deepcopy(context),slot,rollout,seed)).encode() for slot in SLOTS)

def validate_state(s,registry):
    if s['registry_sha256']!=registry.sha256:raise ValueError('Registry identity changed')
    receipts=s['receipts'];episodes=s['episodes'];limits=s['limits'];charged=s['charged']
    if any(type(v) is not int or v<0 for v in [*limits.values(),*charged.values()]):raise ValueError('Invalid resource counters')
    if set(limits)!=set(charged) or set(limits)!={'episodes','calls','input_tokens','output_tokens'}:raise ValueError('Budget schema')
    if {int(k) for k in receipts}!=set(range(len(receipts))) or {int(k) for k in episodes}!=set(range(len(episodes))):raise ValueError('Receipt sequence')
    total={'episodes':len(episodes),'calls':len(receipts),'input_tokens':0,'output_tokens':0}
    for e in episodes.values():
        if registry.split(e['task_id'],e['phase'])!=e['split']:raise ValueError('Episode task/split mismatch')
        if type(e['cache_hit']) is not bool or set(e['stages'])-{'draft','review'}:raise ValueError('Episode schema')
        complete=e['cache_hit'] or (set(e['stages'])=={'draft','review'} and all(receipts[str(x)]['status']=='complete' for x in e['stages'].values()))
        if e['complete']!=complete or (e['cache_hit'] and e['stages']):raise ValueError('Episode completion mismatch')
    for rid,r in receipts.items():
        if r['status'] not in ('reserved','started','complete','failed_unknown_usage'):raise ValueError('Unknown call status')
        for k in ('input_tokens','max_output_tokens'):
            if type(r[k]) is not int or r[k]<0:raise ValueError('Invalid token reservation')
        total['input_tokens']+=r['input_tokens']
        if r['status']=='complete':
            if type(r['measured_output']) is not int or not 0<=r['measured_output']<=r['max_output_tokens'] or r['measured_input']!=r['input_tokens']:raise ValueError('Invalid completed token measurement')
            total['output_tokens']+=r['measured_output']
        else:total['output_tokens']+=r['max_output_tokens']
        if r['role']=='executor':
            e=episodes[str(r['episode'])] if str(r['episode']) in episodes else episodes[r['episode']]
            if (e['phase'],e['split'])!=(r['phase'],r['split']):raise ValueError('Executor episode scope')
            if r['stage'] not in e['stages'] or str(e['stages'][r['stage']])!=str(rid):raise ValueError('Stage receipt link')
        elif r['role']=='proposer':
            if r['phase'] not in ('initial','train','selection','support'):raise PermissionError('No actor query access')
            for key in r['task_ids']:
                if registry.split(key,r['phase'])!=r['split']:raise PermissionError('Actor task mismatch')
        else:raise ValueError('Unknown role')
    if total!=charged or any(charged[k]>limits[k] for k in limits):raise ValueError('Receipt-derived budget conservation failed')

class JournalLedger:
    def __init__(self,path,registry,**limits):
        self.path=Path(path);self.registry=registry;self.core=Ledger(**limits)
        self.poisoned=False;self.seq=0;self.previous='0'*64
        with self.path.open('x'):pass
        self._append('init')
    def snapshot(self):
        # Normalize integer dictionary keys before canonical hashing and recovery.
        return json.loads(json.dumps({'registry_sha256':self.registry.sha256,'limits':self.core.limits,
          'charged':self.core.charged,'episodes':self.core.episodes,'receipts':self.core.receipts}))
    def _append(self,op):
        if self.poisoned:raise RuntimeError('Persistence failure: writer stopped')
        state=self.snapshot();validate_state(state,self.registry)
        payload={'sequence':self.seq,'previous':self.previous,'operation':op,'state':state}
        row={**payload,'hash':digest(payload)}
        try:
            with self.path.open('a',encoding='utf-8') as f:
                f.write(encode(row)+'\n');f.flush();os.fsync(f.fileno())
        except BaseException:
            self.poisoned=True;raise
        self.seq+=1;self.previous=row['hash']
    def _change(self,op,fn):
        if self.poisoned:raise RuntimeError('Persistence failure: writer stopped')
        before=digest(self.snapshot())
        try:result=fn()
        except BaseException:
            if digest(self.snapshot())!=before:self.poisoned=True
            raise
        self._append(op);return result
    def episode(self,*,task_id,phase,key,cache_hit=False):
        split=self.registry.split(task_id,phase)
        def change():
            ix=self.core.episode(phase=phase,split=split,key=key,cache_hit=cache_hit)
            self.core.episodes[ix]['task_id']=task_id;return ix
        return self._change('episode',change)
    def reserve_executor(self,episode,stage,*,input_tokens,max_output_tokens):
        e=self.core.episodes[episode]
        return self._change('reserve_executor',lambda:self.core.reserve(role='executor',phase=e['phase'],split=e['split'],
          input_tokens=input_tokens,max_output_tokens=max_output_tokens,episode=episode,stage=stage))
    def reserve_proposer(self,*,task_ids,phase,input_tokens,max_output_tokens):
        if phase not in ('initial','train','selection','support') or not task_ids:raise PermissionError('No actor query access')
        splits={self.registry.split(key,phase) for key in task_ids}
        if len(splits)!=1:raise PermissionError('Mixed task splits')
        split=next(iter(splits))
        def change():
            ix=self.core.reserve(role='proposer',phase=phase,split=split,input_tokens=input_tokens,max_output_tokens=max_output_tokens)
            self.core.receipts[ix]['task_ids']=list(task_ids);return ix
        return self._change('reserve_proposer',change)
    def start(self,receipt):return self._change('start',lambda:self.core.start(receipt))
    def complete(self,receipt,**kw):return self._change('complete',lambda:self.core.complete(receipt,**kw))
    def fail(self,receipt,reason):return self._change('failure_retains_reservation',lambda:self.core.fail(receipt,reason))

def read_journal(path,registry):
    raw=Path(path).read_bytes()
    if not raw or not raw.endswith(b'\n'):raise ValueError('Empty/torn journal; stop without repair')
    previous='0'*64;last=None;count=0
    for sequence,line in enumerate(raw.decode().splitlines()):
        row=json.loads(line);stored=row.pop('hash')
        if row['sequence']!=sequence or row['previous']!=previous or digest(row)!=stored:raise ValueError('Journal sequence/hash mismatch')
        validate_state(row['state'],registry);previous=stored;last=row['state'];count+=1
    return {'records':count,'last_hash':previous,'state':last,
      'pending_or_failed_receipts':[k for k,r in last['receipts'].items() if r['status']!='complete'],
      'mode':'READ_ONLY_NO_CALL_RESUMPTION'}
