"""Offline reference contract. Metadata permissions are not OS isolation or run authority."""
import json,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
CANDIDATES=ROOT/'overnight_exploration_20261113/gsm8k_candidate_v1/CANDIDATE_SPLITS.json'
EXPECTED='06c038d25416cfeb596f2f69013a601d9731a6862ee6cbbda4b70ac535079a19'
PURPOSES=('pilot_feedback','pilot_query','train_feedback','dev_selection','transfer_support','iid_sealed','transfer_sealed')

class AccessContract:
    def __init__(self):
        raw=CANDIDATES.read_bytes()
        if hashlib.sha256(raw).hexdigest()!=EXPECTED:raise RuntimeError('Frozen split changed')
        splits=json.loads(raw)['splits'];self.splits={name:tuple(i for g in groups for i in g['ids']) for name,groups in splits.items()}
        self.membership={i:name for name,ids in self.splits.items() for i in ids}
        if len(self.membership)!=sum(map(len,self.splits.values())):raise RuntimeError('Overlapping task IDs')
        self.allowed={
          'pilot_feedback':frozenset(self.splits['pilot'][:4]),'pilot_query':frozenset(self.splits['pilot'][4:8]),
          'train_feedback':frozenset(self.splits['train']),'dev_selection':frozenset(self.splits['dev']),
          'transfer_support':frozenset(self.splits['transfer_support']),
          'iid_sealed':frozenset(self.splits['iid_query']),'transfer_sealed':frozenset(self.splits['transfer_query'])}
    def authorize(self,role,purpose,task_id):
        if role not in ('proposer','executor') or purpose not in PURPOSES or task_id not in self.membership:raise PermissionError('Unknown role/purpose/task ID')
        if task_id not in self.allowed[purpose]:raise PermissionError('Actual task ID outside purpose, regardless of supplied phase label')
        if role=='proposer' and purpose not in ('pilot_feedback','train_feedback','transfer_support'):raise PermissionError('No query/development-selection feedback to proposer')
        return {'task_id':task_id,'actual_manifest_split':self.membership[task_id],'purpose':purpose,'role':role,
          'run_authorization':False,'content_or_gold_returned':False}
