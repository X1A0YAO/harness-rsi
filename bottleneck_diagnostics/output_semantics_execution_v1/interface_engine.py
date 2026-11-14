"""Typed answer/opcode routing; invalid model payloads are measured, never retried."""
import json,time
from pathlib import Path
from interface_common import setup,freeze,digest,dump
setup()
from probe_engine import Ledger as OldLedger,validate
from protocol import Renderer
from bottleneck_diagnostics.output_semantics_contract_v1.contracts import answer_value,operation_id,triage_instruction,CATALOGUE,_metric

class Ledger(OldLedger):
    def reserve(self,q):
        if q['max_new_tokens']!=64 or sum(x['max_output_tokens'] for x in self.requests.values())+64>1024:
            raise RuntimeError('Fixed64/output reservation cap')
        return super().reserve(q)

def run_engine(planned,full_prompts,backend,codec,catalog,out,deadline,resource_sample=lambda:{'kind':'CPU_FIXTURE'}):
    out=Path(out);out.mkdir(exist_ok=False);ledger=Ledger(out/'ledger.jsonl');responses=[]
    encoded=tuple(freeze(q) for q in planned);actor_identity=digest([json.loads(q) for q in encoded[8:]])
    catalogue_identity=digest(CATALOGUE);renderer=Renderer(codec)
    dump(out/'all_requests_before_inference.json',[json.loads(q) for q in encoded]);dump(out/'full_prompts_before_inference.json',full_prompts)
    for data in encoded:
        q=json.loads(data);started=False
        try:
            if time.monotonic()>=deadline:raise RuntimeError('Worker deadline')
            ledger.reserve(q);started=True;begin=time.time();result=validate(backend.generate(data),q,codec)
            r={'receipt':q['receipt'],'metadata':q['metadata'],'result':result,'started_unix':begin,'finished_unix':time.time(),'resource':resource_sample()}
            arm=q['metadata']['arm'];text=result['text']
            if arm=='F0':
                r['scoring_text']=text;r['metric']=catalog.score(q['task_ids'][0],text,'initial')
            elif arm=='VALUE':
                packet=answer_value(text,role='EXECUTOR_VALUE');r['answer_interface']=packet;r['scoring_text']=packet['rendered']
                if packet['accepted'] and _metric.final_answer(packet['rendered'])!=_metric.parse_number(packet['value']):raise RuntimeError('Accepted value roundtrip invariant')
                # Empty input to the unchanged metric denotes ABSENT answer, not a default numeric answer.
                r['metric']=catalog.score(q['task_ids'][0],packet['rendered'] if packet['accepted'] else '','initial')
            elif arm=='FREE_TEXT':
                r['triage']=triage_instruction(text,public_prompt=full_prompts[q['receipt']]['full_prompt_text'])
                ids,good=renderer.valid_slot(text);r.update(formal_slot_valid=bool(good),canonical_ids=list(ids),candidate_executed=False)
            elif arm=='OP_ID':
                packet=operation_id(text,slot=q['metadata']['slot']);r['operation_interface']=packet;r['candidate_executed']=False
                if packet['accepted'] and packet['rendered_instruction']!=CATALOGUE[packet['operation']][1]:raise RuntimeError('Catalogue renderer invariant')
            else:raise RuntimeError('Unknown arm')
            if digest(CATALOGUE)!=catalogue_identity:raise RuntimeError('Catalogue mutated')
            dump(out/f"response_{q['receipt']:02d}.json",r);ledger.complete(q['receipt'],result);responses.append(r)
        except BaseException as exc:
            if started:ledger.fail(q['receipt'],repr(exc))
            dump(out/'terminal_failure.json',{'status':'STOP_NO_RETRY','error':repr(exc),'completed_requests':len(responses),
              'next_requests_not_started':16-len(ledger.requests),'ledger':ledger.summary()});raise
    if actor_identity!=digest([json.loads(q) for q in encoded[8:]]):raise RuntimeError('Frozen B changed')
    summary={'responses':responses,'ledger':ledger.summary(),'prepared_B_sha256_before_and_after':actor_identity,
      'catalogue_sha256':catalogue_identity,'CPU_task_scores':sum('metric' in r for r in responses),'cache_hits':0,'candidate_executions':0}
    dump(out/'summary.json',summary);return summary
