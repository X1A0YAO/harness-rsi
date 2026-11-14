"""Eight factual review calls; numeric parser/serializer unchanged, no candidate actions."""
import time
from pathlib import Path
from numeric_common import setup,dump,freeze,digest
setup()
from probe_engine import Ledger as OriginalLedger,validate
from bottleneck_diagnostics.output_semantics_contract_v1.contracts import answer_value
class Ledger(OriginalLedger):
    def reserve(self,q):
        if len(self.requests)>=8 or q['max_new_tokens']!=64 or sum(x['max_output_tokens'] for x in self.requests.values())+64>512:raise RuntimeError('Eight-request/512-reservation cap')
        return super().reserve(q)
def execute(planned,backend,codec,catalog,out,deadline,resource=lambda:{'kind':'CPU_FIXTURE'}):
    out=Path(out);out.mkdir(exist_ok=False);encoded=tuple(freeze(q) for q in planned);ledger=Ledger(out/'ledger.jsonl');responses=[]
    dump(out/'all_requests_before_inference.json',planned)
    if len(encoded)!=8:raise RuntimeError('Fixed eight requests')
    for data in encoded:
        import json
        q=json.loads(data);started=False
        try:
            if time.monotonic()>=deadline:raise RuntimeError('Probe deadline')
            ledger.reserve(q);started=True;begin=time.time();result=validate(backend.generate(data),q,codec)
            packet=answer_value(result['text'],role='EXECUTOR_VALUE')
            metric=catalog.score(q['task_ids'][0],packet['rendered'] if packet['accepted'] else '','initial')
            r={'receipt':q['receipt'],'metadata':q['metadata'],'result':result,'answer_interface':packet,
              'metric':metric,'started_unix':begin,'finished_unix':time.time(),'resource':resource()}
            dump(out/f"response_{q['receipt']:02d}.json",r);ledger.complete(q['receipt'],result);responses.append(r)
        except BaseException as exc:
            if started:ledger.fail(q['receipt'],repr(exc))
            dump(out/'terminal_failure.json',{'status':'STOP_NO_RETRY','error':repr(exc),'completed_requests':len(responses),
              'next_requests_not_started':8-len(ledger.requests),'ledger':ledger.summary()});raise
    if digest(planned)!=digest([__import__('json').loads(v) for v in encoded]):raise RuntimeError('Prepared inputs mutated')
    summary={'responses':responses,'ledger':ledger.summary(),'CPU_task_scores':len(responses),'candidate_executions':0,'all_requests_sha256':digest(planned)}
    dump(out/'summary.json',summary);return summary
