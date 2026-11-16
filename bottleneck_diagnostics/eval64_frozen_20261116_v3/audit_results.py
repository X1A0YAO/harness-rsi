"""Read-only final provenance/token/role/immutability audit."""
import ast,json
from fm_common import B,ROOT,ASSETS,read,save,sha,verify,CAPS
def main():
    implementation=verify();o=B/'real_execution';s=B/'real_supervision'
    result=read(B/'ANALYSIS.json');controller=read(s/'controller_summary.json')
    assert result['owned_cleanup'] is None or result['owned_cleanup']['confirmed_no_live_owned']
    req=[read(p) for p in sorted(o.glob('request_*.json'))];responses=[read(p) for p in sorted(o.glob('response_*.json'))]
    teachers=[read(p) for p in sorted(o.glob('teacher_*.json'))]
    trace=[json.loads(x) for x in (o/'root_trace.jsonl').read_text().splitlines()] if (o/'root_trace.jsonl').exists() else []
    assert not any(r['grad'] for r in teachers)
    assert all(r['role']!='Executor' or r['all_adapters_disabled'] for r in trace)
    if controller['status']=='COMPLETE':
        summary=read(o/'EXPERIMENT_SUMMARY.json');c=summary['counter']
        assert c['updates']==c['parameter_backwards']==0
        assert len(req)==len(responses)==c['Executor_requests']==672
        assert len(teachers)==c['Proposer_teacher_forwards']==192
        assert len(trace)==c['root_forwards']==sum(len(r['generated_ids']) for r in responses)+192
        assert sum(r['input_tokens'] for r in trace)==sum(len(r['input_ids']) for r in req)+sum(len(r['generated_ids'])-1 for r in responses)+sum(len(r['input_ids']) for r in teachers)
        assert summary['isolation']['base_tensor_and_quant_state_sha256_before']==summary['isolation']['base_tensor_and_quant_state_sha256_after']
        assert len(result['paired'])==4 and len(result['choices'])==32
        for k,v in c.items():assert v<=CAPS[k]
    for name,r in read(B/'ADAPTER_SOURCES.json').items():assert sha(ROOT/r['path'])==r['file_sha256']
    for p in B.glob('*.py'):ast.parse(p.read_text(),filename=str(p))
    save(B/'AUDIT.json',{'status':'PASS_READ_ONLY_EVALUATION_AUDIT','source_pins_unchanged':len(implementation['source_sha256']),'teacher_forwards_no_grad':True,'Executor_adapter_disable_trace_verified':True,'source_adapters_unchanged':True,'completed_request_records':len(responses),'completed_score_records':len(teachers),'owned_cleanup':result['owned_cleanup'],'new_model_operations':0})
    print('PASS final provenance, frozen roles and token audit')
if __name__=='__main__':main()
