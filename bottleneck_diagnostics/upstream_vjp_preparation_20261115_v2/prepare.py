"""Freeze implementation/8 canonical inputs; never authorizes a REAL GPU run."""
import ast,itertools
from vjp_common import B,ROOT,OLD,MODEL_SCOPE,CHECKPOINT,CAPS,GATES,read,sha,dump,digest,setup
def main():
    setup();import harness_rsi_4060_smoke as original
    spec=read(MODEL_SCOPE)['model'];spec={**spec,'eval':False,'adapter':'saved EXACT_J step16 LoRA installed once'}
    dump(B/'MODEL_SPEC.json',spec)
    # Real tokenizer compares these IDs before any base load; CPU uses Rust only here.
    from tokenizers import Tokenizer
    if __import__('importlib.metadata',fromlist=['version']).version('tokenizers')!='0.22.2':raise RuntimeError('Rust tokenizer version')
    asset=spec['native_path']+'/tokenizer.json'
    if sha(asset)!='aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4':raise RuntimeError('Tokenizer SHA')
    tok=Tokenizer.from_file(asset);inputs=[]
    for s in itertools.product((0,1),repeat=2):
        for j in (0,1):
            text='<|im_start|>user\n'+original.prompt(s,j)+'<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
            ids=tok.encode(text,add_special_tokens=False).ids
            if len(ids)>256:raise RuntimeError('Old256 token pair cap')
            inputs.append({'state':list(s),'component':j,'input_ids':ids,'length':len(ids),'prompt_text':text})
    if sum(x['length'] for x in inputs)!=588:raise RuntimeError('Original8 input sum not588')
    dump(B/'PREPARED_INPUTS.json',inputs)
    curve=ROOT/'bottleneck_diagnostics/optimizer_history_execution_v2/execution/seed42/EXACT_J/curve.jsonl'
    endpoint=__import__('json').loads(curve.read_text().splitlines()[-1]);dump(B/'ENDPOINT.json',endpoint)
    pins=dict(read(ROOT/'bottleneck_diagnostics/config_coverage_20261115_v1/IMPLEMENTATION.json')['source_sha256'])
    for p in B.glob('*.py'):ast.parse(p.read_text());pins[str(p.relative_to(ROOT))]=sha(p)
    paths=[B/n for n in ('IMPLEMENTATION_REVIEW.md','MODEL_SPEC.json','PREPARED_INPUTS.json','ENDPOINT.json')]
    paths += [ROOT/'harness_rsi_4060_smoke.py',ROOT/'bottleneck_diagnostics/objectives.py',CHECKPOINT,curve,
      ROOT/'bottleneck_diagnostics/optimizer_history_execution_v2/execution/seed42/environment.json',
      OLD/'worker.py',OLD/'execution/result.json',ROOT/'bottleneck_diagnostics/training_numerics_cpu_20261115_v1/GPU_ZERO_UPDATE_REVIEW.md']
    paths += [B/'CPU_REPAIR.md',B.parent/'upstream_vjp_preparation_20261115_v1/CPU_FAILURE.json',B.parent/'upstream_vjp_preparation_20261115_v1/cpu.log']
    for p in paths:pins[str(p.relative_to(ROOT))]=sha(p)
    for p,h in pins.items():
        if sha(ROOT/p)!=h:raise RuntimeError('Frozen source changed '+p)
    dump(B/'IMPLEMENTATION.json',{'source_sha256':pins,'caps':CAPS,'gates':GATES,'CPU_seconds':120,'CPU_RSS_MiB':512,'no_GPU_approval':True})
    dump(B/'AUTHORIZATION_PENDING.json',{'approved':False,'kind':'USER_B_FULL_UPSTREAM_REPEAT_32_18_ZERO_UPDATE','note':'Explicit separate B GPU approval required; preparation is not approval'})
    print({'status':'SYNTAX_INPUTS_SOURCES_FROZEN_NOT_GPU_AUTHORIZED','sources':len(pins),'pair_input_tokens':588,'max_input_tokens':2352},flush=True)
if __name__=='__main__':main()
