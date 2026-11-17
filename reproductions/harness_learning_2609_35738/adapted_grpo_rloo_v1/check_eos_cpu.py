"""Verify original native multi-EOS metadata; no Torch import/model/API."""
from types import SimpleNamespace as S
from common import B,read,dump
from runtime import generation_eos_ids

spec=read(B/'MODEL_SPEC.json');cfg=read(spec['native_path']+'/generation_config.json')
model=S(generation_config=S(eos_token_id=cfg['eos_token_id']))
tok=S(eos_token_id=151645,pad_token_id=151643)
eos=generation_eos_ids(model,tok)
assert eos=={151643,151645}
assert 151643 in eos # generated PAD-valued ID is a real configured EOS, not removed
assert generation_eos_ids(S(generation_config=S(eos_token_id=151645)),tok)=={151645}
try:generation_eos_ids(S(generation_config=S(eos_token_id=1)),tok)
except RuntimeError:pass
else:raise AssertionError('mismatched EOS accepted')
dump(B/'CPU_EOS_RESULTS.json',{'status':'PASS','assertions':4,'native_eos_ids':sorted(eos),'pad_id':tok.pad_token_id,
     'policy':'all generated positions including native EOS counted; no appended EOS or padding positions',
     'Torch_imported':False,'GPU_loads':0})
print('Four native multi-EOS controls PASS; no Torch/model loaded.')
