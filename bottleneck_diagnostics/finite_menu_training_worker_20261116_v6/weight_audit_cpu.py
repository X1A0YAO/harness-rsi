"""Read saved LoRA tensor snapshots on CPU; do not instantiate/load a language model."""
import os
from fm_common import B, read, save, sha

def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    import torch
    torch.set_num_threads(1)
    torch.cuda._lazy_init=lambda *a,**k: (_ for _ in ()).throw(RuntimeError('GPU forbidden'))
    o=B/'real_execution'
    first_path=o/'initial_adapter.pt'
    last_path=o/('terminal_adapter_optimizer.pt' if (o/'terminal_adapter_optimizer.pt').exists() else 'failure_adapter_optimizer.pt')
    first=torch.load(first_path,map_location='cpu',weights_only=True)
    last=torch.load(last_path,map_location='cpu',weights_only=True)
    assert first['layout']==last['layout']
    a=torch.cat([x.reshape(-1) for x in first['weights']])
    b=torch.cat([x.reshape(-1) for x in last['weights']])
    assert a.numel()==b.numel()==1605632 and torch.isfinite(a).all() and torch.isfinite(b).all()
    delta=b.double()-a.double()
    optimizer=last.get('optimizer',{})
    steps=sorted({int(v['step'].item()) for v in optimizer.get('state',{}).values()})
    result={'status':'PASS_CPU_SAVED_LORA_TENSOR_AUDIT','language_model_loads':0,'GPU_operations':0,
            'new_optimizer_steps':0,'saved_optimizer_steps':steps,'adapter_parameters':a.numel(),
            'changed_elements':int((delta!=0).sum()),'total_initial_to_final_delta_L2':float(delta.norm()),
            'max_abs_change':float(delta.abs().max()),'initial_L2':float(a.double().norm()),
            'last_L2':float(b.double().norm()),'last_snapshot':last_path.name,
            'file_sha256':{p.name:sha(p) for p in (first_path,last_path)}}
    assert not torch.cuda.is_initialized()
    save(B/'WEIGHT_AUDIT_CPU.json',result)
    print(result)

if __name__=='__main__':main()
