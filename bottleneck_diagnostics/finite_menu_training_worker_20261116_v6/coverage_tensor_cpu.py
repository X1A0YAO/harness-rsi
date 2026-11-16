"""Actual selected-loss autograd vs independent normalized surrogate; CPU only."""
import os
import random
from fm_common import B, save
from coverage_policy import SUBSETS, coefficients, selected_loss

def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    import torch
    torch.set_num_threads(1)
    torch.cuda._lazy_init=lambda *a,**k: (_ for _ in ()).throw(RuntimeError('GPU forbidden'))
    torch.load=lambda *a,**k: (_ for _ in ()).throw(RuntimeError('Model forbidden'))
    rng=random.Random(42); maximum=0.; nontrivial_normalizers=0
    for case in range(128):
        values=[[rng.uniform(-35,0) if case%3==0 else rng.uniform(-3,3) for a in range(3)] for s in range(2)]
        x=torch.tensor(values,dtype=torch.float64,requires_grad=True)
        p=x.softmax(-1); behavior={'probabilities':p.detach().tolist()}
        actions=SUBSETS[rng.randrange(126)]
        rewards=[rng.choice((0.,.5,1.)) for _ in range(4)]
        terms=coefficients(actions,rewards,behavior)
        if not terms: continue
        loss=selected_loss({key:x[key] for key in terms},actions,rewards,behavior)
        g=torch.autograd.grad(loss,x)[0]
        logs=x.log_softmax(-1); bar=sum(rewards)/4
        reference=-(8/3)*sum((p[0,d]*p[1,r]).detach()*(v-bar)*(logs[0,d]+logs[1,r])
                            for (d,r),v in zip(actions,rewards))
        ref=torch.autograd.grad(reference,x)[0]
        maximum=max(maximum,float((g-ref).abs().max()))
        assert maximum < 1e-12
        nontrivial_normalizers += int(abs(sum(behavior['probabilities'][0][d]*behavior['probabilities'][1][r]*(v-bar)
                                               for (d,r),v in zip(actions,rewards)))>1e-8)
    assert nontrivial_normalizers > 0
    assert not torch.cuda.is_initialized()
    save(B/'COVERAGE_TENSOR_RESULTS.json',{'status':'PASS_CPU_ACTUAL_LOSS_AUTOGRAD',
         'cases':128,'max_gradient_abs_difference':maximum,'noncancelling_normalizer_cases':nontrivial_normalizers,
         'GPU_operations':0,'model_loads':0,'optimizer_steps':0})
    print('PASS actual coverage loss CPU autograd',maximum)

if __name__=='__main__': main()
