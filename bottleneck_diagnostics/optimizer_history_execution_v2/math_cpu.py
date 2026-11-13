import numpy as np

def maps(theta,h,m,v,t):
    theta,h,m,v=[np.asarray(a,dtype=np.float64) for a in (theta,h,m,v)]
    decay=-1e-7*theta
    out={}
    for name,mm,vv in [('H',m,v),('M0',np.zeros_like(m),v),('V0',m,np.zeros_like(v)),('MV0',np.zeros_like(m),np.zeros_like(v))]:
        mn=.9*mm+.1*h; vn=.999*vv+.001*h*h
        adaptive=-1e-5*(mn/(1-.9**(t+1)))/(np.sqrt(vn/(1-.999**(t+1)))+1e-8)
        out[name]=adaptive+decay
    return out

def verify_update(theta,pred,actual):
    predicted=np.asarray(theta,dtype=np.float32)*(1-1e-7)
    # Round the decay stage independently, as in AdamW's decoupled update.
    adaptive=pred+1e-7*np.asarray(theta,dtype=np.float64)
    predicted=(predicted.astype(np.float64)+adaptive).astype(np.float32)
    actual=np.asarray(actual,dtype=np.float32)
    allowance=4*np.abs(np.spacing(actual))+1e-10
    coordinate_ok=bool(np.all(np.abs(predicted.astype(float)-actual.astype(float))<=allowance))
    delta=actual.astype(float)-np.asarray(theta,dtype=float)
    relative=float(np.linalg.norm((predicted.astype(float)-np.asarray(theta,dtype=float))-delta)/max(np.linalg.norm(delta),1e-30))
    near=float(np.linalg.norm(delta)/max(np.linalg.norm(theta),1e-30))
    return {'coordinate_ok':coordinate_ok,'relative_l2':relative,'relative_update':near,
            'max_abs_parameter_error':float(np.max(np.abs(predicted.astype(float)-actual.astype(float))))}

def tests():
    import torch
    assert not torch.cuda.is_initialized()
    maximum=0.
    p=torch.tensor([.03,-.02,.001],dtype=torch.float64,requires_grad=True)
    opt=torch.optim.AdamW([p],lr=1e-5)
    for step in range(4):
        before=p.detach().numpy().copy()
        state=opt.state.get(p,{})
        m=state['exp_avg'].numpy().copy() if state else np.zeros(3)
        v=state['exp_avg_sq'].numpy().copy() if state else np.zeros(3)
        grad=np.array([.2+step*.1,-.3,.01])
        result=maps(before,grad,m,v,step)
        if step==0:assert all(np.array_equal(result['H'],x) for x in result.values())
        p.grad=torch.tensor(grad,dtype=torch.float64);opt.step()
        err=float(np.max(np.abs(p.detach().numpy()-before-result['H'])))
        maximum=max(maximum,err);assert err<=1e-10
    f=torch.tensor([.03,-.02,.001],dtype=torch.float32,requires_grad=True)
    op=torch.optim.AdamW([f],lr=1e-5)
    old=f.detach().numpy().copy();grad=np.array([.2,-.3,.01],dtype=np.float32)
    predictions=maps(old,grad,np.zeros(3),np.zeros(3),0)
    f.grad=torch.tensor(grad);op.step()
    chk=verify_update(old,predictions['H'],f.detach().numpy())
    assert chk['coordinate_ok'] and chk['relative_l2']<=.01
    from bottleneck_diagnostics.endpoint_geometry_v1.geometry import cpu_test
    small=cpu_test([.3,.6,.7,.4,.2,.8,.5,.9])
    assert all(np.array_equal(a,b) for a,b in [(old,old.copy()),(grad,grad.copy())])
    return {'status':'PASS_CPU','adam_formula_max_error':maximum,'float32_update_gate':chk,
            'geometry':small,'cuda_initialized':torch.cuda.is_initialized(),'experimental_updates':0,
            'toy_optimizer_updates':5}
