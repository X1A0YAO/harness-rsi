"""Pure CPU arithmetic, shared by the preflight tests and final projections."""
import math

def weights(q):
    assert len(q)==8 and all(0<x<1 for x in q)
    return {
        'J':[(.7+.25*q[i^1])*x*(1-x)/4 for i,x in enumerate(q)],
        'negative_CE':[(1-x)/8 for x in q],
        'J_without_bonus':[.7*x*(1-x)/4 for x in q],
        'J_without_extra_q':[(.7+.25*q[i^1])*(1-x)/4 for i,x in enumerate(q)]}

def project(k,w):
    n=len(w)
    r=[sum(k[i][j]*w[j] for j in range(n)) for i in range(n)]
    n2=sum(wi*ri for wi,ri in zip(w,r))
    assert math.isfinite(n2) and n2>0
    norm=math.sqrt(n2)
    scale=sum(abs(w[i])*math.sqrt(k[i][i]) for i in range(n))
    assert norm/max(scale,1e-30)>1e-12, 'Near-zero weighted direction'
    own=[k[i][i]*w[i] for i in range(n)]
    cos=[r[i]/(math.sqrt(k[i][i])*norm) for i in range(n)]
    return {'weights':w,'direction_norm':norm,'response':r,'self_term':own,
            'cross_term':[r[i]-own[i] for i in range(n)],
            'unit_direction_response':[v/norm for v in r], 'cosine_response':cos,
            'sign':['negative' if v < -1e-3 else 'positive' if v > 1e-3 else 'near_zero' for v in cos]}

def cpu_test(q):
    w=weights(q); max_error=0.
    for i,x in enumerate(q):
        m=math.log(x/(1-x)); eps=1e-5
        up=1/(1+math.exp(-m-eps)); down=1/(1+math.exp(-m+eps))
        fdj=(up-down)*(.7+.25*q[i^1])/(8*eps)
        fdc=(math.log(up)-math.log(down))/(16*eps)
        max_error=max(max_error,abs(fdj-w['J'][i]),abs(fdc-w['negative_CE'][i]))
    assert max_error<=1e-10
    g=[[1.,0.],[-2.,1.]]
    k=[[sum(a*b for a,b in zip(x,y)) for y in g] for x in g]
    p=project(k,[1.,1.])
    assert p['response']==[-1.,3.] and abs(p['direction_norm']**2-2)<1e-10
    assert k[0][1]==k[1][0]
    assert all(abs(p['self_term'][i]+p['cross_term'][i]-p['response'][i])<=1e-10 for i in range(2))
    return {'status':'PASS_CPU_ONLY','max_margin_fd_error':max_error,'finite_difference_coordinates':8,
            'objectives_per_coordinate':2,'known_conflict_responses':p['response'],
            'known_gram':k,'no_torch_import':True}
