"""Read-only numerical analysis of saved JSON. Stdlib only, no model imports."""
import hashlib
import json
import math
import statistics
from pathlib import Path

BASE=Path(__file__).resolve().parent
ROOT=BASE.parents[1]
RUN=ROOT/'bottleneck_diagnostics/runs/bottleneck_resume_seed42_v1_20261113'
def read(p): return json.loads(p.read_text(encoding='utf-8-sig'))
def rows(p): return [json.loads(s) for s in p.read_text().splitlines() if s.strip()]
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
source_audit=read(ROOT/'bottleneck_diagnostics/resume_seed42_v1/analysis/AUDIT.json')
assert all(sha(ROOT/p)==h for p,h in source_audit['input_sha256'].items())
results={}
for method in ('CE_main','EXACT_J_main'):
    curve=rows(RUN/method/'curve.jsonl')
    steps=rows(RUN/method/'steps.jsonl')
    assert len(curve)==13 and len(steps)==48
    initial, final=curve[0],curve[-1]
    table=[]
    for before,after in zip(initial['states'],final['states']):
        q0,q1=before['q0'],before['q1']; r0,r1=after['q0'],after['q1']
        item={'state':after['state'],'initial_q':[q0,q1],'final_q':[r0,r1],
              'delta_state_J':after['expected_reward']-before['expected_reward']}
        item['contribution_to_mean_delta_J']=item['delta_state_J']/4
        item['component_symmetric_contribution_to_mean_delta_J']=[
            (r0-q0)*(.7+.25*(q1+r1)/2)/4,
            (r1-q1)*(.7+.25*(q0+r0)/2)/4]
        assert abs(sum(item['component_symmetric_contribution_to_mean_delta_J'])-item['contribution_to_mean_delta_J'])<1e-14
        table.append(item)
    delta_terms=[.7*sum(b['q0']-a['q0'] for a,b in zip(initial['states'],final['states']))/4,
                 .7*sum(b['q1']-a['q1'] for a,b in zip(initial['states'],final['states']))/4,
                 .25*sum(b['q0']*b['q1']-a['q0']*a['q1'] for a,b in zip(initial['states'],final['states']))/4]
    assert abs(sum(delta_terms)-(final['J']-initial['J']))<1e-14
    checkpoints=[]
    for point in curve:
        components=[]
        for j in (0,1):
            p0=[s['probabilities'][j][0] for s in point['states']]
            bias_J=bias_CE=0.
            per_pair=[]
            for s in point['states']:
                q=s[f'q{j}']; other=s[f'q{1-j}']
                label=(s['state'][0]^s['state'][1],1-s['state'][1])[j]
                wj=(.7+.25*other)*q*(1-q)/4
                wc=(1-q)/8
                sign=1 if label==0 else -1
                bias_J+=sign*wj; bias_CE+=sign*wc
                # Check derivatives of independent correct-logit margins by finite differences.
                m=math.log(q/(1-q)); eps=1e-5
                up=1/(1+math.exp(-(m+eps))); down=1/(1+math.exp(-(m-eps)))
                fdj=((.7*(up+other)-.7+.25*up*other)-(.7*(down+other)-.7+.25*down*other))/(8*eps)
                fdc=(math.log(up)-math.log(down))/(16*eps)
                assert abs(fdj-wj)<1e-10 and abs(fdc-wc)<1e-10
                per_pair.append({'state':s['state'],'q':q,'w_J':wj,'w_CE':wc,'J_to_CE_weight_ratio':wj/wc,
                                 'q_times_one_minus_q':q*(1-q),'binary_entropy_bits':s['entropy_bits'][j]})
            components.append({'component':j,'mean_p0':statistics.mean(p0),'min_p0':min(p0),'max_p0':max(p0),
                               'hypothetical_common_action0_bias_derivative_J':bias_J,
                               'hypothetical_common_action0_bias_derivative_negative_CE':bias_CE,
                               'per_pair':per_pair})
        checkpoints.append({'update':point['update'],'J':point['J'],'min_q':point['min_correct_probability'],'components':components})
    norm=[s['raw_gradient_norm'] for s in steps]
    results[method]={'initial_J':initial['J'],'final_J':final['J'],'delta_J':final['J']-initial['J'],
        'delta_J_terms_component0_component1_bonus':delta_terms,'state_decomposition':table,'checkpoints':checkpoints,
        'raw_gradient_norm_min_median_max':[min(norm),statistics.median(norm),max(norm)],
        'norm_clipped_updates':sum(n>1 for n in norm),
        'final_CE':-sum(math.log(s[f'q{j}']) for s in final['states'] for j in (0,1))/8,
        'initial_CE':-sum(math.log(s[f'q{j}']) for s in initial['states'] for j in (0,1))/8,
        'max_live_gradient_error':max(s['max_logit_gradient_error'] for s in steps)}
out={'status':'PASS_SAVED_DATA_ANALYSIS','model_loads':0,'model_forwards':0,'model_backwards':0,'optimizer_updates':0,
     'paid_api_calls':0,'finite_difference_margin_coordinates':26*8,
     'input_sha256':{str(p.relative_to(ROOT)):sha(p) for m in results for p in (RUN/m/'curve.jsonl',RUN/m/'steps.jsonl')},
     'source_sha256':sha(Path(__file__)),'methods':results}
with (BASE/'ANALYSIS.json').open('x') as f: json.dump(out,f,indent=2)
for method,r in results.items():
    print(json.dumps({'method':method,'delta_terms':r['delta_J_terms_component0_component1_bonus'],
        'state_decomposition':r['state_decomposition'],'first_component_bias_path':[
          {'step':c['update'],'mean_p0':c['components'][0]['mean_p0'],'dJ_db0':c['components'][0]['hypothetical_common_action0_bias_derivative_J'],'min_q':c['min_q']}
          for c in r['checkpoints']], 'final_weights':r['checkpoints'][-1]['components'],
        'raw_norm':r['raw_gradient_norm_min_median_max'],'final_CE':r['final_CE']},indent=2))
