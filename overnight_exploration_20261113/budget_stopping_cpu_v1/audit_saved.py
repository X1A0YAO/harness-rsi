"""Check closed forms and exact identities using saved rows, without path replay."""
import hashlib,json,os,sys
from fractions import Fraction as F
from pathlib import Path
B=Path(__file__).resolve().parent
def main():
    r=json.loads((B/'RESULTS.json').read_text());prepared=json.loads((B/'PREPARED.json').read_text())
    assert all(hashlib.sha256((B/n).read_bytes()).hexdigest()==h for n,h in prepared['source_sha256'].items())
    rows=r['cases'];assert len(rows)==216
    classified={}
    for mode in ('POST_DRAW_ACCEPT_IF_FITS','PREDICTABLE_MAX_RESERVE','FIXED_N'):
        group=[x for x in rows if x['mode']==mode]
        undefined=sum(x['E_sample_mean_given_nonempty'] is None for x in group)
        unbiased=sum(x['sample_mean_bias_given_nonempty'] is not None and F(x['sample_mean_bias_given_nonempty'])==0 for x in group)
        aggregate_exact=sum(F(x['aggregate_residual'])==0 for x in group)
        classified[mode]={'cases':len(group),'undefined_means':undefined,'exact_sample_means':unbiased,
          'biased_sample_means':len(group)-undefined-unbiased,'exact_aggregate_identities':aggregate_exact}
        if mode!='POST_DRAW_ACCEPT_IF_FITS':assert aggregate_exact==72
    assert classified['POST_DRAW_ACCEPT_IF_FITS']=={'cases':72,'undefined_means':0,'exact_sample_means':63,'biased_sample_means':9,'exact_aggregate_identities':0}
    assert classified['PREDICTABLE_MAX_RESERVE']['biased_sample_means']==54
    assert classified['FIXED_N']['exact_sample_means']==63
    for x in rows:
        p=F(x['p']);mu=p*(1-p);assert F(x['target_gradient'])==mu
        if x['mode']=='POST_DRAW_ACCEPT_IF_FITS' and x['B']==1:
            assert F(x['P_zero_completed'])==p and F(x['E_N'])==1-p
            assert F(x['E_sum_h'])==0 and F(x['aggregate_residual'])==-mu*(1-p)
        if x['mode']=='PREDICTABLE_MAX_RESERVE' and x['B']==3:
            assert F(x['E_N'])==2-p and F(x['E_sum_h'])==mu*(2-p)
            assert F(x['E_sample_mean_given_nonempty'])==mu*(3-p)/2
    candidates=[x for x in rows if x['mode']=='PREDICTABLE_MAX_RESERVE' and x['sample_mean_bias_given_nonempty'] is not None]
    worst=max(candidates,key=lambda x:abs(F(x['sample_mean_bias_given_nonempty'])))
    assert not any(k in sys.modules for k in ('torch','transformers','numpy','tokenizers'))
    result={'status':'PASS_SAVED_ROWS_CLOSED_FORM_AUDIT_NOT_PATH_RERUN','classification':classified,
      'largest_absolute_reserve_mean_bias_in_grid':worst,'saved_source_unchanged':True,'enumeration_repeated':False,
      'model_tokenizer_API_GPU_training':0,'results_sha256':hashlib.sha256((B/'RESULTS.json').read_bytes()).hexdigest(),
      'artifact_bytes_before_audit':sum(p.stat().st_size for p in B.rglob('*') if p.is_file()),
      'limitations':'Does not independently rerun every terminal path or establish novelty, empirical runtime or model learning.'}
    assert result['artifact_bytes_before_audit']<8*1024**2
    with (B/'AUDIT.json').open('x') as f:json.dump(result,f,indent=2);f.flush();os.fsync(f.fileno())
if __name__=='__main__':main()
