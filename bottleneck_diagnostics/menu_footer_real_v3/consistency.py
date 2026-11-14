"""Only tuple/list representation is normalized; text, order and scalar types remain exact."""
import math
from pathlib import Path
from factor_common import dump,digest

def normalize(value):
    if type(value) in (tuple,list):return [normalize(x) for x in value]
    if type(value) is dict:
        if any(type(k) is not str for k in value):raise TypeError('Non-string JSON key')
        return {k:normalize(v) for k,v in value.items()}
    if value is None or type(value) in (str,int,bool):return value
    if type(value) is float and math.isfinite(value):return value
    raise TypeError('Unsupported JSON value: '+type(value).__name__)

def differences(actual,expected,path='$'):
    found=[]
    if type(actual) is not type(expected):
        found.append({'path':path,'kind':'TYPE','actual_type':type(actual).__name__,'expected_type':type(expected).__name__})
        if not (type(actual) in (tuple,list) and type(expected) in (tuple,list)):return found
    if type(actual) is dict and type(expected) is dict:
        for key in sorted(actual.keys()|expected.keys()):
            p=path+'['+repr(key)+']'
            if key not in actual or key not in expected:found.append({'path':p,'kind':'MISSING_KEY','actual_present':key in actual,'expected_present':key in expected})
            else:found.extend(differences(actual[key],expected[key],p))
    elif type(actual) in (tuple,list) and type(expected) in (tuple,list):
        if len(actual)!=len(expected):found.append({'path':path,'kind':'LENGTH','actual':len(actual),'expected':len(expected)})
        for i,(a,b) in enumerate(zip(actual,expected)):found.extend(differences(a,b,path+'['+str(i)+']'))
    elif actual!=expected:found.append({'path':path,'kind':'VALUE','actual':actual,'expected':expected})
    return found

def compare_and_save(requests,proofs,expected_requests,expected_proofs,out):
    out=Path(out);out.mkdir(exist_ok=False)
    dump(out/'rebuilt_requests.json',requests);dump(out/'rebuilt_proofs.json',proofs)
    raw_r=differences(requests,expected_requests);raw_p=differences(proofs,expected_proofs)
    normalized_r=normalize(requests);normalized_p=normalize(proofs)
    rdiff=differences(normalized_r,normalize(expected_requests));pdiff=differences(normalized_p,normalize(expected_proofs))
    per_request=[]
    for i,(q,e) in enumerate(zip(requests,expected_requests)):
        token_diff=differences(q['input_ids'],e['input_ids'])
        per_request.append({'receipt':i,'input_token_count':len(q['input_ids']),'token_ids_exact':not token_diff,
          'token_ids_sha256':digest(q['input_ids']),'expected_token_ids_sha256':digest(e['input_ids']),
          'all_request_fields_exact':not differences(q,e)})
    report={'status':'MATCH_AFTER_SEQUENCE_REPRESENTATION_NORMALIZATION' if not rdiff and not pdiff else 'MISMATCH_STOP',
      'raw_requests_differences':raw_r,'raw_proofs_differences':raw_p,
      'normalized_requests_differences':rdiff,'normalized_proofs_differences':pdiff,
      'first_normalized_difference':next(iter(rdiff+pdiff),None),'per_request':per_request,
      'requests_sha256':digest(normalized_r),'expected_requests_sha256':digest(expected_requests),
      'proofs_sha256':digest(normalized_p),'expected_proofs_sha256':digest(expected_proofs),
      'normalization':'Only tuple/list -> list; preserve scalar types, order, text and IDs'}
    dump(out/'DIFFERENCES.json',report)
    if rdiff or pdiff:raise RuntimeError('Frozen input/proof content changed; see persisted DIFFERENCES.json')
    return report
