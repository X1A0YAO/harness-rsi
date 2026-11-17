"""Read-only saved-label reweighting. No Torch, model, scoring or API imports."""
import collections,csv,hashlib,itertools,json,sys
from pathlib import Path
from fractions import Fraction as F
B=Path(__file__).resolve().parent;ROOT=B.parents[1]
LAMBDAS=(F(0),F(1,2),F(1));PARENT=('DRAFT_BASE','REVIEW_BASE')
pins={};sets=[];inventory=[];missing=[]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def touch(p):pins[p.relative_to(ROOT).as_posix()]=sha(p)
def read(p):touch(p);return json.loads(p.read_text(encoding='utf-8-sig'))
def write(n,v):
    with (B/n).open('x',encoding='utf8') as f:json.dump(v,f,indent=2,ensure_ascii=False,allow_nan=False)
def op(r):return (r['operations']['draft_instruction'],r['operations']['review_instruction'])
def cell(r,path):
    if 'score' in r:return {'correct':int(r['score']['correct']),'strict':int(r['score']['strict']),'op':op(r),'source':path.relative_to(ROOT).as_posix()}
    return {'correct':int(r['review']['metric']['numeric_correct']),'strict':int(r['review']['answer_interface']['accepted']),'op':op(r),'source':path.relative_to(ROOT).as_posix()}
def add(name,stratum,role,parent,candidates,unit='primary',notes=''):
    if not parent or not candidates:
        missing.append({'set':name,'reason':'No comparable parent or candidate'});return
    common=set(parent).intersection(*(set(v) for v in candidates.values()))
    if not common:
        missing.append({'set':name,'reason':'No common observed parent/candidate tasks; no ranking'});return
    tasks=sorted(common);n=len(tasks);pc=sum(parent[k]['correct'] for k in tasks)
    rows=[{'candidate':'NOOP_definition','N':n,'parent_correct':pc,'candidate_correct':pc,'strict':sum(parent[k]['strict'] for k in tasks),'rescues':0,'regressions':0,'net':0,'is_noop':True,'critical_lambda':None,'sources':[parent[k]['source'] for k in tasks]}]
    for label,v in sorted(candidates.items()):
        resc=sum(not parent[k]['correct'] and v[k]['correct'] for k in tasks)
        reg=sum(parent[k]['correct'] and not v[k]['correct'] for k in tasks)
        corr=sum(v[k]['correct'] for k in tasks);assert corr-pc==resc-reg
        is_noop=all(v[k]['op']==parent[k]['op'] for k in tasks)
        if is_noop:assert resc==reg==0,'Observed Noop disagreement; do not force zero'
        rows.append({'candidate':label,'N':n,'parent_correct':pc,'candidate_correct':corr,'strict':sum(v[k]['strict'] for k in tasks),'rescues':resc,'regressions':reg,'net':resc-reg,'is_noop':is_noop,'critical_lambda':float(F(resc,reg)-1) if reg else None,'sources':[v[k]['source'] for k in tasks]})
    statuses={};flips=[]
    for lam in LAMBDAS:
        key=str(float(lam));scores=[F(r['rescues'],n)-(1+lam)*F(r['regressions'],n) for r in rows]
        mods=[s for r,s in zip(rows,scores) if not r['is_noop']]
        for r,s in zip(rows,scores):r['score_'+key]=float(s);r['score_exact_'+key]=str(s);r['rank_'+key]=1+sum(t>s for t in scores)
        statuses[key]={'modification_candidates':len(mods),'unique_noop_optimal':bool(mods) and max(mods)<0,'noop_tied_best_with_modification':bool(mods) and max(mods)==0,'strictly_positive_modification_exists':bool(mods) and max(mods)>0,'all_modifications_negative':bool(mods) and all(s<0 for s in mods),'no_rescue_available':bool(mods) and all(r['rescues']==0 for r in rows if not r['is_noop']),'rescue_exists_but_regression_cancels_all':bool(mods) and any(r['rescues']>0 for r in rows if not r['is_noop']) and all(s<=0 for s in mods),'positive_net_penalized_to_nonpositive':any(r['net']>0 and F(r['rescues'],n)-(1+lam)*F(r['regressions'],n)<=0 for r in rows if not r['is_noop'])}
    for a,b in itertools.combinations(rows,2):
        d0=a['score_0.0']-b['score_0.0']
        for key in ('0.5','1.0'):
            d=a['score_'+key]-b['score_'+key]
            if (d>0)-(d<0)!=(d0>0)-(d0<0):flips.append({'a':a['candidate'],'b':b['candidate'],'lambda':key,'initial_difference':d0,'new_difference':d,'equal_candidate_accuracy':a['candidate_correct']==b['candidate_correct'],'regressions':[a['regressions'],b['regressions']]})
    # lambda0 and accuracy ranks coincide on one common parent/task set, including ties.
    for a,b in itertools.combinations(rows,2):assert ((a['candidate_correct']>b['candidate_correct'])-(a['candidate_correct']<b['candidate_correct']))==((a['score_0.0']>b['score_0.0'])-(a['score_0.0']<b['score_0.0']))
    sets.append({'set':name,'stratum':stratum,'data_role':role,'unit':unit,'tasks':tasks,'N':n,'parent_correct':pc,'rows':rows,'noop_status':statuses,'rank_changes':flips,'notes':notes,'dropped_parent_tasks_for_common_set':sorted(set(parent)-common)})
def grid(folder,stratum):
    path=ROOT/folder/'GRID_RESULTS.csv';touch(path)
    with path.open(encoding='utf-8-sig',newline='') as f:raw=list(csv.DictReader(f))
    table=collections.defaultdict(dict)
    for r in raw:
        label=r.get('config') or r.get('configuration');correct=r['correct'] in ('True','true','1');strict=r['strict'] in ('True','true','1')
        table[label][r['task_id']]={'correct':int(correct),'strict':int(strict),'op':(r.get('d',label[1]),r.get('r',label[3])),'source':path.relative_to(ROOT).as_posix()}
    parent=table.pop('D0R0');add(stratum+'/all',stratum,'saved_development',parent,table,'aggregate','Complete grid only; task slices below overlap and are not independent replications.')
    for key in parent:add(stratum+'/'+key,stratum,'saved_development',{key:parent[key]},{k:{key:v[key]} for k,v in table.items()},'task_slice')
    inventory.append({'source':folder,'complete_grid_tasks':len(parent),'configurations':1+len(table),'protocol':'pinned frozen NF4/BF16/greedy; original strict metric, H0 BASE/BASE','raw':path.relative_to(ROOT).as_posix()})
def utility():
    folder=ROOT/'bottleneck_diagnostics/newtask_utility_20261115_v2';table=collections.defaultdict(lambda:collections.defaultdict(dict))
    for p in sorted((folder/'real_execution/flow').glob('pipeline_*.json')):
        r=read(p);table[r['phase']][r['config']][r['task_id']]=cell(r,p)
    for phase,t in table.items():
        parent=t.pop('H0');add('utility/'+phase,'utility_'+phase,'former_support' if phase=='initial' else 'former_independent_query_now_development',parent,t,'aggregate','Candidate aliases retained, not independent modifications; no cross-run parent reuse.')
    inventory.append({'source':str(folder.relative_to(ROOT)),'phases':list(table),'pipelines':sum(len(v) for t in table.values() for v in t.values())+24,'protocol':'same-run raw frozen greedy two-stage pipelines'})
def finite(folder):
    d=ROOT/'bottleneck_diagnostics'/folder;o=d/'real_execution';rows=[]
    for p in sorted(o.glob('pipeline_*.json')):r=read(p);rows.append((r,cell(r,p)))
    inventory.append({'source':str(d.relative_to(ROOT)),'pipeline_files':len(rows),'incomplete_request_warning':'Only complete pipeline records used; orphan request/response never scored','protocol':'own-run frozen Executor/adapter-disabled contract; no parent reuse across versions'})
    if not rows:return
    parent={r['task_id']:c for r,c in rows if r['purpose']=='train_parent'}
    for p in sorted(o.glob('behavior_*.json')):
        b=read(p);cands={}
        for i,ids in enumerate(b['candidate_pipelines']):
            cands['candidate'+str(i)]={r['task_id']:c for r,c in rows if r['pipeline'] in ids}
        ids=b['group']['reward_ids'];par={k:parent[k] for k in ids if k in parent}
        add(folder+'/group'+str(b['group']['group']),folder+'_train','development_curriculum',par,cands,'primary','Historical H0 from same run train_parent, identical task/templates/greedy Executor, source role contract. Not fresh matched-time parent repeats. Shared reward tasks across groups; NOT independent trials. No candidate missing-cell imputation.')
    evalrows=[(r,c) for r,c in rows if r['purpose']=='eval_query']
    if not evalrows:return
    assets=d/'assets/EVALUATION_EPISODES.json'
    if not assets.exists():assets=ROOT/'bottleneck_diagnostics/finite_menu_training_preparation_20261115_v1/assets/EVALUATION_EPISODES.json'
    episodes=read(assets);par={r['task_id']:c for r,c in evalrows if r['label']=='H0'}
    labels=('initial_full','initial_masked','terminal_full','terminal_masked')
    table={n:{r['task_id']:c for r,c in evalrows if r['label']==n} for n in labels}
    add(folder+'/query_common',folder+'_query','former_query_now_development',par,table,'aggregate','Full four-policy ranking only on all-policy common observed tasks; truncation is not random missingness.')
    for ep in episodes:
        ids=set(ep['query_ids']);add(folder+'/ep'+str(ep['episode']),folder+'_query','former_query_now_development',{k:v for k,v in par.items() if k in ids},{n:{k:v for k,v in t.items() if k in ids} for n,t in table.items()},'primary','Episode common set only; all4policies must have observed labels. Unfinished episode may have no common set.')
def tests():
    # Exact arithmetic checks of the proposed definition, not synthetic evidence.
    for n in range(1,6):
        for parent in itertools.product((0,1),repeat=n):
            for candidate in itertools.product((0,1),repeat=n):
                resc=sum(not p and c for p,c in zip(parent,candidate));reg=sum(p and not c for p,c in zip(parent,candidate))
                for lam in LAMBDAS:assert F(sum(candidate)-sum(parent),n)-lam*F(reg,n)==F(resc,n)-(1+lam)*F(reg,n)
    assert [F(2)-(1+x)*F(1) for x in LAMBDAS]==[F(1),F(1,2),F(0)]
def main():
    tests()
    grid('bottleneck_diagnostics/config_coverage_20261115_v1','grid4x9')
    grid('overnight_exploration_20261115/new_question_interaction_v1','grid8x4')
    utility()
    for folder in ('finite_menu_training_worker_20261115_v2','finite_menu_training_worker_20261116_v3','finite_menu_training_worker_20261116_v4','finite_menu_training_worker_20261116_v5','finite_menu_training_worker_20261116_v6','eval64_frozen_20261116_v1','eval64_frozen_20261116_v3'):finite(folder)
    flat=[]
    for s in sets:
        for row in s['rows']:
            r={k:v for k,v in row.items() if k!='sources'};r.update(set=s['set'],stratum=s['stratum'],data_role=s['data_role'],unit=s['unit'],task_ids=';'.join(s['tasks']),sources=';'.join(row['sources']));flat.append(r)
    with (B/'CANDIDATE_SCORES.csv').open('x',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(flat[0]));w.writeheader();w.writerows(flat)
    summary=[]
    for stratum,unit in sorted({(s['stratum'],s['unit']) for s in sets}):
        group=[s for s in sets if s['stratum']==stratum and s['unit']==unit]
        for key in ('0.0','0.5','1.0'):
            valid=[s for s in group if s['noop_status'][key]['modification_candidates']]
            flags=collections.Counter(k for s in valid for k,v in s['noop_status'][key].items() if isinstance(v,bool) and v)
            summary.append({'stratum':stratum,'unit':unit,'lambda':key,'all_sets':len(group),'sets_with_observed_modification':len(valid),'uninformative_no_modification_sets':len(group)-len(valid),'counts':dict(flags),'proportions_denominator_observed_modification_sets':{k:v/len(valid) for k,v in flags.items()} if valid else {},'note':'Descriptive per saved set; repeated tasks/groups/aliases are not independent samples. No pooling across strata.'})
    # Record exact manifests of the protocol descriptions as well as consumed outcome files.
    for item in inventory:
        folder=ROOT/item['source']
        for name in ('MODEL_SPEC.json','RUN_PLAN.md','REPORT.md','PLAN.md','IMPLEMENTATION.json','DATA.json','PREPARED_TEMPLATES.json'):
            if (folder/name).exists():touch(folder/name)
    write('RESULTS.json',{'sets':sets,'noop_summary':summary,'unrankable_sets':missing,'inventory':inventory,'new_model_calls':0,'new_gradients':0,'new_updates':0,'no_tie_break_selection_simulated':True})
    write('SOURCE_MANIFEST.json',{'files':pins,'script_sha256':sha(Path(__file__)),'all_source_hashes_rechecked':True})
    for p,h in pins.items():assert sha(ROOT/p)==h,p
    assert not any(m in sys.modules for m in ('torch','transformers','peft','bitsandbytes'))
    print(json.dumps({'sets':len(sets),'candidate_rows':len(flat),'source_files':len(pins),'unrankable':missing,'CPU_formula_tests':'PASS','new_model_calls':0}))
if __name__=='__main__':main()
