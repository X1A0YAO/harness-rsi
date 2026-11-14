"""Syntax-gated CPU-only preparation. Never produces REAL authorization."""
import ast,datetime,time
from pathlib import Path
from factor_common import B,ROOT,DESIGN,DESIGN_SHA,read,sha,digest,dump

def main():
    start=time.monotonic()
    old=ROOT/'bottleneck_diagnostics/menu_footer_worker_cpu_v4'
    design=read(DESIGN/'PENDING_SCOPE.json')
    if digest(design)!=DESIGN_SHA:raise RuntimeError('Design changed')
    inherited=read(old/'IMPLEMENTATION.json')
    pins=dict(inherited['source_sha256'])
    # Historical failure sources are kept as bytes, not imported or syntax-repaired.
    for name in ('menu_footer_execution_v1','menu_footer_cpu_repair_v2','menu_footer_real_v3','menu_footer_worker_cpu_v4'):
        for p in (ROOT/'bottleneck_diagnostics'/name).iterdir():
            if p.is_file():pins[str(p.relative_to(ROOT))]=sha(p)
    syntax_paths=set(B.rglob('*.py'))
    reused=read(ROOT/'bottleneck_diagnostics/output_semantics_execution_v1/IMPLEMENTATION.json')
    for key in set(reused['source_sha256'])|set(design['source_sha256']):
        if key.endswith('.py'):syntax_paths.add(ROOT/key)
    checks=[];errors=[]
    for p in sorted(syntax_paths):
        row={'path':str(p.relative_to(ROOT)),'sha256':sha(p)}
        try:ast.parse(p.read_text());row['status']='PASS_SYNTAX'
        except (SyntaxError,UnicodeError) as exc:row.update(status='FAIL_SYNTAX',error=repr(exc));errors.append(row)
        checks.append(row)
    dump(B/'SYNTAX_RESULTS.json',{'status':'PASS_ALL_NEW_AND_ACTIVE_DEPENDENCY_PYTHON' if not errors else 'FAIL_SYNTAX',
      'new_directory_files':len(list(B.rglob('*.py'))),'files_checked':len(checks),'checks':checks,'errors':errors,
      'historical_failure_sources_preserved_not_in_active_syntax_scope':True,'elapsed_seconds':time.monotonic()-start,
      'tokenizer_loads':0,'model_loads':0,'GPU_calls':0})
    if errors:raise RuntimeError('Syntax gate failed; do not start CPU integration')
    for p in B.rglob('*.py'):pins[str(p.relative_to(ROOT))]=sha(p)
    for key,h in pins.items():
        if sha(ROOT/key)!=h:raise RuntimeError('Source changed: '+key)
    dump(B/'IMPLEMENTATION.json',{'design_sha256':DESIGN_SHA,'source_sha256':pins,'syntax_results_sha256':sha(B/'SYNTAX_RESULTS.json'),
      'CPU_budget':{'wall_seconds':120,'cleanup_seconds':5,'tokenizer_loads':1,'model_loads':0,'GPU_calls':0,'real_host_queries':0,'paid_API_calls':0,'artifact_bytes':16777216},
      'REAL_execution_authorized':False,'user_verbatim':'先修复这次语法错误，保留失败版本，在新目录先做全部 Python 文件的语法检查，再完成 REAL worker 的 CPU 集成检查。暂不加载模型或训练，保存完整日志和报告并同步 GitHub，检查通过后等我审核再恢复16请求诊断。',
      'recorded_utc':datetime.datetime.now(datetime.timezone.utc).isoformat()})
    dump(B/'AUTHORIZATION_PENDING.json',{'approved':False,'note':'CPU-only repair approved; REAL diagnostic requires subsequent user review.'})
    print({'status':'PASS_SYNTAX_AND_FROZEN_CPU_ONLY','files_checked':len(checks),'new_directory_files':len(list(B.rglob('*.py'))),'model_loads':0},flush=True)
if __name__=='__main__':main()
