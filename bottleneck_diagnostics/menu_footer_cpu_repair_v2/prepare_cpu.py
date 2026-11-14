"""Freeze CPU-only repair and historical preservation pins before execution."""
import ast,datetime
from factor_common import B,ROOT,DESIGN,DESIGN_SHA,read,sha,digest,dump
def main():
    old=ROOT/'bottleneck_diagnostics/menu_footer_execution_v1'
    design=read(DESIGN/'PENDING_SCOPE.json')
    if digest(design)!=DESIGN_SHA:raise RuntimeError('Approved design changed')
    pins=dict(read(old/'IMPLEMENTATION.json')['source_sha256'])
    for p in old.iterdir():
        if p.is_file():pins[str(p.relative_to(ROOT))]=sha(p)
    for p in B.iterdir():
        if p.suffix=='.py':ast.parse(p.read_text());pins[str(p.relative_to(ROOT))]=sha(p)
    for p,h in pins.items():
        if sha(ROOT/p)!=h:raise RuntimeError('Source/preserved result changed: '+p)
    dump(B/'IMPLEMENTATION.json',{'design_sha256':DESIGN_SHA,'source_sha256':pins,
      'CPU_budget':{'wall_seconds':120,'cleanup_seconds':5,'tokenizer_loads':1,'model_loads':0,'GPU_calls':0,
        'real_host_queries':0,'paid_API_calls':0,'artifact_bytes':16777216},
      'REAL_execution_authorized':False,'authorization':'Current user permits CPU repair only; review required before REAL diagnostic',
      'user_verbatim':'先修复 tuple/list 一致性比较问题，保留本次失败版本，在新目录完成 CPU 集成检查并保存差异日志。暂不加载模型或训练，检查通过后同步 GitHub，等我审核再恢复16请求诊断。',
      'recorded_utc':datetime.datetime.now(datetime.timezone.utc).isoformat()})
    dump(B/'AUTHORIZATION_PENDING.json',{'approved':False,'kind':'CPU_ONLY_REPAIR_REAL_DENIED','note':'No REAL execution authorization in this version.'})
    print({'status':'FROZEN_CPU_ONLY','pins':len(pins),'model_loads':0,'REAL_authorized':False},flush=True)
if __name__=='__main__':main()
