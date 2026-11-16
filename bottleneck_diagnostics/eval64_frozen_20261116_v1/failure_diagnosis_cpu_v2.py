"""Reproduce installed PEFT flag side effect without importing Torch or loading weights."""
import ast,hashlib,json,shutil,sys
from pathlib import Path
from fm_common import B,read,save,sha,verify
def main():
    src=Path(sys.executable).resolve().parent.parent/'lib/python3.10/site-packages/peft/tuners/tuners_utils.py'
    # The venv executable resolves to system Python; use the known venv installation path.
    src=B.parents[1]/'.venv-round1/lib/python3.10/site-packages/peft/tuners/tuners_utils.py'
    tree=ast.parse(src.read_text());cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and any(isinstance(x,ast.FunctionDef) and x.name=='enable_adapters' for x in n.body))
    methods=[x for x in cls.body if isinstance(x,ast.FunctionDef) and x.name in ('enable_adapters','set_adapter')]
    code=ast.Module(body=[ast.ClassDef(name='InstalledMethods',bases=[],keywords=[],body=methods,decorator_list=[])],type_ignores=[])
    ns={};exec(compile(ast.fix_missing_locations(code),str(src),'exec'),ns)
    class Param:
        requires_grad=False
        def requires_grad_(self,v):self.requires_grad=v
    class ModuleDict(dict):
        def requires_grad_(self,v):
            for p in self.values():p.requires_grad_(v)
    obj=ns['InstalledMethods']();p=Param();obj.adapter_layer_names=['lora'];obj.lora=ModuleDict(default=p);obj.active_adapters=['default']
    flags=[p.requires_grad];obj.enable_adapters(False);flags.append(p.requires_grad);obj.enable_adapters(True);flags.append(p.requires_grad)
    assert flags==[False,False,True]
    assert not any(x in sys.modules for x in ('torch','peft','transformers','bitsandbytes'))
    verify();save(B/'FAILURE_DIAGNOSIS_CPU.json',{'status':'PASS_INSTALLED_PEFT_FLAG_SIDE_EFFECT_CPU','source_path':str(src),'source_sha256':sha(src),'requires_grad_before_disable_after_disable_after_enable':flags,'language_model_loads':0,'GPU_operations':0,'parameter_updates':0,'limitation':'Failed worker recorded combined requires_grad/grad guard, not per-parameter flag census. CPU shows a sufficient source-level explanation, not a live-state replay.'})
    # Preserve mechanically generated partial-analysis values, then explicitly mark missing values.
    shutil.copyfile(B/'REPORT.md',B/'REPORT_GENERATED_UNCORRECTED.md')
    shutil.copyfile(B/'ANALYSIS.json',B/'ANALYSIS_GENERATED_UNCORRECTED.json')
    a=read(B/'ANALYSIS.json');failure=read(B/'real_execution/worker_failure.json')
    a['counter']=failure['counters'];a['failure']=failure
    a['initial_terminal_same_configuration_fraction']={'full':None,'masked':None}
    a['missing_evaluation_reason']='Stopped after support feedback before first policy score; zero query executed; no paired estimates or uncertainty intervals available.'
    (B/'ANALYSIS.json').write_text(json.dumps(a,indent=2,allow_nan=False))
    report='''# 64题独立评价：冻结状态检查失败，停止

**STOP，本轮未完成64题评价，不重试。** 两份v6 adapter来源、布局、参数hash加载核验通过；执行16道support的32个Executor请求后，在切换回初始adapter时触发`Evaluation acquired gradient state`。未开始Proposer评分、策略封存或query评价。

实际：一次基座/Tokenizer加载，32 Executor、0 Proposer评分、0反向、0 optimizer构造、0更新、0付费API。2148生成token，9732 fed token；378.846589秒。原五策略query正确率、严格合法率、救回/回归、配置频率/相同比例、概率熵变化和配对不确定性全部**缺失**，不能填0或沿用旧8题结果。PAIRED_OUTPUTS.csv仅含表头，没有query结果。

## 失败诊断与CPU检查限制

初次加载时全部参数冻结。现有role在Executor阶段使用PEFT disable_adapter，退出恢复adapter。已安装PEFT的enable_adapters(True)调用set_adapter，后者会把active adapter的requires_grad设置为True。只在加载时requires_grad_(False)不足以保证经过role切换后仍冻结。

事后CPU直接提取已安装依赖的两个方法，以最小假参数对象复现了标志False→禁用后False→重新启用后True；不导入Torch/模型、不加载权重、不触碰GPU。来源和hash见FAILURE_DIAGNOSIS_CPU.json。这为失败提供充分的代码层解释，但worker只记录了requires_grad/grad联合检查，没有逐参数标志快照，不能假装已经重放真实现场。

运行前的15项CPU控制验证了流程、预算和无反向接口，fixture未模拟PEFT恢复adapter时的requires_grad副作用。这是此次集成检查的覆盖缺口。保留失败源文件；后续修复须在新版本验证role退出后的冻结恢复，并增加实际依赖行为的CPU控制，再另行决定是否恢复评价。此次没有修复后自动加载或重跑。

## 数据、来源与缺失项

64道新query和16道新support来自固定GSM8K版本，按预先固定题目哈希选取，排除历史题ID/预留集合和规范化题目重复；原8题不混入。全部ID/文本hash/排除来源见assets和DATA_AUDIT.json。选题没有使用gold或本方法输赢；CPU在选题后生成gold sidecar。REAL没有读取query gold，未封存任何策略选择。

预定8个episode，各2support和8query，五策略共享父反馈；原始support输入输出保留。64题若完成也只有8个独立适配单元。预算640query+32support=672 Executor、192评分、一次加载、3小时、512MiB；未用余额继续实验。

两份源adapter文件事后SHA仍与v6一致。终点基座/quant checksum复核和fresh最终内存快照因失败路径未执行，明确缺失。owned进程清理确认，无存活进程；失败不表示发生了参数更新，0更新计数与无optimizer路径均有日志支持。

ANALYSIS_GENERATED_UNCORRECTED.json和REPORT_GENERATED_UNCORRECTED.md保留通用生成器原始输出，其中无观测时的相同配置比例0为不适当默认值；最终ANALYSIS已改为null，本报告明确缺失。旧文件仅供审计，不作研究结论。

**STOP本次执行；MODIFY工程实现。** 当前无法回答扩大评价后训练是否更可靠，不产生新的正负收益结论。保存日志与报告同步GitHub后停止，等待用户决定下一步。未追加训练、权重实验或模型加载。
'''
    (B/'REPORT.md').write_text(report,encoding='utf8')
    print('PASS CPU dependency reproduction; final report explicitly marks all query metrics missing')
if __name__=='__main__':main()
