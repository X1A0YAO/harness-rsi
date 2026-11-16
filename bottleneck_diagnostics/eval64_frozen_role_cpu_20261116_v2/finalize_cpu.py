"""Freeze review evidence, verify old artifacts, generate report. No model imports."""
import ast,difflib,hashlib,json
from pathlib import Path
from fm_common import B,ROOT,read,save,sha
def main():
    old=B.parent/'eval64_frozen_20261116_v1'
    cpu=read(B/'CPU_RESULTS.json');worker=read(B/'CPU_WORKER_RESULTS.json')
    assert cpu['status']=='PASS_ACTUAL_PEFT_FROZEN_ROLE_CPU'
    assert worker['status']=='PASS_SOURCE_ASSET_AND_UNAPPROVED_ENTRY_DENIAL_CPU'
    pins=read(old/'IMPLEMENTATION.json')['source_sha256']
    for p,h in pins.items():assert sha(ROOT/p)==h,p
    archive=read(old/'publication/ARCHIVE.json')
    for r in archive['members']:assert sha(ROOT/r['path'])==r['sha256'],r['path']
    for r in archive['parts']:assert sha(old/'publication'/r['path'])==r['sha256']
    assert sha(old/'publication/COMPLETE_EVALUATION.zip')==archive['archive_sha256']
    syntax=list(B.glob('*.py'))
    for p in syntax:ast.parse(p.read_text(),filename=str(p))
    diff=[]
    for n in ('fm_runtime.py','fm_common.py'):
        diff.extend(difflib.unified_diff((old/n).read_text().splitlines(True),(B/n).read_text().splitlines(True),fromfile='failed_v1/'+n,tofile='cpu_fix_v2/'+n))
    with (B/'DIFF_FROM_FAILURE.patch').open('x') as f:f.write(''.join(diff))
    save(B/'FINAL_CPU_AUDIT.json',{'status':'PASS_CPU_REPAIR_FINAL_AUDIT','old_source_pins_unchanged':len(pins),'old_archive_members_unchanged':len(archive['members']),'old_archive_and_transport_unchanged':True,'new_Python_files_syntax_checked':len(syntax),'REAL_evaluation_authorized':False,'real_model_loads':0,'GPU_operations':0,'updates':0})
    lines=['# PEFT冻结角色修复：实际依赖CPU集成通过','',
      '**PASS，仅限CPU实现检查。64题评价未恢复，等待用户审核。** 失败版本与旧数据均保留，新目录独立。','',
      '## 修复内容','',
      '新增FrozenEvaluationRoles并接入本目录fm_runtime.py。旧PEFT在退出disable_adapter后会重新启用adapter并设为可训练；修复在该上下文完全退出后的finally重新requires_grad_(False)，正常/异常路径均处理。',
      '角色入口和forward检查requires_grad=False、grad=None；整个角色在no_grad下执行。意外可训练状态在入口拒绝，forward也拒绝；不以清空grad掩盖异常。保留Executor eval/全部adapter禁用、Proposer train/dropout0和严格确定性开关及退出恢复。旧训练角色和训练代码不修改。','',
      '## 实际依赖检查','',
      f'已安装版本：{cpu["actual_dependency_versions"]}。使用真实PeftModelForCausalLM、get_peft_model与两个实际LoRA层，底层是随机两个Linear层的CPU夹具；没有构造Qwen/Transformer语言模型、读取保存权重或调用预训练加载接口。',
      f'**{cpu["check_count"]}项检查、{cpu["actual_PEFT_root_forwards"]}次CPU夹具forward**，耗时{cpu["elapsed_seconds"]:.3f}秒，峰值RSS {cpu["peak_RSS_KiB"]} KiB。检查逐项结果、角色trace和实际依赖源码SHA在CPU_RESULTS.json。','',
      '- 旧生产角色＋实际PEFT接口的负对照：重新启用后出现可训练adapter，成功复现。',
      '- 修复版连续32次Executor角色后恢复夹具参数，再执行192次Proposer角色，全部保持冻结、无grad和无autograd输出图。',
      '- 每次forward检查角色、模式、adapter开关及no_grad；退出后检查冻结、owner清理、确定性状态。',
      '- Executor和Proposer体内异常退出、嵌套/未知角色、无owner forward、入口和forward时意外可训练状态均验证。',
      '- 两份CPU夹具参数切换后，禁用adapter的Executor输出逐位不变，启用adapter的Proposer输出变化；夹具参数恢复后逐位一致。',
      '- 禁止CUDA初始化、保存权重读取、反向、optimizer构造与网络；CPU夹具手工赋值只用于模拟参数切换，不是Qwen训练。','',
      '## 来源、入口与评价资产','',
      f'旧失败目录{worker["old_direct_files_verified"]}个清单文件校验通过；旧{len(archive["members"])}个原始归档成员、分块及zip SHA全部未变。旧{len(pins)}个运行来源pin未变。复制的六份评价资产逐文件SHA一致，未换题、读取query结果或改选题规则。',
      '新版runtime已静态验证接入FrozenEvaluationRoles；默认worker/activate/launch三入口都在loader前因未授权拒绝，没有创建REAL scope、reservation或运行目录。AUTHORIZATION_PENDING.json为false。',
      'DIFF_FROM_FAILURE.patch保存改动差异；新增角色与测试源码单独保存。LEGACY_EVALUATION_PLAN.md仅保留旧预算和协议参考；当前RUN_PLAN.md明确仅CPU修复授权。','',
      '## 限制与下一步','',
      '本轮没有NF4/CUDA/真实Qwen端到端验证，也没有64题结果。CPU线性LoRA接口证明真实PEFT角色副作用已覆盖，不能替代量化层和真实模型推理验证。adapter恢复hash、真实参数布局及基座隔离检查仍应保留于后续已授权评价。',
      '本轮0次Qwen或已保存adapter加载、0 GPU、0 backward、0 optimizer.step、0付费API；未追加训练。',
      '**GO：可以审核修复和CPU证据；GPU评价仍待审核。** 用户最新指令要求“检查通过后等我审核再恢复64题评价”，本轮据此停止，不发起恢复或再次请求确认。','']
    with (B/'REPORT.md').open('x',encoding='utf8') as f:f.write('\n'.join(lines))
    newpins={p.relative_to(ROOT).as_posix():sha(p) for p in B.rglob('*') if p.is_file() and '__pycache__' not in p.parts}
    save(B/'IMPLEMENTATION.json',{'source_sha256':newpins,'status':'CPU_ONLY_REVIEW_BUNDLE','REAL_authorization':False})
    print('PASS final audit and report; old raw members',len(archive['members']),'new pins',len(newpins))
if __name__=='__main__':main()
