# Reasoning Gym 资源适配试验：真实代码修改，GRPO / RLOO

本目录独立于历史菜单实验。用户授权先复现 Harness Learning 再修改，并明确要求将
RLOO 纳入实际小规模对照。冻结官方源码 13946cdeb24057cb3fcdb95c62c6faec642679c7。
原始代码、历史权重、报告及日志不覆盖。所有失败都保留，不用失败后的剩余预算扩题。

## 复现范围及偏差

原始 SFT 权重、432 条教师轨迹、带反馈 RL 池、固定评价集和日志不在官方仓库；
README 声明待发布。另检查官方 releases、论文/Hugging Face 入口，未发现可下载
的匹配产物；这不是证明所有平台都不存在。因此不能复现原版 SFT→RL 或论文数值。
本轮只能验证原版协议/奖励及单卡缩小实现，不把 Base→RL 冒充原版初始化。

复用官方 parser、SEARCH/REPLACE、CHANGE_MANIFEST、static_check、奖励 ladder、
Reasoning Gym v0.1.25 + 官方 grader_tree.patch（必须通过官方 hash check）。
冻结 Solver；从原始单调用 seed 开始。候选是真实 Python 源码，可局部修改提示、
控制流或加入计算工具；不使用预设动作菜单、答案格式额外0.5分、隐藏答案或 BASE 回退。
候选运行在独立 CPU 进程，评分留在父进程，公开反馈与奖励题/独立评价分开。

资源偏差：同一现有 Qwen3-1.7B NF4，fresh LoRA r8/alpha16/q_proj,v_proj/dropout0，
替代 Qwen3.5-4B 和 SFT 初始化。单卡顺序角色切换替代 verl/Ray/vLLM 多GPU运行；
复用旧依赖只读路径的新 Python3.10 overlay，不安装进历史环境。
Proposer 禁用 thinking，最大768新token，输入最多6144token；Solver最多384新token，
总上下文最多6912，不截断输入，超限停。短输出可能直接使协议失败，必须报告。
这些预算与原文 12k/16k/32k 差别显著，失败不能直接归因算法或1.7B能力极限。

## 预先固定的配对设计

seed42。训练族 maze（原单步池），独立泛化族 count_primes（官方 OOD panel）。
原始默认任务生成设置，不根据成绩换难度或换题。使用预先生成的不同 seed：
feedback 2026111701、train_reward 2026111801、heldout 2026111901。
CPU 首次准备发现生成器使用 seed+index：原草案相邻seed导致重叠，已保留失败版并
在任何模型执行/真实成绩出现前改为间隔100，逐题哈希再次检查；未按成绩筛题。
每切片2题；保存全文、答案/metadata，答案只交评分器，Proposer只见 feedback 切片。
固定 parent 均为官方 baseline.py，不引入未发布的强父池。

两方法从同一 fresh adapter 和同一 optimizer 初始状态开始；每方法仅1个训练上下文，
K=4个独立有放回代码候选，共8候选，每候选同2道奖励题、相同配对 Solver seed。
每臂1次 AdamW 更新（lr1e-6, betas.9/.999, eps1e-8, wd0, max_grad_norm1）；
全同奖组严格跳过优化器。不从过期 on-policy 数据重复更新。两臂顺序执行且重置初始化。
原版40上下文×8候选×25题×16轮已明确缩小；本轮不能回答样本效率/统计显著收益。

GRPO：A=(r-mean)/(sample_std+1e-6)，token-level exp(logp-logp_old)，clip[.8,1.2]，
默认 token-mean（按所有有效completion token平均），KL=0,entropy=0,epoch=1。
缓存绑定 prompt+completion+support+参数哈希；单次 on-policy 更新，更新前 ratio应≈1，
因此本轮 clipping通常不激活，不宣称检验了多轮 PPO 稳定性。
RLOO：A_i=r_i-mean(r_others)，loss=-mean_i[A_i sum_t logp_i,t]，完整序列（含生成EOS），
无长度归一化，无clip/KL/critic，1个on-policy更新。记录两者不同优势/梯度尺度。
采样均采用 T=.6/top_k20/top_p.95。每token保存实际截断support并对该分布计算
logp/PG，避免把截断采样直接当原始softmax的无偏on-policy样本。该点是显式适配差异；
重算前必须核对support及概率一致。EOS计入，PAD不计入；到cap未EOS的轨迹原样标记
truncated，不补造EOS，不修复/续写输出。

## 执行顺序与硬上限

1. CPU：源码/依赖身份、官方梯度目标对照、完整梯度有限差分、mask/EOS、旧概率绑定、
   parser/manifest/非法patch/奖励每分支、数据隔离、实际依赖的worker集成。
2. 新鲜Windows commit余量≥12GiB、GPU空闲≥4GiB，原生模型hash检查；否则不加载。
3. 一次模型加载。先运行 seed feedback、初始Proposer(每族2候选)、独立评价；
   必须有模型真实生成且可运行的非no-op代码patch；否则停止学习阶段，报告接口瓶颈。
4. 非零真实奖励组才能做真实梯度gate（有限、重复稳定）与更新。不能用人工reward或
   人工patch制造“真实任务学习”信号。随后各臂最多1个训练组、各1更新，再独立评价。
5. 只有训练/执行gate通过才考虑极小two-step分支；反馈必须来自独立feedback题，
   两步和重复one-step使用同等总执行预算；若60次剩余额度不足则明确未做，不借题预算。

全轮模型阶段≤60分钟，加载≤1次，Proposer请求≤24，Solver请求≤60，
真实Executor任务执行≤60，生成token≤41472；teacher-forced forward≤20，
backward≤12（含gate）、optimizer step≤2，Proposer/Solver外部API=0。
用户另行明确授权实验室 GLM 作研发助手；已开2个独立代码/数学审查，不参与任务执行，
不提供独立测试答案，其调用及可获得成本单列于 GLM_ASSISTANCE.json。
不自动翻倍总预算。固定baseline（公开规则的Python计算工具）不训练、单独列成绩。
最多预留4次seed重复执行估计方差；样本不足时不声称已可靠分离执行噪声。

任何OOM、非有限值、概率/角色/数据边界失配、进程超时、基础设施异常、资源越限：
立即停止整个模型阶段，不重试、不自动重载、不降精度/扩预算。正常候选解析/编译/运行
失败按原版奖励记录，不当成基础设施失败；不回退或选择性丢弃失败样本。
运行时commit余量<4GiB停止；每次请求检查预算。收尾独立≤30秒，失败照实保存。

## 报告标准

保存所有prompt/原始候选/源码/manifest/逐题请求与响应/评分/错误/实际logp/A/梯度范数/
权重与optimizer状态/源码配置哈希/计数。独立评价不把validity ladder称任务收益；
报告成功数/样本量及配对差、不确定性。零更新时不称训练成功；初步负结果不调参补救。
正式ACL证据仍需原版材料、更长输出、跨族多seed和可承担的独立评价，不能由小试代替。
