# Pi-RSI 实验代码 v1

**一条主循环，五个配置开关。** 先看 [实验配置](experiment.json) 和 [研究草稿](../discussion_docs/HARNESS_RSI_WORKING_DRAFT_v0.6.md)。默认在各组原来的 5 道反馈题上算奖励，开启 P2 缺陷池，独立评价只在全部轮次结束后执行。

> 这里说明通用实验控制器。Terminal-Bench 4.1 的十轮开发诊断有独立的[运行配置、缺测处理与结果说明](../experiments/pi_tb41/README.md)。该批次关闭独立评价，不能用通用模板直接重放。

## 先验证代码

在项目根目录运行，建议 Python 3.10～3.12。默认 JSON 配置只用标准库。YAML 需要 PyYAML。Linux 的隔离测试需要 Bubblewrap，数值测试需要 PyTorch，缺少依赖会标为跳过。

```bash
python -B -m pi_rsi plan pi_rsi/experiment.json
python -B -m unittest -v pi_rsi.test_protocol pi_rsi.test_worker pi_rsi.test_loss pi_rsi.test_normalization
python -B -m pi_rsi simulate pi_rsi/experiment.json --out /tmp/pi-rsi-demo-01
```

`simulate` 使用 4 个开关位的虚构程序、脚本化补丁和虚构评分。它会生成 `fixture_audit/REPORT.md` 并标记 `SYNTHETIC_ONLY`。其中没有大模型训练或真实解题。`plan` 只解析开关与上界，`check` 校验真实输入，二者均不发出模型请求。输出目录必须是新路径。

## 五个开关

| 配置字段 | 可选项 | 影响 |
|---|---|---|
| `harness.mode` | `static` / `reset` / `recursive` | 只保留 H0 / 每轮从 H0 修改 / 从上轮入选版本继续修改 |
| `engineer.trainable` | `false` / `true` | 冻结时也记优势，训练时两组分别计算 RLOO，再等权合并更新一次 |
| `mentor.level` | `L0` / `L1` / `L1-D` / `L2` / `L3` / `L4` | 五个级别加一个随机缺陷对照 |
| `hidden_scoring` | `false`（默认）/ `true` | 各组用自己的反馈题计分 / 两组用同一批额外隐藏题计分 |
| `task_pool.mode` | `P0` / `P1` / `P2`（默认） | 无池直接选拔 / 随机历史池 / 动态缺陷池 |

Static 使用冻结 Engineer、P0、L0 或 L1，不调用策略，只建 H0 供独立评价。Reset 只重置程序，选择历史、模型训练和池仍由各自的配置决定。做纯递归对照时，Reset 和 Recursive 都选冻结、L1、P0，使用相同题表、种子和预算。程序的历史摘要在两组均保留。

| 选题级别 | A 组 | B 组 | 合法任务池 |
|---|---|---|---|
| L0 | 随机 5 题 | 随机 5 题 | P0、P1、P2 |
| L1 | 随机新中心 + 4 个近邻 | 同 A，独立随机流 | P0、P1、P2 |
| L1-D | 同 L1 | 均匀随机抽缺陷 | P2 |
| L2 | 同 L1 | 十维历史特征，321 参数 MLP 在线拟合分支收益 | P2 |
| L3 | 同 L1 | 冻结 4B 根据源码、卡片和历史选编号 | P2 |
| L4 | 同 L1 | 同 L3，另用独立 LoRA 和探索基线学习 | P2 |

缺陷中心仅用于检索 5 道新题。池空时双探索，只有一张卡时直接选，L4 都不记作模型决策。已用公开题跨轮退出，两组同轮可以重合，记录实际重合数。邻居使用字符 1～3 元组的 TF-IDF 余弦相似度，稳定编号决胜。L2 的局部特征取自历史题组的汇总，不能解释成单道反馈题被救回的概率。

## 每轮结算

1. 在轮初一次选好两组，各 5 道公开反馈题。父程序执行后，各组独立生成 4 份补丁，彼此不看本轮对方的结果。收齐后以 `sealed.json` 封盘。默认每个候选只在本组原题上计分，沿用父程序反馈时的种子和得分。两组题目有重合时共用父程序的那一次执行。父程序原样副本复用原分。
2. 救回数为 u，改坏数为 v。选拔按 `(u-v)/N`，Engineer 奖励按 `(u-penalty*v)/N`。默认 `penalty=0.5`，组内优势为自身奖励减 `rho=0.5` 倍的其余候选均值。每个样本按响应序列的对数概率之和求梯度。合并梯度为零就跳过。冻结组不反传。
3. 各组选出合法、执行行为确有变化、净收益非负的最佳候选。净收益持平允许救回与回归同时出现。纯复制和仅改注释不入选。若无入围者，保留父程序。P0 或空池取最高净收益。P1/P2 从旧池均匀无放回抽最多 4 题，先比较抽查答对数，再比当轮净收益，仍平分用固定种子。都不及父版本时保留父版本。
4. P1 对已用的可复用反馈题按种子派生固定随机优先级，保留最小 32 项。P2 根据反馈题和旧池复查结果计算每道题的分歧度 `p(1-p)`。一道题上有执行结果的每份不同源码只有一票，含父程序。只在有分歧时新增或刷新，按最近分歧轮次、分歧度、编号保留前 32。两种池都在继承后刷新。P0 只写日志。
5. 分支选题收益为最佳非负净提升与候选平均奖励的等权和，先于历史抽查计算。L4 使用 `R_B - R_A`，只对 B 的真实编号求梯度，每 5 轮最多更新一次，尾窗有有效样本也结算。L3、L4 用独立于 Engineer 的适配器，新题随机动作不进入 Mentor 的似然。
6. `audit` 在全部轮次完成后独立调用冻结 Solver。每题跨版本复用同一个评价种子，源码相同就复用结果。输出按父子配对的救回与回归、末版相对 H0 的净变化、早期救回保留率、继承质量及运行成本。Reset 逐轮与 H0 比较。

**切换评分来源。** 默认奖励衡量改进原题的能力。A、B 题目难度可能不同，`round.json` 的 `reward_source`、`reward_ids` 和 `parent_correct` 记录来源、题号与各组父程序答对数。`scores.json` 的 parent 包含本轮计分题的并集，每个候选只与自己实际评分的题配对。泛化看独立评价。

将 `hidden_scoring` 设为 `true` 后，父程序和两组候选在每轮共用的 `scoring` 道额外隐藏题上计算奖励。若同时开启 P2，还会将有效候选放回各自的反馈题执行，结果单独保存到 `feedback_scores.json`，仅用于计算入池分歧。隐藏题和独立题都不入池。

**执行上限。** 5 轮、每组 4 份补丁和 5 道反馈题时，默认每轮最多 10 次父程序执行和 40 次候选执行。从第 2 轮起最多增加 12 次旧池复查。P0 上限 250 次，P1/P2 上限 298 次。额外开启 5 道隐藏题计分后，P0、P1、P2 的上限分别为 275、323、523 次，独立评价另算。每次任务至多 8 次 Solver 调用及 8192 个生成 token，均可配置。非法补丁默认得到 `-invalid_penalty=-1`，逐题结果记为缺失，不进入缺陷池或继承。基础设施错误触发停止。

## 接入真实运行环境

模板故意没有填写真实 Solver、Pi 版本和执行命令。未提供这些输入时，`check` 和 `run` 直接报错。以下 `run` 和 `audit` 会消耗模型与任务预算，需先完成项目实验登记。该包不自动改动原 AutoResearch 合同或替用户发起实验。

### 1. 绑定初始程序和题目

将已安装、可运行的 Pi 固定到某一提交和构建，指定实际加载的运行时文件。以已构建 JS 版本为例，下面路径为占位。选择所有允许 Engineer 编辑的文件，按同一范围冻结对照组。

```bash
python -B -m pi_rsi.snapshot /path/to/pi local/pi/H0.json dist/cli.js dist/core/agent-session.js
```

`H0.json` 是相对路径到 UTF-8 源码的映射。Engineer 默认输入上限 16,384 token，覆盖聊天模板、父程序、任务、轨迹和历史。输出最多 4,096 个新 token。两项分别计数，独立于 Solver 预算。这些是长度上限，启用训练前应在目标机器上实测反传显存。

Engineer 只提交一个含 `diagnosis` 和 `edits` 的 JSON 对象。每个局部补丁用 `path` 定位文件，用唯一匹配的原代码片段 `old` 替换为 `new`。整文件替换、截断输出和上下文不唯一的补丁会被拒绝。允许用空列表表示没有合理修改。只在内存中构造完整候选，原安装目录保持只读。未列入快照的文件不可修改。使用编译产物时必须编辑实际执行文件。现阶段不自动重建 TypeScript，也不自动截断大段源码，超出输入上限会明确中止。

任务清单 `tasks` 为 JSON 数组，下面仅示意字段。使用可信数据导入步骤生成 `group`，每个近重复簇只选一个代表。题号、归一化题面、group 重复均拒绝。默认 5 轮需至少 50 道公开题和单独的非空评价集。仅当 `hidden_scoring=true` 时额外需要 `rounds × scoring` 道 `split="score"` 的题。公开题默认允许入池，显式声明 `reusable=false` 可排除该题。独立题禁止复用。

```json
[
  {"id":"f01","group":"cluster1","text":"公开任务描述","split":"public"},
  {"id":"f02","group":"cluster2","text":"只用作本轮反馈的题目","split":"public","reusable":false},
  {"id":"a01","group":"cluster3","text":"独立任务描述","split":"audit"}
]
```

题面中不放答案和测试。训练时只把 public 题和已结算的可复用缺陷卡交给相应角色。独立题由评价端封存，真实运行应通过权限隔离数据准备、控制器和评价端。当前实现由可信控制器持有清单并按 split 做逻辑隔离。

### 2. 选择可信执行器

`solver.command` 是固定命令的 argv 数组。每次从标准输入接收一个 JSON 请求，返回一行 JSON。可以用自有隔离评测设施，也可以用本目录的 Linux 参考实现。宿主程序不直接执行模型给出的代码。

```json
{
  "snapshot":"your-frozen-model-id",
  "command":["/usr/bin/python3","-m","pi_rsi.pi_worker","local/pi/site.json"],
  "calls":8,"tokens":8192,"timeout":300
}
```

`site.json` 只供可信执行器读取。Pi 的 revision、Solver 名称和初始源码必须与配置一致。每题有独立干净工作目录和固定判分脚本，`prompt` 必须与题面一致。

```json
{
  "revision":"your-pinned-Pi-build",
  "solver":"your-frozen-model-id",
  "pi":"/opt/pi",
  "node":"/usr/bin/node",
  "entry":"dist/cli.js",
  "initial":"local/pi/H0.json",
  "tasks":{
    "f01":{"workspace":"/bench/f01/original","prompt":"公开任务描述","grader":"/bench/f01/grade.py"}
  }
}
```

Linux 参考执行器使用 `bwrap`、`/usr/bin/python3` 和本机 Linux Node。Pi 目录须包含运行时依赖，工作目录应准备好离线依赖。每次只复制指定任务工作区，在无外网的容器内只读挂载 Pi 和本次补丁，通过 [Pi JSON 模式](https://github.com/earendil-works/pi/blob/main/packages/coding-agent/docs/json.md)记录轨迹。[模型配置](https://github.com/earendil-works/pi/blob/main/packages/coding-agent/docs/models.md)仅使用占位密钥，宿主进程在环境变量 `PI_RSI_CHAT_URL`（完整 chat/completions 地址）和 `PI_RSI_CHAT_KEY` 中取得真实服务配置，不将真实密钥传入沙箱。端点需支持 OpenAI 风格的 SSE、seed、max_tokens 和流末 usage。固定温度为 0。若服务忽略 seed，需要另行记录。不要把密钥写入配置或 argv。

Pi 退出后再启动无模型连接的独立判分进程。`grade.py` 的工作目录是修改后的项目，退出码 0 为正确，1 为任务未通过，其余为环境异常。判分代码和测试依赖应来自可信来源，避免让候选改写判分标准。此执行器适用于可在上述 Linux 工作区运行的任务，尚未捆绑 SWE-Gym 官方镜像或验证器。

自有执行器需回传请求中的 `task, seed, source, pi_revision` 及固定的 `solver` 名称、`calls,tokens`。成功评分时返回 `status="scored"`、二值 `ok`、去时间戳的实际行为指纹 `behavior`、可公开的 `trace` 数组。编译或代码错误用 `status="invalid_program"`。评测故障应返回非零退出码。输入结构见 [backend.py](backend.py)。

### 3. 运行和恢复

请将配置模板中的 Qwen 路径替换为本地 4B 检查点。真实后端按原项目的 Transformers 5.4、PEFT 0.18.1、PyTorch 2.9.1、bitsandbytes 0.48.2 写成，使用 NF4、q/v LoRA、单样本重算和分块输出层。先做单轮显存与梯度检查，再按预算开跑。Windows 可直接做 JSON 配置和合成测试。以下示例在 WSL 项目根运行，先将模板复制到本地目录并填好输入。

```bash
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1
PY=python3
"$PY" -B -m pi_rsi check local/pi/run.json
"$PY" -B -m pi_rsi run local/pi/run.json --out local/pi/run01 --stop-after 1
"$PY" -B -m pi_rsi run local/pi/run.json --out local/pi/run01 --resume
"$PY" -B -m pi_rsi audit local/pi/run.json --out local/pi/run01 --evaluation local/pi/audit01
```

每个 `rNNN` 保存输入、采样 token、候选文件、逐次执行账本、评分、任务池、继承差异、模型适配器及优化器状态、哈希收据。恢复校验代码、配置、题表、初态和已提交轮次。中断在一轮内部时保留 `.pending` 并停止，不能据此自动重发请求。`check` 不检查服务连通性或加载模型。外部 Pi 构建、任务工作目录、模型仓库和判分脚本的不可变性还需由实验环境保证。
