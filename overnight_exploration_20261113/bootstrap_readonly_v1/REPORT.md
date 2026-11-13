# 只读定位：残留环境找不到标准库

**COMPLETE_READONLY_DIAGNOSTIC。** 四个预注册CPU子进程均按计划执行一次，约0.58秒。
没有创建环境、运行pip命令/ensurepip.bootstrap、安装包、执行checker或加载模型。
所有已有cfg、解释器字节、旧失败/源码/fixture锚点SHA在前后相同。

| 对象 | 结果 |
| --- | --- |
| 原训练venv解释器路径 |启动成功；encodings/ssl/zlib/ensurepip可导入 |
| 失败环境中复制的解释器 |启动失败；base_prefix落到/install，缺少encodings |
| 解析后的物理基础解释器 |启动成功；标准库导入成功 |
| 原解释器只读导入捆绑pip wheel |zip校验通过，pip23.0.1可导入；未调用安装 |

原venv的`sys._base_executable`仍是它自身的venv路径。先前新环境的cfg记录
`home=/mnt/d/Proj/harness-rsi/.venv-round1/bin`。失败解释器的完整stderr现在明确
显示它在/install下搜索标准库，随后报`ModuleNotFoundError: encodings`。
物理基础解释器位于UV管理的CPython3.10.22目录，能找到自己的标准库。

因此目前直接失败点是解释器的标准库定位，而非已安装checker依赖的兼容性：旧
尝试尚未下载这些依赖。只读对照支持“用物理基础解释器创建隔离环境”的修复候选，
但本诊断本身没有实测环境创建或判分成功，也不证明其他潜在安装问题不存在。

完整stdout/stderr、解释器路径与文件SHA见[RESULTS.json](RESULTS.json)。没有修改
PYTHONHOME、旧cfg或训练环境。读取捆绑pip不等于执行pip安装或重试旧setup。

后续一次有限的CPU依赖修复将另记为**累计第2次环境准备**，保持旧失败终态，
不伪装成首次成功，也不重试模型实验；范围见[修复计划](../verifier_repair_v2/PLAN.md)。
