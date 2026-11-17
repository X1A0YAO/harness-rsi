# CPU 准备失败与修复记录（任何 GPU 加载之前）

- WSL 默认 Python3.13 与历史 torch 的 Python3.10 ABI 不匹配：初版脚本主动拒绝；
  保留 bootstrap_failed_v1.py、BOOTSTRAP.log。旧依赖环境未修改。
- Python stdlib venv 复制 uv 可迁移解释器后无法找到标准库/ensurepip：改用 uv venv，
  前两个失败目录保留在 /home/lxy，实际独立环境为 *py310-uv-env。
- git clone TLS中断；归档传输超过5分钟被主动终止；Windows TLS握手失败。
  有界逐blob获取成功大部分、12个文件失败（RG_ACQUISITION.json）；随后通过
  GitHub connector 的固定commit读回这12个文件，逐Git blob SHA核对，未放松TLS。
  4个大于1MB、与 maze/count_primes 无关的语料文件没有下载，完整 omission 清单保留。
- Windows checkout 的官方 .patch 是 CRLF，直接 git apply 不匹配 LF 源码。
  只在本目录新增LF副本，未修改 upstream；最终grader源码树hash与官方完全一致。
- 新环境首次依赖解析超时/离线缓存不足；启用系统证书后解析成功，但15秒下载超时。
  45秒、零网络自动重试的同一依赖集合完成安装；所有新包只进入独立环境。
- bootstrap 的 uv list 合并stderr后不能直接json.loads，且反向补丁检查缺少
  --unsafe-paths：两处CPU脚本错误已修复；所有失败命令保留 BOOTSTRAP.log。
- CPU有限差分夹具的 old=x.detach() 与被扰动输入共享存储，导致数值梯度为0。
  改为 detach().clone() 固定旧策略。初次失败源、日志及结果保留；后续CPU数值检查通过。
- 首次数据准备逐题hash发现相邻seed的第1题与下一切片第0题重叠（生成器seed+index）。
  准备在资产落盘和模型执行前停止；保留PLAN/prepare失败版，改为seed间隔100，
  再次检查全切片题目hash唯一。此修复不看任务分数、不筛选题目。

这些是CPU准备/依赖修复，不是模型失败重试。GPU执行仍有独立的一次性latch，
实际模型阶段失败后不得自动恢复。

首次完整集成56通过、1失败：反馈被嵌入JSON，换行转义使“原文完整展示”检查失败。
改为逐题公开文本块（保留原问题换行、模型回答与公开分数），不加入reference答案；
CPU测试同时显式加载生产的 pinned prompt 环境变量。失败测试源、日志、JUnit保留。

第二次完整集成57通过、1失败：真实官方ladder返回0.30000000000000004，夹具直接
与Python字面量0.3比较。两算法逐候选奖励相等检查仍为严格相等；对解析数值0.3的
夹具改为1e-12容差，不改变实际reward或零优势判定。保留v2日志，单独重跑该失败用例。
