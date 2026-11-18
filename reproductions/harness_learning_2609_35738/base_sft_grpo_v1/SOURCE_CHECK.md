# 本轮来源与复现缺口

2026-11-18 核对了原作者的 [SFT README](https://github.com/AlvinZH04/Harness-Learning/blob/13946cdeb24057cb3fcdb95c62c6faec642679c7/scripts/sft/README.md)、[官方发布页](https://github.com/AlvinZH04/Harness-Learning/releases) 和 [论文的 Hugging Face 页面](https://huggingface.co/papers/2609.35738)。官方 README 明示未包含教师语料。发布页没有发布记录，论文页面没有列出对应权重或数据链接。本轮未取得原始 SFT checkpoint、432条轨迹、官方固定题集或35B教师运行环境。

本轮按用户指示用 GLM-5.3 生成最多两条示范，原论文教师是 Qwen3.6-35B-A3B。学生和冻结 Executor 都采用同一份本地 Qwen3-1.7B NF4。源代码、补丁协议、Reasoning Gym 生成器和评分器沿用已验证的版本。仅分析这次资源适配的可运行性和先导结果。

首次 CPU 夹具将完整函数及其替换都放入补丁，超出本轮 768 token 界限。保留 `CPU_first_attempt.log`，改为用局部补丁作 CPU 检查。两条夹具不会进入学生训练。

