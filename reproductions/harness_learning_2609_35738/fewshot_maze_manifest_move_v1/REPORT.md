# 迷宫补丁 manifest 移位 · 离线诊断

**只移动 manifest 后，两个候选均通过原解析和应用。** 四次候选×题执行均进入题面解析，随后走向 Solver fallback。没有一次进入 BFS。四个 fallback 请求都缺少匹配缓存，因此本轮无候选实测题分，确认救回 0 道。

## 逐候选结果

| Seed | 补丁应用 | `maze_score_seed_0` | `maze_score_seed_1` | BFS 执行及贡献 | 满分 / 已评分（计划） |
|---|---|---|---|---|---|
| 4301 | 通过 | 未测，fallback 缓存未命中 | 未测，fallback 缓存未命中 | 两题均未进入 BFS，对答案无贡献 | 0/0（2） |
| 4302 | 通过 | 未测，fallback 缓存未命中 | 未测，fallback 缓存未命中 | 两题均未进入 BFS，对答案无贡献 | 0/0（2） |

两道原题的起点/终点分别为 `H` → `}`、`<` → `@`。两个候选在源码中都把 `S` 当起点，把 `i` 或 `f` 当终点。隔离执行与缓存复放的轨迹一致，4301 在两个题上均到达 `_parse_grid` 的第 27 行空结果返回，4302 均到达第 28 行。四条轨迹都记录到随后发出的 Solver fallback 请求，`_bfs` 的函数体和队列循环均无执行行。

配对 Solver seed `600100` 与 `600120` 保持一致。缓存中的原 Harness 请求使用 32768 的声明上限和 temperature 0.7，两个补丁的 fallback 使用 4096 和 temperature 0.0，system 消息也不同。按题目、seed、精确消息与参数匹配时，四次均未命中。现存该配对 seed 的归档生成只有原 Seed 的两条。主执行在未匹配的请求处停止；带行追踪的复放核对了同一个请求，未给候选补造答复。四个 `null` 分均表示未测。

原 Harness 逐题分数为 **0.5、0.0**，满分 **0/2**，均分 **0.25**。按两个题目 ID 取满分救回并集，目前为空，两道题的候选最终结果仍待测。本轮无未应用的重排候选，也没有观察到已经完成执行并被评判为错的作答。

## 唯一字节变换

两条原始回复从已校验的 2048-token 归档提取。每条由 `M + LF + P` 变为 `P + LF + M`，其中 M 是完整 marker 和原 JSON，P 是原补丁文本。总字节数不变，反变换与原文逐字节相等。原文、重排文及独立 SEARCH、REPLACE、manifest 和 JSON 的完整 SHA-256 均记录在摘要中。

| Seed | 原文与重排文 | 原补丁字节数 | 前后相同的补丁 SHA-256 |
|---|---|---:|---|
| 4301 | [原文](few_shot_maze_1_2048_original.txt) · [重排](few_shot_maze_1_2048_moved.txt) | 4906 | `399dde67f735c8e308ec344a70cfe2b7cab1e5b4d9d87dc37b65e46ab3138ed3` |
| 4302 | [原文](few_shot_maze_2_2048_original.txt) · [重排](few_shot_maze_2_2048_moved.txt) | 4327 | `21cfc9e687f8606519a86cce39f22484e0d899136f19f01d9b5371ab193638d8` |

原始生成的补丁通过率仍为 **0/2**，移位后的 **2/2** 是离线诊断结果。沿用官方 grader 指纹 `f953b6aa3fcc3a63` 和原隔离任务入口。本轮无模型加载、采样、外部模型请求或更新。 [逐题轨迹与哈希](SUMMARY.json) · [原 2048 复跑](../fewshot_maze_cap2048_v1/REPORT.md) · [归档清单](publication/EVIDENCE_MANIFEST.json)
