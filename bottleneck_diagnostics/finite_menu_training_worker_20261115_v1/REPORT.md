# Worker版本1：流程CPU通过，通用哈希标量边界后续修订

完整worker、engine、角色切换、监督与收尾代码保留。12文件语法和264来源pin通过，
65项CPU流程控制通过；16.255秒、峰值25860KiB。全部context为CPU虚拟硬件替身，
实际模型加载、GPU、optimizer/参数更新、付费API均0。

完整流程包含116pipeline/232 Executor回调、16虚拟step和17虚拟backward；这些不是
Qwen或真实训练结果。6类故障注入停止、不重试；默认CLI拒绝未授权执行；监督器
只清理本次拥有的测试子进程。worker/父进程完整日志在cpu_execution。

随后通用byte hash源码检查发现rank-zero float tensor的dtype-view边界；独立CPU
probe确认报错，14.459秒、481468KiB，0反向/更新。现有bitsandbytes.as_dict会把
nested_offset转为Python float，因此未证明当前Qwen模型一定触发此问题；没有
实际NF4加载失败，也不能把它描述为修复了一次真实GPU故障。

本版不创建执行scope、不批准运行；v2在新目录修复通用scalar导出并增加独立字节
oracle检查及重新跑worker CPU集成。此处已通过的流程检查仍保留其实际范围。
原B线512MiB VJP失败、此前模型权重及日志均未修改或重试。
