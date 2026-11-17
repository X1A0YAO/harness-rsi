# 复现（仅CPU标准库）

历史日志路径基于仓库根目录；SOURCE_MANIFEST.json列出所有输入SHA。
脚本从保存的CSV和完整pipeline读取正确率标签，不重跑解析/模型、不访问API。
analyze.py和analyze_failed_v1.log保留首次CSV列名兼容失败，不使用其结果。
使用修订版analyze_v2.py；report.py生成说明与全部表，audit.py独立复核。

```bash
cd /mnt/d/Proj/harness-rsi
.venv-round1/bin/python -B bottleneck_diagnostics/reward_lambda_offline_20261117_v1/analyze_v2.py
.venv-round1/bin/python -B bottleneck_diagnostics/reward_lambda_offline_20261117_v1/report.py
.venv-round1/bin/python -B bottleneck_diagnostics/reward_lambda_offline_20261117_v1/audit.py
```

输出使用排他写入，不能覆盖本目录已有结果。独立复现请复制脚本到同层一个新的空目录，
或先在独立checkout中执行；保留目录层级，使ROOT仍为仓库根。不要删除或覆盖旧实验。
结果无随机采样，精确Fraction重评分确定；CPU公式测试使用合成二值表，不当真实结果。

42个集合包括相互重叠的整表、逐题与重复训练组；不是42个独立试验。没有跨来源汇总总收益，
没有tie-break模拟，没有lambda调参后的确认性验证。
