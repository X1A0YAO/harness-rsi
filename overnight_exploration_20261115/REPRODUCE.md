# 只读复算，不重新调用模型

使用现有完整项目目录。若从GitHub clone，先按各历史ARCHIVE清单恢复其来源依赖，
保留相对路径；原生模型缓存和训练adapter不需要加载。不要运行authorize/launcher来
“重现分析”：今晚模型预算已结束，任何新模型工作必须另有授权。

本包完整新CPU/REAL日志在publication/ARCHIVE.json及NIGHT_LOGS.part*.bin。
两个worker版本的CPU日志各在其publication目录。分块和zip所有成员都有SHA256；
原始文件仍保留本地。以下命令只重组到新的zip，不覆盖任何旧数据：

```sh
/usr/bin/python3 -B bottleneck_diagnostics/finite_menu_training_worker_20261115_v2/reassemble_cpu_logs.py \
  overnight_exploration_20261115/publication --out /mnt/d/Proj/harness-rsi/overnight_exploration_20261115/night_logs_unique.zip
```

在一个不存在的新输出目录复算新8题统计、COMA微型数学和490个已知表划分：

```sh
CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 timeout 120s /usr/bin/python3 -B \
  overnight_exploration_20261115/replay_analysis.py --out /mnt/d/Proj/harness-rsi/overnight_exploration_20261115/replay_unique
```

脚本验证所有归档分块/成员，安全恢复到新目录，调用未改的生产分析代码及其来源
gate，不导入Torch/HF/PEFT/BNB。比较除elapsed/RSS外的结果；差异即失败，不重算
任务reward、不生成模型输出、不改变原数据。重复执行请使用另一个新目录。

已执行的只读复算回执为READ_ONLY_REPLAY_RESULT.json。源代码、完整输入、严格
评分版本、任务选择、日程、scope/授权来源和预算均保留；不将CPU虚拟回调当模型执行。
首次临时目录复算报告通过，但后续读取/tmp回执时该路径不可用；因此增加一次持久
目录复算并保存回执。两个步骤均0模型请求；为CPU预算保守计入两次120秒硬上限。
