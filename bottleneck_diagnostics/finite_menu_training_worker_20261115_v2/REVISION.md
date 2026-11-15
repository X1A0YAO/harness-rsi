# Revision2：标量tensor byte导出与新增CPU运行时检查

v1的65项worker/engine CPU流程控制通过，完整代码/结果/故障注入保留，不覆盖。
随后独立CPU探针确认旧通用`contiguous().view(uint8).flatten()`不支持float32标量：
`self.dim() cannot be 0 to view Float as Byte (different element sizes)`。
这不等于已经观测到真实Qwen加载/量化失败；当前bitsandbytes.as_dict把nested_offset
转成Python float，未证明原模型一定包含会触发此分支的标量tensor。

本修订将通用byte导出改为先reshape(-1)，再view(uint8)，独立测试scalar float32/
float64/int64/bool/BF16/FP16、非连续张量、空张量、带梯度输入及多种分块大小，与
Python struct生成的期望字节比较。不改变数学、模型、训练/评价数据、采样或GPU预算。
运行时helper由真实hash路径直接调用，不只修CPU替身。此前失败B线512MiB VJP不重试。

新增独立runtime工具CPU检查120秒/768MiB，不加载模型、不调用HF/PEFT/BNB，不执行
反向或更新。worker流程整套仍180秒/384MiB、零Torch；两个检查不能当成NF4门槛。
两者通过且来源一致后才生成待审scope；仍无用户GPU/训练批准。
