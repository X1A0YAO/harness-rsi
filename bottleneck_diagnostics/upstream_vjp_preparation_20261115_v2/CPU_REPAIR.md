# CPU准备版本2：不改公式/精度/预算

v1在首次D显式vector VJP完成后、保存前触发512MiB/118秒资源guard，源码/trace保留。
cpu.log创建到CPU_FAILURE写入约20秒，因此失败来自RSS上限；旧失败未记录精确峰值，
不补造数字。失败时17个tiny前向/3个tiny反向，Qwen/CUDA/更新均0。

安装的torch2.9.1源码显示显式grad_tensors路径导入symbolic_shapes；该关联不足以
证明它是唯一内存原因。v2仅在CPU夹具guard前回收不可达对象、trim空闲malloc页，并
用PYTHONMALLOC=malloc/MALLOC_ARENA_MAX=1启动。保留同一public autograd VJP、
相同dtype/公式/512MiB峰值/120秒上限，不换更容易通过的数值路径。
增加精确峰值/耗时停止记录。若仍失败停止该准备问题，不提高内存限或执行GPU。
