# CPU资产准备：不追加模型请求

纯CPU、一次执行、120秒/384MiB进程RSS，不导入Torch/Transformers/PEFT，不加载模型。
只读固定官方GSM8K源、已有项目文本、Rust tokenizer和注册操作；新增12个预留评价题
（4support/8query）按问题哈希选择，不根据答案、收益或模型输出选择。
训练8题沿用已见support，明确区分训练开发数据与新预留评价数据。

排除所有项目历史文本中出现的题ID及规范化问题重复、官方test规范化重复；源语料
完整gold_audit只是CPU元数据，不当作所有题已被模型执行。扫描清单及例外SHA完整保存。
不宣称语义改写去重、基座预训练未见或跨任务族迁移。

Rust tokenizer仅用于输入包络和六个规范操作ID+EOS的token资产。模型加载前还需
真实HF tokenizer重建对齐；CPU不能证明NF4梯度或实际Executor adapter隔离。
失败停止并保留，不重试、不补题、不读取外部数据、不调用付费API。

REA​​L worker/监督器、真实role隔离和末端checkpoint封存仍未实现。这些资产不构成
GPU/训练授权，所有文件必须在完整worker集成通过后重新统一固定来源。
