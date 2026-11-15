# CPU准备修复2/最多3版本

v1 prepare_data.py失败：扫描把gsm8k_candidate_v1/gold_audit.jsonl的完整语料金标
解析清单误当已用模型题，导致没有24道可用新题。随后来源封存因DATA.json不存在
失败，未进入CPU集成、准入或模型加载。v1全文件原样保留。

v2只对这个精确源数据清单区分metadata-only，单独封存其SHA；所有历史实际请求、
准备过的实验模板、保留候选split及论文中实际题ID仍排除。未按答案或模型表现选题。
同时将run ID改为v2；预算、H0/H1、提示、严格解析、选择与停止条件不变。
