# Explicit authorization for the single prepared load diagnostic

The researcher instructed in this chat on 2026-11-13:

> 现在可以恢复一次加载诊断，先重新检查内存准入，按已准备的方案最多加载一次模型、做8个无梯度前向，暂不训练。失败就停止，保存日志并同步GitHub。

This authorizes the already prepared resource_load_v1 diagnostic only, superseding
the earlier GPU stop for this single bounded attempt. It does not authorize
training, a second model load, altered parameters, paid APIs, system-resource
changes or real Harness execution. The frozen PLAN.json and all earlier data
remain unchanged. A fresh preflight is required; failure stops without retry.
