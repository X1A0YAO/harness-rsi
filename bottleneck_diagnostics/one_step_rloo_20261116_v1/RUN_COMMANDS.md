# 运行命令与完成范围

已实现的是可复用CPU验证的RLOO核心及局部patch合同，尚未完成Qwen REAL worker集成。
本目录fm_*文件是从冻结评价版复制的参考脚手架，不是已接通的训练入口；不得直接启动它们。
AUTHORIZATION_PENDING.json明确false，本轮截止已过，没有REAL scope或reservation。

CPU检查（WSL；不加载语言模型/不访问真实API）：

```bash
cd /mnt/d/Proj/harness-rsi
CUDA_VISIBLE_DEVICES='' .venv-round1/bin/python -B bottleneck_diagnostics/one_step_rloo_20261116_v1/test_rloo_cpu.py
```

结果采用排他写入，已运行后不要覆盖重跑；新测试版本使用新输出目录。

后续训练接线：rloo.Trainer(score,reward,optimizer,params,budget,seed=42)。
score(state,grad)返回五个完整合法修改序列+EOS的归一化logprob；reward回调执行一个已收费的
真实任务，记录内部stage请求并返回正确率reward。Trainer.step(state,k=2)只更新该新group一次。
此接口是库API，不是宣称已具备可运行的Qwen训练CLI；必须补齐真实adapter角色切换、数值gate、
截止/来源/token/任务计数、真实worker CPU集成和评价封存后才提交GPU恢复方案。

CPU synthetic reward只供测试梯度，不允许传入真实训练或伪装pilot reward。
