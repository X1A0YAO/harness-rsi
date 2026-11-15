# 依据现有证据选择路线，不预设固定顺序

|路线|何时值得做|当前反证/缺口|最小的判别对照|
|---|---|---|---|
|搜索蒸馏/SFT|独立query上验证了有效修改，冻结Proposer不能稳定提出或选择|22个旧正标签仅2题，新8题没有胜过H0的固定修改；只教常数BASE也可能涨均值|父Harness+support反馈→修改，不是题目→答案；与常数BASE、忽略反馈及相同数据搜索比较，计采集费|
|偏好学习|同一context/parent上有可靠偏好及tie/回归记录|跨不同题的胜负不能当同状态偏好；已知表全组合不独立，oracle不部署|同数据、同初始化、同总费；保留负例/tie，独立query封存，不将文字归因直接当已识别因果标签|
|整体奖励RL|reward有变化且实际训练loss/更新路径有效，可以检验模型是否利用反馈|CPU worker已完成，但NF4与AdamW尚未实际验证；没有真实Harness学习/迁移曲线|初始Proposer、固定H0、full/masked反馈；先单seed短机制pilot，硬预算与首次loss gate，需另批训练|
|COMA/critic baseline|动作因子化成立，critic校准/数据覆盖足够，摊销收益超过收集/拟合/推断费|近似factual Q会偏；同批拟合和顺序依赖可破坏baseline条件；没有足够配对训练数据|真实outcome及便宜parent/factual baseline；冻结/交叉拟合critic，actor-score相关误差与全费用单独检验|
|Full/Sparse/S-CLOO|有明确局部效应，额外反事实改善同预算下的学习或可靠性|Sparse增加选择噪声；Full低单次方差不等于低总预算误差，真实任务优势未证实|相同policy/任务/优化器、校准和CF全计费、等总预算；不只比Full与随机Sparse，也比更强廉价基线|

现阶段建议MODIFY：优先审核可复用episode的目标和support/query相关性。今晚新8题
重现review救回/回归共存，且全部strict/EOS，不能再只用输出格式解释不理想结果。
但这不证明模型能力不足、RL不可行或某种信用方法无效，也不确定早期Exact-J48的
共享参数/AdamW因果来源。没有新增反向或训练来支持这些结论。

COMA、CANTANTE、CHILL-Harness、STACKFEED、MultiPrompter、HarnessX及既有
PRewrite/Retroformer/RetroAct/ScoreFlow/GEPA/TRUCE限制了宽泛新颖性表述，详见
[原文对照](RELATED_WORK_COMPARISON.md)。仍可能研究的是在清楚目标、共同初始化和
全成本下，组件反事实何时值得获取、何时交给廉价baseline/预测器，以及其是否帮助
可迁移Proposer学习。它是待验证研究问题，不是空白或成果宣告。

今晚不训练、不扩规模、不调用付费API。下一步实验仅提供
[最小预算与停止条件](NEXT_MINIMAL_REVIEW.md)，等用户审核，不自动启动。
