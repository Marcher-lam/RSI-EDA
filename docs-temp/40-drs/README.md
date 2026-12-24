# 配对 DRS 与独立复验

[总入口](../README.md) · [并行分派](../03-sessions.md) · [验收矩阵](../04-acceptance.md)

用两个可比较的起点检验同一动作，并验证经验修订有没有改变命中范围。

按来源预登记命题，先核预算，再派生双起点。P07 是单独的辅助实验，单独分配资源，不进入主配对数和 E2。

## 逐张领取

共 10 张卡。文件列相对仓库根目录。只按已通过的直接依赖取卡，编号用于定位。

| Story | 单卡交付 | 先完成 | 建议模块 |
|---|---|---|---|
| [P01](P01.md) | 选择可验证命题并结算停滞 | [W99](../32-wide/W99.md) | `src/rsi_eda/drs/selection.py` |
| [P02](P02.md) | 预登记配对动作实验与费用 | [P01](../40-drs/P01.md) | `src/rsi_eda/drs/protocol.py` |
| [P03](P03.md) | 从同一已解析基线派生双起点 | [P02](../40-drs/P02.md) | `src/rsi_eda/drs/derive.py` |
| [P04](P04.md) | 让双起点分别通过 G1 | [P03](../40-drs/P03.md) | `src/rsi_eda/drs/admission.py` |
| [P05](P05.md) | 在两侧执行并核对同一干预 | [P04](../40-drs/P04.md) | `src/rsi_eda/drs/intervention.py` |
| [P06](P06.md) | 按预登记判据给出整对结论 | [P05](../40-drs/P05.md) | `src/rsi_eda/drs/judgment.py` |
| [P07](P07.md) | 单独运行测量下界挑战（独立） | [P01](../40-drs/P01.md) | `src/rsi_eda/drs/lower_bound.py` |
| [P08](P08.md) | 将封存实验交给 G3 并等待结算 | [P06](../40-drs/P06.md)、[L99](../31-memory/L99.md) | `src/rsi_eda/drs/settlement.py` |
| [P09](P09.md) | 用独立题核验修订的命中与排除 | [P08](../40-drs/P08.md) | `src/rsi_eda/drs/validation.py` |
| [P99](P99.md) | 用真实配对证明修法边界与修订效果 | [P09](../40-drs/P09.md) | `src/rsi_eda/drs/run.py` |

## 环节验收

P99 交真实 VIA 或有效边命题的四次基础 DRC、两侧判定、实验结论、G3 修订和独立题命中与排除。缺题时如实保留停滞。
