# 冻结评测与独立汇总

[总入口](../README.md) · [并行分派](../03-sessions.md) · [验收矩阵](../04-acceptance.md)

只评测 RSI-EDA。每次修复都报告首末版图差异、官方得分与成本。E2 在同一构建上比较从共同前缀 P 继续 Wide（W）与切换到配对 DRS（D）的效果。

清单、分母、预算与重试政策均须预登记。正式评测前逐块核对 RSI-EDA 的接入资格，包括与输入、工具和策略绑定的无改回环、官方检查与复评分证据，依赖变更后重新核验。学习记录与签核证据仍须齐全。所有开发、测试、调度和复核均限于 RSI-EDA。

## 逐张领取

现行 12 张卡。文件列相对仓库根目录。只按已通过的直接依赖取卡，编号用于定位。

| Story | 单卡交付 | 先完成 | 建议模块 |
|---|---|---|---|
| [E01](E01.md) | 登记数据分割与开发接触 | [W04](../32-wide/W04.md) | `src/rsi_eda/evaluation/splits.py` |
| [E02](E02.md) | 计算同修复和同总预算 | [D15](../20-dac26/D15.md) | `src/rsi_eda/evaluation/budgets.py` |
| [E03](E03.md) | 登记配对键、分组与运行次序 | [E01](../50-evaluation/E01.md)、[E02](../50-evaluation/E02.md) | `src/rsi_eda/evaluation/pair_plan.py` |
| [E04](E04.md) | 封存清单并按独立期望值校验 | [E03](../50-evaluation/E03.md) | `src/rsi_eda/evaluation/manifest.py` |
| [E05](E05.md) | 隔离每次评测的会话和回流权限 | [E04](../50-evaluation/E04.md)、[L02](../31-memory/L02.md) | `src/rsi_eda/evaluation/isolation.py` |
| [E07](E07.md) | 将 RSI-EDA 修复入口接入冻结评测 | [E05](../50-evaluation/E05.md)、[W00](../32-wide/W00.md) | `src/rsi_eda/evaluation/native_rsi_eda.py` |
| [E08](E08.md) | 按冻结次序执行并结算技术重试 | [E05](../50-evaluation/E05.md) | `src/rsi_eda/evaluation/dispatch.py` |
| [E09](E09.md) | 生成首末位置差与逐次运行明细 | [E04](../50-evaluation/E04.md) | `src/rsi_eda/evaluation/rows.py` |
| [E10](E10.md) | 汇总有效配对与双分母成功率 | [E09](../50-evaluation/E09.md) | `src/rsi_eda/evaluation/paired.py` |
| [E11](E11.md) | 从共同前缀分出两条等额学习路线 | [E02](../50-evaluation/E02.md)、[P99](../40-drs/P99.md)、[L99](../31-memory/L99.md) | `src/rsi_eda/evaluation/branches.py` |
| [E13](E13.md) | 执行 E2 纯文字路线配对比较 | [E07](../50-evaluation/E07.md)、[E08](../50-evaluation/E08.md)、[E10](../50-evaluation/E10.md)、[E11](../50-evaluation/E11.md)、[P99](../40-drs/P99.md)、[R99](../30-repair/R99.md) | `src/rsi_eda/evaluation/e2.py` |
| [E99](E99.md) | 独立复核 RSI-EDA 的 E2 结果并发布分项报告 | [E13](../50-evaluation/E13.md) | `src/rsi_eda/evaluation/report.py` |

## 环节验收

E99 分别按同修复和同总预算报告 E2 两支的逐题原值、有效配对差与无效原因。附官方原始评分、接触披露及独立复核。
