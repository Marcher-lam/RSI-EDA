# 可选技能晋级与撤销

[总入口](../README.md) · [并行分派](../03-sessions.md) · [验收矩阵](../04-acceptance.md)

用独立开发题验证可执行修法，并保证撤销后任何入口均无法绕过。

默认关闭。候选静态检查、干净草稿单独复验、证据筛选、发布、强制禁用与实际调用分别验收。

## 逐张领取

共 9 张卡。文件列相对仓库根目录。只按已通过的直接依赖取卡，编号用于定位。

| Story | 单卡交付 | 先完成 | 建议模块 |
|---|---|---|---|
| [K01](K01.md) | 封存独立的技能候选 | [E99](../50-evaluation/E99.md) | `src/rsi_eda/skills/candidate.py` |
| [K02](K02.md) | 限制技能函数可表达的动作 | [K01](../60-skills/K01.md) | `src/rsi_eda/skills/contract.py` |
| [K03](K03.md) | 在独立开发题复验候选函数 | [K02](../60-skills/K02.md) | `src/rsi_eda/skills/replay.py` |
| [K04](K04.md) | 筛除非独立技能复验 | [K03](../60-skills/K03.md) | `src/rsi_eda/skills/independence.py` |
| [K05](K05.md) | 按验证凭据晋级技能修订 | [K04](../60-skills/K04.md) | `src/rsi_eda/skills/promotion.py` |
| [K06](K06.md) | 让依赖失效与撤销即时生效 | [K05](../60-skills/K05.md) | `src/rsi_eda/skills/revocation.py` |
| [K07](K07.md) | 导出带验证技能的冻结视图 | [K06](../60-skills/K06.md) | `src/rsi_eda/skills/view.py` |
| [K08](K08.md) | 让 Actor 调用本次返回的技能 | [K07](../60-skills/K07.md) | `src/rsi_eda/skills/invoke.py` |
| [K99](K99.md) | 验收可撤销的技能调用链 | [K08](../60-skills/K08.md) | `src/rsi_eda/skills/acceptance.py` |

## 环节验收

K99 交真实受控执行、正式检查、独立性与撤销证据，完成后才能开展含技能的 X01。
