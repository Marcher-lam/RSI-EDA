# Wide 与共同前缀

[总入口](../README.md) · [并行分派](../03-sessions.md) · [验收矩阵](../04-acceptance.md)

把有限的探索预算投给缺少独立证据的格子，并封存可恢复的共同前缀 P。

采样与分割可在 D15 后先行。W00 整合文字建议，W10 隔离执行，W12 按题号审核。技术重试、几何重出和生成新题分开记录。

## 逐张领取

共 19 张卡。文件列相对仓库根目录。只按已通过的直接依赖取卡，编号用于定位。

| Story | 单卡交付 | 先完成 | 建议模块 |
|---|---|---|---|
| [W00](W00.md) | 在修复循环接入只读文字检索 | [R99](../30-repair/R99.md)、[L99](../31-memory/L99.md) | `src/rsi_eda/repair/guidance.py` |
| [W01](W01.md) | 按稳定题号派生样本种子 | [D15](../20-dac26/D15.md) | `src/rsi_eda/wide/seeding.py` |
| [W02](W02.md) | 登记可用模板和材料来源 | [D15](../20-dac26/D15.md) | `src/rsi_eda/wide/catalog.py` |
| [W03](W03.md) | 扩展复杂场景的规范签名 | [D15](../20-dac26/D15.md) | `src/rsi_eda/wide/signature.py` |
| [W04](W04.md) | 按材料族隔离数据集 | [W02](../32-wide/W02.md)、[W03](../32-wide/W03.md) | `src/rsi_eda/wide/partition.py` |
| [W05](W05.md) | 从干净基线采样机制题 | [W01](../32-wide/W01.md)、[W02](../32-wide/W02.md)、[W04](../32-wide/W04.md) | `src/rsi_eda/wide/mechanism.py` |
| [W16](W16.md) | 对机制题编辑并读回真实候选 | [W05](../32-wide/W05.md)、[R09](../30-repair/R09.md) | `src/rsi_eda/wide/mechanism_backend.py` |
| [W06](W06.md) | 从授权层次素材采样迁移题 | [W01](../32-wide/W01.md)、[W02](../32-wide/W02.md)、[W04](../32-wide/W04.md) | `src/rsi_eda/wide/transfer.py` |
| [W17](W17.md) | 核验层次迁移题的全部放置 | [W06](../32-wide/W06.md)、[R09](../30-repair/R09.md) | `src/rsi_eda/wide/transfer_backend.py` |
| [W07](W07.md) | 接收并审核 Explore 选题提案 | [W02](../32-wide/W02.md)、[R99](../30-repair/R99.md) | `src/rsi_eda/wide/explore.py` |
| [W08](W08.md) | 按覆盖缺口分配批次名额 | [W01](../32-wide/W01.md)、[W07](../32-wide/W07.md) | `src/rsi_eda/wide/allocation.py` |
| [W09](W09.md) | 按初检结果决定重出或技术重试 | [W16](../32-wide/W16.md)、[W17](../32-wide/W17.md)、[W08](../32-wide/W08.md) | `src/rsi_eda/wide/admission.py` |
| [W10](W10.md) | 并行执行已准入的独立题 | [W09](../32-wide/W09.md)、[W00](../32-wide/W00.md) | `src/rsi_eda/wide/workers.py` |
| [W11](W11.md) | 按格子汇总覆盖与费用分母 | [W10](../32-wide/W10.md) | `src/rsi_eda/wide/coverage.py` |
| [W12](W12.md) | 按题号结算封存题与经验更新 | [W10](../32-wide/W10.md)、[L99](../31-memory/L99.md) | `src/rsi_eda/wide/settlement.py` |
| [W13](W13.md) | 把不同失败原因转成下一批选题 | [W11](../32-wide/W11.md) | `src/rsi_eda/wide/feedback.py` |
| [W14](W14.md) | 判定 Wide 是否继续开批 | [W11](../32-wide/W11.md)、[W12](../32-wide/W12.md)、[W13](../32-wide/W13.md) | `src/rsi_eda/wide/stopping.py` |
| [W15](W15.md) | 封存并按原绑定恢复共同前缀 P | [W14](../32-wide/W14.md) | `src/rsi_eda/wide/prefix.py` |
| [W99](W99.md) | 用真实整批探索交付可恢复的 P | [W15](../32-wide/W15.md)、[R99](../30-repair/R99.md)、[L99](../31-memory/L99.md) | `src/rsi_eda/wide/run.py` |

## 环节验收

W99 交两类真实样本、仅失败题重出、费用和统计、换 worker 顺序回放及另一进程恢复的前缀。
