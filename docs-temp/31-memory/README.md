# 文字经验与 G3

[总入口](../README.md) · [并行分派](../03-sessions.md) · [验收矩阵](../04-acceptance.md)

让发布器只接收证据支持的结论，让检索者复现当时能看到的建议。

把来源与提案、不可变存储、冲突协调、冻结检索分开。先按单机、每组独立目录、单一发布者实现。用许可封存夹具驱动，避免前置依赖完整 Wide 或 DRS。

## 逐张领取

共 26 张卡。文件列相对仓库根目录。只按已通过的直接依赖取卡，编号用于定位。

| Story | 单卡交付 | 先完成 | 建议模块 |
|---|---|---|---|
| [L01](L01.md) | 校验文字经验修订 | [D99](../20-dac26/D99.md) | `src/rsi_eda/memory/revision.py` |
| [L02](L02.md) | 筛选可用于学习的封存来源 | [D99](../20-dac26/D99.md) | `src/rsi_eda/memory/eligibility.py` |
| [L03](L03.md) | 从单题记录生成 Learn 提案 | [L01](../31-memory/L01.md)、[L02](../31-memory/L02.md) | `src/rsi_eda/memory/learn.py` |
| [L04](L04.md) | 核实提案逐项引用的证据 | [L02](../31-memory/L02.md) | `src/rsi_eda/memory/evidence.py` |
| [L05](L05.md) | 裁定 G3 允许的结论范围 | [L03](../31-memory/L03.md)、[L04](../31-memory/L04.md) | `src/rsi_eda/memory/g3.py` |
| [L06](L06.md) | 固定初始请求的幂等身份 | [L03](../31-memory/L03.md)、[L04](../31-memory/L04.md) | `src/rsi_eda/memory/request.py` |
| [L07](L07.md) | 保护不可变对象的落盘路径 | [D99](../20-dac26/D99.md) | `src/rsi_eda/memory/objects.py` |
| [L08](L08.md) | 核验完整快照清单 | [L01](../31-memory/L01.md)、[L07](../31-memory/L07.md) | `src/rsi_eda/memory/snapshot.py` |
| [L09](L09.md) | 核验当前指针和提交历史 | [L08](../31-memory/L08.md) | `src/rsi_eda/memory/history.py` |
| [L10](L10.md) | 限制首版库的唯一写入者 | [L07](../31-memory/L07.md) | `src/rsi_eda/memory/writer.py` |
| [L11](L11.md) | 原子切换已校验的指针 | [L09](../31-memory/L09.md)、[L10](../31-memory/L10.md) | `src/rsi_eda/memory/pointer.py` |
| [L12](L12.md) | 显式创建有身份的空库 | [L11](../31-memory/L11.md) | `src/rsi_eda/memory/genesis.py` |
| [L13](L13.md) | 按事件查询原结算 | [L06](../31-memory/L06.md)、[L09](../31-memory/L09.md) | `src/rsi_eda/memory/event_lookup.py` |
| [L14](L14.md) | 持久化一次审核决定 | [L05](../31-memory/L05.md)、[L12](../31-memory/L12.md)、[L13](../31-memory/L13.md) | `src/rsi_eda/memory/commit.py` |
| [L15](L15.md) | 用新提交回退到旧快照 | [L14](../31-memory/L14.md) | `src/rsi_eda/memory/rollback.py` |
| [L16](L16.md) | 按生效链恢复中断请求 | [L15](../31-memory/L15.md) | `src/rsi_eda/memory/recovery.py` |
| [L17](L17.md) | 判断两条经验的作用范围是否重叠 | [L01](../31-memory/L01.md) | `src/rsi_eda/memory/overlap.py` |
| [L18](L18.md) | 对过期提案做三方比较 | [L05](../31-memory/L05.md)、[L17](../31-memory/L17.md) | `src/rsi_eda/memory/rebase.py` |
| [L19](L19.md) | 登记一份可复核的争议 | [L18](../31-memory/L18.md) | `src/rsi_eda/memory/dispute.py` |
| [L20](L20.md) | 落实争议期间的有效推荐范围 | [L19](../31-memory/L19.md)、[L05](../31-memory/L05.md) | `src/rsi_eda/memory/resolution.py` |
| [L21](L21.md) | 在最新提交上协调一次提案 | [L14](../31-memory/L14.md)、[L20](../31-memory/L20.md) | `src/rsi_eda/memory/coordinator.py` |
| [L22](L22.md) | 导出最小空库或文字视图 | [L04](../31-memory/L04.md)、[L08](../31-memory/L08.md) | `src/rsi_eda/memory/view.py` |
| [L23](L23.md) | 在启动与恢复时锁定读取版本 | [L12](../31-memory/L12.md)、[L22](../31-memory/L22.md) | `src/rsi_eda/memory/binding.py` |
| [L24](L24.md) | 按目标局部证据过滤建议 | [L23](../31-memory/L23.md) | `src/rsi_eda/memory/match.py` |
| [L25](L25.md) | 按预算返回稳定的目标检索结果 | [L24](../31-memory/L24.md) | `src/rsi_eda/memory/retrieval.py` |
| [L99](L99.md) | 结算单题文字经验并离线复核 | [L16](../31-memory/L16.md)、[L21](../31-memory/L21.md)、[L25](../31-memory/L25.md) | `src/rsi_eda/memory/settlement.py` |

## 环节验收

L99 接通从封存题到结算、原绑定重放、范围排除和禁止回流。后续 W12 调度批内顺序，P09 用未参与实验的独立题检验修订。
