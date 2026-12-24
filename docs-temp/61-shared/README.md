# 可选共享发布

[总入口](../README.md) · [并行分派](../03-sessions.md) · [验收矩阵](../04-acceptance.md)

在单机本地文件系统上证明多个授权发布者不会覆盖更新或破坏历史。

仅在隔离测试目录做多进程、并发重送、故障注入及读者锁定测试。C02–C06 是验证场景，优先使用测试专用驱动，避免把故障注入放入生产入口。

## 逐张领取

共 7 张卡。文件列相对仓库根目录。只按已通过的直接依赖取卡，编号用于定位。

| Story | 单卡交付 | 先完成 | 建议模块 |
|---|---|---|---|
| [C01](C01.md) | 隔离共享发布的写入权限 | [E99](../50-evaluation/E99.md) | `src/rsi_eda/memory/shared/access.py` |
| [C02](C02.md) | 串行化同一基线的并发发布 | [C01](../61-shared/C01.md) | `tests/drivers/memory/shared/concurrency.py` |
| [C03](C03.md) | 保证并发重送仅结算一次 | [C02](../61-shared/C02.md) | `tests/drivers/memory/shared/idempotence.py` |
| [C04](C04.md) | 在交错提交中保护已收窄范围 | [C02](../61-shared/C02.md) | `tests/drivers/memory/shared/conflicts.py` |
| [C05](C05.md) | 验证并发读写时的中断恢复 | [C02](../61-shared/C02.md) | `tests/drivers/memory/shared/crash.py` |
| [C06](C06.md) | 验证并发发布不改变读者绑定 | [C02](../61-shared/C02.md) | `tests/drivers/memory/shared/readers.py` |
| [C99](C99.md) | 按验收证据决定能否开放共享写入 | [C03](../61-shared/C03.md)、[C04](../61-shared/C04.md)、[C05](../61-shared/C05.md)、[C06](../61-shared/C06.md) | `src/rsi_eda/memory/shared/release.py` |

## 环节验收

C99 逐项复核 §9.8、§9.9.3 后才允许显式开放所测环境的共享写入。启用技能还需 K99。
