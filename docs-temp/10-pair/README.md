# 单一间距修复

[总入口](../README.md) · [并行分派](../03-sessions.md) · [验收矩阵](../04-acceptance.md)

让一处指定间距在真实全图检查中消失，并证明拒绝错误候选时父图不变。

优先看[五批演示](../07-first-run.md)。先用 M00–M10 和 M19 做固定动作演示，再把演示接入通用门禁与独立提交回退。第一轮无需模型、Block、Memory 服务或网络。

## 逐张领取

共 22 张卡。文件列相对仓库根目录。只按已通过的直接依赖取卡，编号用于定位。

| Story | 单卡交付 | 先完成 | 建议模块 |
|---|---|---|---|
| [M00](M00.md) | 用整数 DBU 表示一对金属矩形 | 无 | `src/rsi_eda/core/geometry.py` |
| [M01](M01.md) | 核实本次运行的工艺环境 | [M00](../10-pair/M00.md) | `src/rsi_eda/physical/preflight.py` |
| [M02](M02.md) | 从声明构造唯一间距扰动 | [M00](../10-pair/M00.md) | `src/rsi_eda/synthetic/pair.py` |
| [M03](M03.md) | 往返读写两矩形 GDS | [M00](../10-pair/M00.md) | `src/rsi_eda/physical/pair_gds.py` |
| [M04](M04.md) | 检查一份 GDS 的完整报告 | [M01](../10-pair/M01.md)、[M03](../10-pair/M03.md)、[M10](../10-pair/M10.md) | `src/rsi_eda/physical/full_drc.py` |
| [M05](M05.md) | 把标记绑定到指定对象和窗口 | [M02](../10-pair/M02.md) | `src/rsi_eda/gates/target.py` |
| [M06](M06.md) | 逐位置比较父图和候选 | [M00](../10-pair/M00.md) | `src/rsi_eda/gates/locations.py` |
| [M07](M07.md) | 隔离一次有权限的草稿平移 | [M02](../10-pair/M02.md) | `src/rsi_eda/runtime/draft.py` |
| [M08](M08.md) | 验证合成网络和受保护几何 | [M07](../10-pair/M07.md)、[M03](../10-pair/M03.md) | `src/rsi_eda/gates/pair_checks.py` |
| [M09](M09.md) | 复现一次真实的指定间距修复 | [M04](../10-pair/M04.md)、[M05](../10-pair/M05.md)、[M06](../10-pair/M06.md)、[M08](../10-pair/M08.md)、[M10](../10-pair/M10.md)、[M19](../10-pair/M19.md) | `src/rsi_eda/synthetic/demo.py` |
| [M10](M10.md) | 冻结预算并原子记录消耗 | [M00](../10-pair/M00.md) | `src/rsi_eda/runtime/budget.py` |
| [M11](M11.md) | 封存并校验同一候选的证据 | [M04](../10-pair/M04.md)、[M08](../10-pair/M08.md) | `src/rsi_eda/runtime/binding.py` |
| [M12](M12.md) | 区分严格目标与整块进展 | [M05](../10-pair/M05.md)、[M06](../10-pair/M06.md)、[M11](../10-pair/M11.md) | `src/rsi_eda/gates/g2.py` |
| [M13](M13.md) | 补齐 G1 目标分组与附带规则 | [M05](../10-pair/M05.md)、[M04](../10-pair/M04.md)、[M19](../10-pair/M19.md) | `src/rsi_eda/gates/g1.py` |
| [M14](M14.md) | 隐藏并验证同权限参考解 | [M12](../10-pair/M12.md)、[M13](../10-pair/M13.md) | `src/rsi_eda/synthetic/reference.py` |
| [M15](M15.md) | 使旧草稿许可随编辑失效 | [M07](../10-pair/M07.md)、[M11](../10-pair/M11.md) | `src/rsi_eda/runtime/history.py` |
| [M16](M16.md) | 原子提交并拒绝过期事件 | [M12](../10-pair/M12.md)、[M15](../10-pair/M15.md) | `src/rsi_eda/runtime/commit.py` |
| [M17](M17.md) | 封存最后接受的交付图 | [M16](../10-pair/M16.md)、[M10](../10-pair/M10.md)、[M20](../10-pair/M20.md) | `src/rsi_eda/runtime/delivery.py` |
| [M18](M18.md) | 离线复核一次修复轨迹 | [M17](../10-pair/M17.md)、[M14](../10-pair/M14.md) | `src/rsi_eda/audit/replay.py` |
| [M19](M19.md) | 在送验前识别重复场景 | [M02](../10-pair/M02.md) | `src/rsi_eda/synthetic/signature.py` |
| [M20](M20.md) | 为独立回退测试建立两个待修位置 | [M12](../10-pair/M12.md)、[M13](../10-pair/M13.md)、[M15](../10-pair/M15.md) | `src/rsi_eda/synthetic/repair_fixture.py` |
| [M99](M99.md) | 交付单题修复与独立回退回归 | [M09](../10-pair/M09.md)、[M18](../10-pair/M18.md) | `src/rsi_eda/synthetic/acceptance.py` |

## 环节验收

M09 的三份真实报告仅说明主路径跑通。M99 另交同权限参考、独立修复、失败回退和离线复核，覆盖 A01、A02、A07–A10。
