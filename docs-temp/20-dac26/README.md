# DAC26 接入与 E0

[总入口](../README.md) · [并行分派](../03-sessions.md) · [验收矩阵](../04-acceptance.md)

在同一个开发区块上证明 H 和只读 B 的物理检查与官方计分可比。

先清点全部计划材料。按脚本映射、物理检查、官方交付和基线驱动分工。只读 B 的内部决策不改，测试目录与官方文件隔离。

## 逐张领取

共 17 张卡。文件列相对仓库根目录。只按已通过的直接依赖取卡，编号用于定位。

| Story | 单卡交付 | 先完成 | 建议模块 |
|---|---|---|---|
| [D01](D01.md) | 清点 DAC26 官方输入 | [M99](../10-pair/M99.md) | `src/rsi_eda/block/assets.py` |
| [D02](D02.md) | 校对两套系统的实际安装 | [D01](../20-dac26/D01.md) | `src/rsi_eda/block/environment.py` |
| [D03](D03.md) | 识别官方布局脚本可支持的结构 | [D01](../20-dac26/D01.md) | `src/rsi_eda/block/script.py` |
| [D04](D04.md) | 建立源图形与顶层位置的双向映射 | [D03](../20-dac26/D03.md) | `src/rsi_eda/block/placement.py` |
| [D05](D05.md) | 按官方限制核准 Block 动作 | [D04](../20-dac26/D04.md) | `src/rsi_eda/block/permissions.py` |
| [D06](D06.md) | 从授权草稿生成脚本并核对 GDS | [D05](../20-dac26/D05.md) | `src/rsi_eda/block/materialize.py` |
| [D07](D07.md) | 核对路由分区和指定连接 | [D04](../20-dac26/D04.md) | `src/rsi_eda/block/connectivity.py` |
| [D08](D08.md) | 接入官方报告规范化与位置键 | [D01](../20-dac26/D01.md) | `src/rsi_eda/block/normalize.py` |
| [D09](D09.md) | 执行官方 sanity 并区分缺证与违规 | [D01](../20-dac26/D01.md) | `src/rsi_eda/block/sanity.py` |
| [D10](D10.md) | 把同一 Block 候选的正式证据交给 G2 | [D02](../20-dac26/D02.md)、[D06](../20-dac26/D06.md)、[D07](../20-dac26/D07.md)、[D08](../20-dac26/D08.md)、[D09](../20-dac26/D09.md) | `src/rsi_eda/block/verify.py` |
| [D11](D11.md) | 校准原图与无修改脚本产物 | [D10](../20-dac26/D10.md) | `src/rsi_eda/block/roundtrip.py` |
| [D12](D12.md) | 绑定当次起点和无改善回退策略 | [D11](../20-dac26/D11.md) | `src/rsi_eda/block/baseline.py` |
| [D13](D13.md) | 创建独占输出并记录官方计时 | [D02](../20-dac26/D02.md) | `src/rsi_eda/block/run_files.py` |
| [D14](D14.md) | 按接受事件封存唯一交付 | [D12](../20-dac26/D12.md)、[D13](../20-dac26/D13.md) | `src/rsi_eda/block/handoff.py` |
| [D15](D15.md) | 隔离官方评分与独立复评分 | [D14](../20-dac26/D14.md) | `src/rsi_eda/block/scoring.py` |
| [D16](D16.md) | 驱动只读 B 重放固定动作 | [D02](../20-dac26/D02.md) | `src/rsi_eda/block/baseline_replay.py` |
| [D99](D99.md) | 以真实 B 和 H 完成 E0 接口校准 | [D15](../20-dac26/D15.md)、[D16](../20-dac26/D16.md) | `src/rsi_eda/block/e0.py` |

## 环节验收

D99 交逐块预检、开发块无编辑回环、相同固定动作正反例、交接摘要和同输入复评分。E0 结果不计模型表现。
