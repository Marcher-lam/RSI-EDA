# RSI-EDA 的 DAC26 接入

[总入口](../README.md) · [并行分派](../03-sessions.md) · [验收矩阵](../04-acceptance.md)

RSI-EDA 独立接入 DAC26。输入来自登记的只读 BENCH，测试和交付目录与官方文件隔离。只核验本系统的运行环境、物理检查和官方计分。

## 逐张领取

共 15 张卡。文件列相对仓库根目录。只按已通过的直接依赖取卡，编号用于定位。

| Story | 单卡交付 | 先完成 | 建议模块 |
|---|---|---|---|
| [D01](D01.md) | 清点 DAC26 官方输入 | [M99](../10-pair/M99.md) | `src/rsi_eda/block/assets.py` |
| [D02](D02.md) | 校对 RSI-EDA 的实际安装 | [D01](../20-dac26/D01.md) | `src/rsi_eda/block/environment.py` |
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

## 环节验收

1. 按计划逐块预检，标注支持、缺件或不支持。在获准开发块上用 RSI-EDA 对照官方原图与脚本无修改产物，核对几何、连接、全图 DRC、官方报告的位置多重集合及 sanity。缺证或同数异位时记录差异，不发校准资格。
2. 在空经验、无模型条件下核验固定动作。保留合法动作的候选与判定，拦截违规和远端破坏，记录实际费用。区块校准不计模型成绩，也不能代替当次起点初验。
3. 按 D14 和 D15 封存交付、摘要和官方原分，在独立目录对同一封存输入复评分并核对结果。下游凭 D01–D15 的 RSI-EDA 验收证据接入。
