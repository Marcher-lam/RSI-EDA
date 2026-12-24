# 真实修复与受控观测

[总入口](../README.md) · [并行分派](../03-sessions.md) · [验收矩阵](../04-acceptance.md)

在无经验的真实输入上定位、测量、试改和合法停止。

依次核对真实初态、只读工具、受控程序、诊断循环。可使用录制对话验证控制流。R99 先交空库入口，文字接入由 W00 承接。

## 逐张领取

共 12 张卡。文件列相对仓库根目录。只按已通过的直接依赖取卡，编号用于定位。

| Story | 单卡交付 | 先完成 | 建议模块 |
|---|---|---|---|
| [R01](R01.md) | 按原图报告分流真实任务 | [D99](../20-dac26/D99.md) | `src/rsi_eda/repair/initial.py` |
| [R02](R02.md) | 分页读取标记和贡献图形 | [D99](../20-dac26/D99.md) | `src/rsi_eda/tools/inspect.py` |
| [R03](R03.md) | 查询冻结的规则原文 | [D99](../20-dac26/D99.md) | `src/rsi_eda/tools/rules.py` |
| [R04](R04.md) | 测量联合几何和有效边 | [R02](../30-repair/R02.md) | `src/rsi_eda/tools/measure.py` |
| [R05](R05.md) | 只读预演同一份变更 | [R04](../30-repair/R04.md) | `src/rsi_eda/tools/preview.py` |
| [R06](R06.md) | 按缺口定向补查并停止 | [R05](../30-repair/R05.md) | `src/rsi_eda/tools/expand.py` |
| [R07](R07.md) | 校验 Actor 返回的动作请求 | [D99](../20-dac26/D99.md) | `src/rsi_eda/actor/request.py` |
| [R08](R08.md) | 约束模型程序的语法和资源 | [R07](../30-repair/R07.md) | `src/rsi_eda/actor/interpreter.py` |
| [R09](R09.md) | 路由受控工具并封闭编辑阶段 | [R03](../30-repair/R03.md)、[R06](../30-repair/R06.md)、[R08](../30-repair/R08.md) | `src/rsi_eda/actor/dispatch.py` |
| [R10](R10.md) | 记录可重放的模型调用 | [R07](../30-repair/R07.md) | `src/rsi_eda/actor/session.py` |
| [R11](R11.md) | 从空经验运行一次诊断循环 | [R01](../30-repair/R01.md)、[R09](../30-repair/R09.md)、[R10](../30-repair/R10.md) | `src/rsi_eda/repair/diagnose.py` |
| [R99](R99.md) | 用独立工作区跑通真实修复 | [R11](../30-repair/R11.md) | `src/rsi_eda/repair/run.py` |

## 环节验收

R99 用开发块和真实物理工具给出接受或未推进的原因，回放一致。覆盖 §8.3 的截断、扩查、失效和停机情形。
