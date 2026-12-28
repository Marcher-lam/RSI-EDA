# 08　开几个 Session，每个发什么

**现在用 2 个 Session。** 当前聊天可以直接当 S0 主控，只需再开 1 个开发会话做 M00。先发下方 **S0** 的指令，确认 M00 可领后，再把 **S1** 的整段发给新会话。每个代码块单独复制，开发会话无需看之前的聊天。

**M00 通过并合入本地 `main` 后，按下表安排，同时开 6 个 Session 就能跑满第 2 批**。保留 S0，另开 5 个独立开发会话。M00 的旧会话交接后即可结束。若只想同时用 3 个，就保留 S0，每次只选 2 张就绪卡。

| 目标 | S0 | 本批开发会话分别领什么 | 同时打开 |
|---|---|---|---:|
| [第 1 批](08-session-start.md#batch-1) · 建立首个行为和测试入口 | 主控 | S1 → M00 | 2 |
| [第 2 批](08-session-start.md#batch-2) · 五路独立开发 | 主控 | S1 → M01，S2 → M02，S3 → M03，S4 → M06，S5 → M10 | 6 |
| [第 3 批](08-session-start.md#batch-3) · 正式检查与草稿 | 主控 | S1 → M04，S2 → M05，S3 → M07，S4 → M19 | 5 |
| [第 4 批](08-session-start.md#batch-4) · 保护和连接 | 主控 | S1 → M08 | 2 |
| [第 5 批](08-session-start.md#batch-5) · 第一次真实演示 | 主控 | S1 → M09 | 2 |

上表只排 [M09 最小闭环](07-first-run.md) 的 12 张卡。S1–S5 是当批编号，下一批按新卡重新开独立工作树。人数按项目依赖计算，平台额度和机器可承载的数量需另看实际情况。

**不必等整批结束。** 例如 M02 率先合入，M05、M07、M19 就能开工。若另外四张仍在做，此时可以有 7 个开发会话并行。想控制在 6 个会话以内，就让空闲的开发名额先领一张。始终以分支中已合入的依赖和 S0 的分派为准。

完成 M09 后，切换到[后续 10 个开发 Session](09-session-prompts.md)。保留 S0，按组开会话，每组一个工作树。后续推荐同时运行 1 个主控和 1–2 个开发会话。单卡依赖仍可查[并行分派表](03-sessions.md)。

<a id="batch-1"></a>

## 第 1 批 · 现在就能复制

### S0　主控 · 发到当前聊天

保留原项目目录给 S0。开发会话完成后，按[交接指令](08-session-start.md#handoff)把交付摘要贴回这个聊天，S0 据此核对 Git 和证据。

```text
$pua
你是 RSI-EDA 的主控 S0。当前目标是 M09，之后才是 M99。本轮只读检查并分派任务，不写业务代码、不合并。
先读 doc/workflow.md、doc/contracts.md、docs-temp/03-sessions.md、docs-temp/07-first-run.md。
核对 main 的提交、各分支和 git worktree list，查已合入代码、doc/records/ 及实际验收证据。列出已验收、正在执行、待集成、可领取和受阻的任务，防止重复分派。
仅分派、测试和验收 RSI-EDA，遵循 doc/workflow.md 的执行范围。按 Superpowers 管理外层循环和阶段终审。M09 及之前按单卡分派，之后按 docs-temp/09-session-prompts.md 的 G01–G10 分组，组内逐张执行 BMAD Story。检查直接依赖、写入范围和 Matt 的逐 AC 测试、类型检查与末尾评审记录。
先返回本地 main 的起点提交和现在该开几个开发会话、每个领哪张卡。若仍只有规划，先派 M00。不要替开发会话实现，不自动推送或启动付费实验。
```

### S1　[M00](10-pair/M00.md) · 发到新开发会话

首次演示每张卡开一个开发会话。选择同一仓库，基于 S0 确认的本地 `main` 创建独立 Git Worktree。后续所有开发会话也遵循这一点。已经在独立工作树里时直接复用。避免多个聊天在同一目录切换不同分支。

```text
$pua
本次只实现 RSI-EDA 的 docs-temp/10-pair/M00.md。先读 doc/workflow.md、doc/contracts.md、docs-temp/06-handoff.md 和卡片引用的设计章节。
核对 Git 基点、工作树和已有改动。在独立工作树的开发分支上做 M00，建议分支 feature/m00。若已处于独立任务分支就复用。不要在 main 上实现。
由 Superpowers 组织执行与最终验证，按 BMAD 一卡一 Story，按 Matt 逐条 AC 做 Red → Green，全部绿后按需 Refactor。先验证 4 DBU 的间距，再测投影越界、非整数和退化矩形。
只在卡片规定范围内建立 Python 包、pytest、严格 mypy 和首个几何行为。验证可编辑安装，跑本卡测试、全量回归及 python -m mypy --strict src/rsi_eda tests。末尾用 code-review 独立评审 Standards 和 Spec 两个维度，修复阻断问题并复验。
按交接模板写 doc/records/M00.md，保留真实命令和结果。检查暂存范围，只提交本卡文件和记录到开发分支，不合并、不推送。返回卡号、分支、基点、完整提交号、证据路径和未通过项。不要继续做 M01。
```

<a id="handoff"></a>

### 每次开发结束 · 回到 S0

把下面一段与开发会话返回的**卡号、分支、基点、完整提交号、证据路径、未通过项**一起发给 S0。可一次贴多张卡。此段只做审查。

```text
请只读验收随本条消息附上的交付。逐项核对实际提交、相对基点的变更、卡片写入范围、AC 红绿证据、类型检查、末尾评审和必要的真实产物。确认提交号属于对应分支，且没有混入其他任务。
列出可合入的卡号和完整提交号。证据不足的单列，并给我能直接贴回原开发会话的修复指令。不要把已提交当成已合入，也不要自动重跑正式实验。
```

**决定合入时**，把下面一段和批准的卡号及完整提交号一起发给 S0。只有这一步会授权本地集成。若暂不合入，依赖该提交的后续会话继续等待。

```text
我授权你只将本条消息列出的、已通过审查的卡号和对应提交集成到本地 main。先核对当前工作区、依赖及提交身份，遗漏或不符的不要合入。
在隔离的集成分支上按依赖顺序合并，执行受影响测试、全量回归和严格类型检查。阶段出口另做 Superpowers 整体终审。出现冲突、阻断问题或缺少必要证据时保留现场，不推进 main。通过后将本地 main 快进到已验证的集成提交，不推送、不删分支。
给出新的 main 提交号、实际通过和未通过的检查、下一批能直接领取的卡号与并发数。
```

<a id="batch-2"></a>

## 第 2 批 · M00 合入后，五段分别发

从已合入 M00 的本地 `main` 开 5 个独立开发会话。每个会话只粘贴自己的代码块。各会话只改本卡指定文件和交接记录，输出目录和虚拟环境分别隔离。只运行 RSI-EDA，不改官方输入或私人概述，不自动触发付费实验。

### S1　[M01](10-pair/M01.md) · 工艺环境预检

```text
$pua
只执行 docs-temp/10-pair/M01.md。按 doc/workflow.md、doc/contracts.md 和卡片引用的设计执行。在独立工作树与任务分支核实 M00 已合入，记录基点。
实测 KLayout 或固定镜像、deck 身份、DBU、层和权限来源。缺什么逐项说明，不能猜工艺值。区分预检器测试通过和当前机器具备真跑资格。
按 BMAD 单卡、Matt 逐 AC 红绿再重构，跑回归和严格类型检查，末尾用 code-review 独立评审 Standards 和 Spec 两个维度并复验。由 Superpowers 核实交付。按 docs-temp/06-handoff.md 写 doc/records/M01.md。只提交本卡，回报分支、基点、完整提交号、证据和缺口，不合并、不推送。
```

### S2　[M02](10-pair/M02.md) · 单变量间距题

```text
$pua
只执行 docs-temp/10-pair/M02.md。按 doc/workflow.md、doc/contracts.md 和卡片引用的设计执行。在独立工作树与任务分支核实 M00 已合入，记录基点。
固定左侧，只扰动右侧水平间距。验证确定性和离网、缺声明、越权输入的拒绝路径。用声明的参数开发，不依赖并行中的 M01 或 M03。
按 BMAD 单卡、Matt 逐 AC 红绿再重构，跑回归和严格类型检查，末尾用 code-review 独立评审 Standards 和 Spec 两个维度并复验。由 Superpowers 核实交付。按 docs-temp/06-handoff.md 写 doc/records/M02.md。只提交本卡，回报分支、基点、完整提交号、证据和缺口，不合并、不推送。
```

### S3　[M03](10-pair/M03.md) · GDS 写出与读回

```text
$pua
只执行 docs-temp/10-pair/M03.md。按 doc/workflow.md、doc/contracts.md 和卡片引用的设计执行。在独立工作树与任务分支核实 M00 已合入，记录基点。
写出并重新读取真实 GDS，核对对象映射、顶层、DBU、层、坐标和摘要，覆盖读回不一致。若需调整公共依赖，交 S0 串行协调。缺真实读写能力时注明待验证。
按 BMAD 单卡、Matt 逐 AC 红绿再重构，跑回归和严格类型检查，末尾用 code-review 独立评审 Standards 和 Spec 两个维度并复验。由 Superpowers 核实交付。按 docs-temp/06-handoff.md 写 doc/records/M03.md。只提交本卡，回报分支、基点、完整提交号、证据和缺口，不合并、不推送。
```

### S4　[M06](10-pair/M06.md) · 位置差与重复标记

```text
$pua
只执行 docs-temp/10-pair/M06.md。按 doc/workflow.md、doc/contracts.md 和卡片引用的设计执行。在独立工作树与任务分支核实 M00 已合入，记录基点。
比较规则和位置的多重集合，验证重复标记、换位新增、总数下降仍存在新增，以及顺序无关。只处理已规范化的位置，不等真实工具接入。
按 BMAD 单卡、Matt 逐 AC 红绿再重构，跑回归和严格类型检查，末尾用 code-review 独立评审 Standards 和 Spec 两个维度并复验。由 Superpowers 核实交付。按 docs-temp/06-handoff.md 写 doc/records/M06.md。只提交本卡，回报分支、基点、完整提交号、证据和缺口，不合并、不推送。
```

### S5　[M10](10-pair/M10.md) · 预算与原子扣账

```text
$pua
只执行 docs-temp/10-pair/M10.md。按 doc/workflow.md、doc/contracts.md 和卡片引用的设计执行。在独立工作树与任务分支核实 M00 已合入，记录基点。
区分预留、发起、完成、失败和剩余额度。重点验证并发争用最后一个名额、零额度不启动，以及不同资源独立核算。
按 BMAD 单卡、Matt 逐 AC 红绿再重构，跑回归和严格类型检查，末尾用 code-review 独立评审 Standards 和 Spec 两个维度并复验。由 Superpowers 核实交付。按 docs-temp/06-handoff.md 写 doc/records/M10.md。只提交本卡，回报分支、基点、完整提交号、证据和缺口，不合并、不推送。
```

<a id="batch-3"></a>

## 第 3 批 · 确认各自的前置卡

### S1　[M04](10-pair/M04.md) · 检查一份 GDS 的完整报告

```text
$pua
只执行 docs-temp/10-pair/M04.md。在独立工作树和任务分支确认 M01、M03、M10 已验收并合入当前基点。读 doc/workflow.md、doc/contracts.md 和卡片指定设计章节，按 Superpowers 组织执行和终审。
接入真实 KLayout 全图检查和报告绑定，覆盖零退出码却缺报告、超时和摘要不一致。若工艺环境未核准，只交付已验证的逻辑与缺口。
按 BMAD 一卡一 Story、Matt 逐 AC 红绿再重构，跑回归和严格类型检查，末尾用 code-review 独立评审 Standards 和 Spec 两个维度并复验。按 docs-temp/06-handoff.md 写 doc/records/M04.md。只提交本卡，回报分支、基点、完整提交号、证据和缺口，不合并、不推送。
```

### S2　[M05](10-pair/M05.md) · 把标记绑定到指定对象和窗口

```text
$pua
只执行 docs-temp/10-pair/M05.md。在独立工作树和任务分支确认 M02 已验收并合入当前基点。读 doc/workflow.md、doc/contracts.md 和卡片指定设计章节，按 Superpowers 组织执行和终审。
只验证目标角色、层、规则、投影、窗口和数量。确保同名异地、标记缺失和多重归属不能通过。
按 BMAD 一卡一 Story、Matt 逐 AC 红绿再重构，跑回归和严格类型检查，末尾用 code-review 独立评审 Standards 和 Spec 两个维度并复验。按 docs-temp/06-handoff.md 写 doc/records/M05.md。只提交本卡，回报分支、基点、完整提交号、证据和缺口，不合并、不推送。
```

### S3　[M07](10-pair/M07.md) · 隔离一次有权限的草稿平移

```text
$pua
只执行 docs-temp/10-pair/M07.md。在独立工作树和任务分支确认 M02 已验收并合入当前基点。读 doc/workflow.md、doc/contracts.md 和卡片指定设计章节，按 Superpowers 组织执行和终审。
只在隔离草稿里平移获准的右侧对象。验证父图不变、修订可追溯，以及固定侧或越界动作被拒。
按 BMAD 一卡一 Story、Matt 逐 AC 红绿再重构，跑回归和严格类型检查，末尾用 code-review 独立评审 Standards 和 Spec 两个维度并复验。按 docs-temp/06-handoff.md 写 doc/records/M07.md。只提交本卡，回报分支、基点、完整提交号、证据和缺口，不合并、不推送。
```

### S4　[M19](10-pair/M19.md) · 在送验前识别重复场景

```text
$pua
只执行 docs-temp/10-pair/M19.md。在独立工作树和任务分支确认 M02 已验收并合入当前基点。读 doc/workflow.md、doc/contracts.md 和卡片指定设计章节，按 Superpowers 组织执行和终审。
核验改名与等价平移去重、网格相位变化保留差异。重复题在正式送验前拦截，并记录生成费用。
按 BMAD 一卡一 Story、Matt 逐 AC 红绿再重构，跑回归和严格类型检查，末尾用 code-review 独立评审 Standards 和 Spec 两个维度并复验。按 docs-temp/06-handoff.md 写 doc/records/M19.md。只提交本卡，回报分支、基点、完整提交号、证据和缺口，不合并、不推送。
```

<a id="batch-4"></a>

## 第 4 批 · 只做硬检查

### S1　[M08](10-pair/M08.md) · 验证合成网络和受保护几何

```text
$pua
只执行 docs-temp/10-pair/M08.md。在独立工作树和任务分支确认 M07、M03 已验收并合入当前基点。读 doc/workflow.md、doc/contracts.md 和卡片指定设计章节，按 Superpowers 组织执行和终审。
在读回几何上检查受保护对象、端点、连接分区和短路。验证明确违规与证据缺失能分别处理。
按 BMAD 一卡一 Story、Matt 逐 AC 红绿再重构，跑回归和严格类型检查，末尾用 code-review 独立评审 Standards 和 Spec 两个维度并复验。按 docs-temp/06-handoff.md 写 doc/records/M08.md。只提交本卡，回报分支、基点、完整提交号、证据和缺口，不合并、不推送。
```

<a id="batch-5"></a>

## 第 5 批 · 演示第一条真实修复路径

### S1　[M09](10-pair/M09.md) · 复现一次真实的指定间距修复

```text
$pua
只执行 docs-temp/10-pair/M09.md。在独立工作树和任务分支确认 M04、M05、M06、M08、M10、M19 已验收并合入当前基点。读 doc/workflow.md、doc/contracts.md 和卡片指定设计章节，按 Superpowers 组织执行和终审。
另读 docs-temp/07-first-run.md 和 docs-temp/05-signoff.md。使用已核准配置、空经验、固定动作和 target_strict，保留基线、初态、候选的真实 GDS 与三份全图报告、位置差、费用和复现命令。不开在线模型，不提交正式父图。缺证就列明未验分支。
按 BMAD 一卡一 Story、Matt 逐 AC 红绿再重构，跑回归和严格类型检查，末尾用 code-review 独立评审 Standards 和 Spec 两个维度并复验。按 docs-temp/06-handoff.md 写 doc/records/M09.md。只提交本卡，回报分支、基点、完整提交号、证据和缺口，不合并、不推送。
```

## 遇到阻塞或准备继续

- **工具缺失**　先完成不依赖真实工具的卡。M03 需要真实 GDS 往返，M04 和 M09 需要真实物理证据。不要用模拟报告放行下游。
- **开发会话要返工**　把 S0 的修复指令发回原会话，沿用原分支。补失败测试、修复和复验，更新同一记录，再将新提交号交回 S0。
- **M09 完成**　先核对[三份报告和位置差](07-first-run.md)。验收合入后只开 [G01](09-session-prompts.md#g01)，它会接手剩余的单题回归并推进至 M99。已验收的卡不重复执行。
- **主控重开**　复用 S0 的启动词，附仍在开发和待验收的卡号、分支、提交号。让它先检查实际仓库，避免重复分派。
