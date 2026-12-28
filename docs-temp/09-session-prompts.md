# 09　M09 之后的 10 个开发 Session

**每组复制一次，组内自动逐卡推进。** [首次演示](08-session-start.md)的 12 张卡不变。后续 122 张 Story 分进 10 个会话。主线只开 G01–G08，G09、G10 按需开启。沿用原主控 S0，按下表最多同时开 **1 个主控和 2 个开发会话**。

**先做 G01，再做 G02。** 接着并行开 G03 和 G04。G04 通过就可开 G05。G03 和 G05 都通过后，依次做 G06、G07、G08。最后两组可以并行。

| 复制哪一段 | 上游已验收并合入 | 卡数 | 交付 |
|---|---|---:|---|
| [G01　单题验收](09-session-prompts.md#g01) | M09 | 10 | M99 真实回归 |
| [G02　RSI-EDA 的 DAC26 接入](09-session-prompts.md#g02) | G01 | 15 | D15 评分及 RSI-EDA 接入验收 |
| [G03　空库真实修复](09-session-prompts.md#g03) | G02 | 12 | R99 独立修复 |
| [G04　文字经验写入与恢复](09-session-prompts.md#g04) | G02 | 16 | L16 中断恢复 |
| [G05　经验冲突与检索](09-session-prompts.md#g05) | G04 | 10 | L99 文字结算 |
| [G06　Wide 与共同前缀](09-session-prompts.md#g06) | G03、G05 | 19 | W99 可恢复的 P |
| [G07　配对 DRS 与独立复验](09-session-prompts.md#g07) | G06 | 10 | P99 主线，P07 可选 |
| [G08　冻结评测与汇总](09-session-prompts.md#g08) | G07 主线 | 12 | E99 独立汇总 RSI-EDA 的 E2 结果 |
| [G09　可选 · 技能与 E3 消融](09-session-prompts.md#g09) | G08 | 10 | K99 与 X01 |
| [G10　可选 · 共享发布与 E4 消融](09-session-prompts.md#g10) | G08 | 8 | C99 与 X02 |

## 一组怎样执行

- **只复制本组代码块。** 卡号对应同名 Markdown 文件。组外依赖从已验收的本地 `main` 读取，组内依赖使用本分支上已验证的前序提交。先核对已有记录，已验收的卡不重做。含可选卡的组只执行已选范围。
- **一次只做一张卡。** 每张卡保留原 AC、测试、类型检查、Standards 和 Spec 评审与独立提交。完成即继续，不用再发“下一张”。若外部条件不齐，先做组内其他就绪卡，等条件补齐后从第一张未完成卡恢复。真实实验需有授权和预算。
- **组末交给 S0。** 按[交接模板](06-handoff.md)汇总分支、组基点、最终提交、逐卡提交号及未验项。使用[主控审查与集成指令](08-session-start.md#handoff)核实整组提交范围。跨组只放行已通过且已合入的依赖。G07 的 P07 未选时不影响 G08。

<a id="g01"></a>

## G01　单题验收

[10-pair](10-pair/README.md) · 10 张卡

```text
$pua
执行 RSI-EDA G01。确认 M09 已验收并合入本地 main。基于该版本使用独立工作树和开发分支，读 doc/workflow.md、doc/contracts.md。按组连续执行 docs-temp/10-pair 下的卡，顺序为
M11 M13 M12 M15 M14 M16 M20 M17 M18 M99
复用 M09 的真实报告路径，补齐同权限隐藏参考解、双策略和过期许可。用 M20 的独立双目标输入验证先接受再拒绝。M99 按 A01、A02、A07–A10 交付真实物理证据与离线复核结果。
Superpowers 管外层循环和终审。BMAD 一卡一 Story，逐卡读原设计并核实依赖。按 Matt 逐 AC 做 Red → Green，全绿后按需重构，仅跑 RSI-EDA 的回归和严格类型检查，末尾做 Standards 与 Spec 两项 code-review。
每卡写 doc/records/<卡号>.md 并单独提交，通过后自动继续下一张就绪卡。已验收的卡跳过，缺证时记录断点并暂停依赖卡。正式实验交 S0 核准授权和预算后启动。组末按 docs-temp/06-handoff.md 向 S0 汇报逐卡提交与证据，不合并、不推送。
```

<a id="g02"></a>

## G02　RSI-EDA 的 DAC26 接入

[20-dac26](20-dac26/README.md) · 15 张卡

```text
$pua
执行 RSI-EDA G02。确认 G01 的 M99 已验收并合入本地 main。基于该版本使用独立工作树和开发分支，读 doc/workflow.md、doc/contracts.md。按组连续执行 docs-temp/20-dac26 下的卡，顺序为
D01 D02 D03 D04 D05 D06 D07 D08 D09 D10 D11 D12 D13 D14 D15
先清点只读输入，再打通脚本映射、全图检查、sanity 与评分交接。只使用 RSI-EDA 和官方只读输入，在获准开发块上以空经验验证无改回环、合法动作及违规和远端破坏的拦截。按 D01–D15 交付逐块支持清单、官方结果和独立复评分记录。
Superpowers 管外层循环和终审。BMAD 一卡一 Story，逐卡读原设计并核实依赖。按 Matt 逐 AC 做 Red → Green，全绿后按需重构，仅跑 RSI-EDA 的回归和严格类型检查，末尾做 Standards 与 Spec 两项 code-review。
每卡写 doc/records/<卡号>.md 并单独提交，通过后自动继续下一张就绪卡。已验收的卡跳过，缺证时记录断点并暂停依赖卡。正式实验交 S0 核准授权和预算后启动。组末按 docs-temp/06-handoff.md 向 S0 汇报逐卡提交与证据，不合并、不推送。
```

<a id="g03"></a>

## G03　空库真实修复

[30-repair](30-repair/README.md) · 12 张卡

```text
$pua
执行 RSI-EDA G03。确认 G02 的 D01–D15 已完成 RSI-EDA 的接入验收并合入本地 main。基于该版本使用独立工作树和开发分支，读 doc/workflow.md、doc/contracts.md。按组连续执行 docs-temp/30-repair 下的卡，顺序为
R01 R02 R03 R04 R05 R06 R07 R08 R09 R10 R11 R99
从空库启动，打通定位、测量、预演、扩窗和受控编辑。R99 用开发块验证最后接受稿及失败回退，注明模型决策是录制还是真实调用。本组不依赖文字经验。
Superpowers 管外层循环和终审。BMAD 一卡一 Story，逐卡读原设计并核实依赖。按 Matt 逐 AC 做 Red → Green，全绿后按需重构，仅跑 RSI-EDA 的回归和严格类型检查，末尾做 Standards 与 Spec 两项 code-review。
每卡写 doc/records/<卡号>.md 并单独提交，通过后自动继续下一张就绪卡。已验收的卡跳过，缺证时记录断点并暂停依赖卡。正式实验交 S0 核准授权和预算后启动。组末按 docs-temp/06-handoff.md 向 S0 汇报逐卡提交与证据，不合并、不推送。
```

<a id="g04"></a>

## G04　文字经验写入与恢复

[31-memory](31-memory/README.md) · 16 张卡

```text
$pua
执行 RSI-EDA G04。确认 G02 的 D01–D15 已完成 RSI-EDA 的接入验收并合入本地 main。基于该版本使用独立工作树和开发分支，读 doc/workflow.md、doc/contracts.md。按组连续执行 docs-temp/31-memory 下的卡，顺序为
L01 L02 L03 L04 L05 L06 L07 L08 L09 L10 L11 L12 L13 L14 L15 L16
按许可核验证据来源，接通 Learn、G3 和单发布者持久化。用隔离目录验证重复事件、回退和中断恢复。交付 L16 的恢复证据及供下一组复用的提交、快照和事件接口。
Superpowers 管外层循环和终审。BMAD 一卡一 Story，逐卡读原设计并核实依赖。按 Matt 逐 AC 做 Red → Green，全绿后按需重构，仅跑 RSI-EDA 的回归和严格类型检查，末尾做 Standards 与 Spec 两项 code-review。
每卡写 doc/records/<卡号>.md 并单独提交，通过后自动继续下一张就绪卡。已验收的卡跳过，缺证时记录断点并暂停依赖卡。正式实验交 S0 核准授权和预算后启动。组末按 docs-temp/06-handoff.md 向 S0 汇报逐卡提交与证据，不合并、不推送。
```

<a id="g05"></a>

## G05　经验冲突与检索

[31-memory](31-memory/README.md) · 10 张卡

```text
$pua
执行 RSI-EDA G05。确认 G04 的 L16 已验收并合入本地 main。基于该版本使用独立工作树和开发分支，读 doc/workflow.md、doc/contracts.md。按组连续执行 docs-temp/31-memory 下的卡，顺序为
L17 L18 L19 L20 L21 L22 L23 L24 L25 L99
复用已验的存储与回退接口，处理范围冲突、暂停、冻结视图和按目标检索。L99 验证同一题结算一次、旧视图可复现、收窄范围生效、评测来源被拒。本组无需等待 G03。
Superpowers 管外层循环和终审。BMAD 一卡一 Story，逐卡读原设计并核实依赖。按 Matt 逐 AC 做 Red → Green，全绿后按需重构，仅跑 RSI-EDA 的回归和严格类型检查，末尾做 Standards 与 Spec 两项 code-review。
每卡写 doc/records/<卡号>.md 并单独提交，通过后自动继续下一张就绪卡。已验收的卡跳过，缺证时记录断点并暂停依赖卡。正式实验交 S0 核准授权和预算后启动。组末按 docs-temp/06-handoff.md 向 S0 汇报逐卡提交与证据，不合并、不推送。
```

<a id="g06"></a>

## G06　Wide 与共同前缀

[32-wide](32-wide/README.md) · 19 张卡

```text
$pua
执行 RSI-EDA G06。确认 G03 的 R99 和 G05 的 L99 已验收并合入本地 main。基于该版本使用独立工作树和开发分支，读 doc/workflow.md、doc/contracts.md。按组连续执行 docs-temp/32-wide 下的卡，顺序为
W00 W01 W02 W03 W04 W05 W06 W07 W08 W16 W17 W09 W10 W11 W12 W13 W14 W15 W99
先接文字检索，再做两类样本。W16、W17 先于 W09。验证仅失败题重出、并行执行按题号结算、费用可追踪。W99 交付真实整批证据及可跨进程恢复的前缀 P。
Superpowers 管外层循环和终审。BMAD 一卡一 Story，逐卡读原设计并核实依赖。按 Matt 逐 AC 做 Red → Green，全绿后按需重构，仅跑 RSI-EDA 的回归和严格类型检查，末尾做 Standards 与 Spec 两项 code-review。
每卡写 doc/records/<卡号>.md 并单独提交，通过后自动继续下一张就绪卡。已验收的卡跳过，缺证时记录断点并暂停依赖卡。正式实验交 S0 核准授权和预算后启动。组末按 docs-temp/06-handoff.md 向 S0 汇报逐卡提交与证据，不合并、不推送。
```

<a id="g07"></a>

## G07　配对 DRS 与独立复验

[40-drs](40-drs/README.md) · 10 张卡

```text
$pua
执行 RSI-EDA G07。确认 G06 的 W99 已验收并合入本地 main。基于该版本使用独立工作树和开发分支，读 doc/workflow.md、doc/contracts.md。按组连续执行 docs-temp/40-drs 下的卡，顺序为
P01 P02 P03 P04 P05 P06 P08 P09 P99 P07
先跑主协议。核对同基线、同动作、四次基本 DRC、两侧 G2、整对结论与独立题复验。无合格命题如实记录 STALLED。P99 后的 P07 是独立可选实验，只有明确选做并有单独额度时才执行，否则列为未启用，不阻塞主线。
Superpowers 管外层循环和终审。BMAD 一卡一 Story，逐卡读原设计并核实依赖。按 Matt 逐 AC 做 Red → Green，全绿后按需重构，仅跑 RSI-EDA 的回归和严格类型检查，末尾做 Standards 与 Spec 两项 code-review。
每卡写 doc/records/<卡号>.md 并单独提交，通过后自动继续下一张就绪卡。已验收的卡跳过，缺证时记录断点并暂停依赖卡。正式实验交 S0 核准授权和预算后启动。组末按 docs-temp/06-handoff.md 向 S0 汇报逐卡提交与证据，不合并、不推送。
```

<a id="g08"></a>

## G08　冻结评测与汇总

[50-evaluation](50-evaluation/README.md) · 12 张卡

```text
$pua
执行 RSI-EDA G08。确认 G07 的 P99 已验收并合入本地 main。基于该版本使用独立工作树和开发分支，读 doc/workflow.md、doc/contracts.md。按组连续执行 docs-temp/50-evaluation 下的卡，顺序为
E01 E02 E03 E04 E05 E07 E08 E09 E10 E11 E13 E99
只评测 RSI-EDA。先冻结分割、预算与计分，从同一 P 分出继续 Wide 和配对 DRS 两支。正式运行先核准授权与预算，回归不得触发重复付费。E99 仅依据 RSI-EDA 的 E2 记录报告两种成本口径、无效分母和独立复评分。
Superpowers 管外层循环和终审。BMAD 一卡一 Story，逐卡读原设计并核实依赖。按 Matt 逐 AC 做 Red → Green，全绿后按需重构，仅跑 RSI-EDA 的回归和严格类型检查，末尾做 Standards 与 Spec 两项 code-review。
每卡写 doc/records/<卡号>.md 并单独提交，通过后自动继续下一张就绪卡。已验收的卡跳过，缺证时记录断点并暂停依赖卡。正式实验交 S0 核准授权和预算后启动。组末按 docs-temp/06-handoff.md 向 S0 汇报逐卡提交与证据，不合并、不推送。
```

<a id="g09"></a>

## G09　可选 · 技能与 E3 消融

[60-skills](60-skills/README.md) · [62-experiments](62-experiments/README.md) · 10 张卡

```text
$pua
执行 RSI-EDA G09。确认 G08 的 E99 已验收并合入本地 main。基于该版本使用独立工作树和开发分支，读 doc/workflow.md、doc/contracts.md。按组连续执行 docs-temp/60-skills、docs-temp/62-experiments 下的卡，顺序为
K01 K02 K03 K04 K05 K06 K07 K08 K99 X01
在独立开发题上复验候选，核对依赖、撤销和原入口禁用。通过 K99 后才按已登记的独立清单做 X01。分别报告技能证据和 E3 效果，不从正式评测回流。
Superpowers 管外层循环和终审。BMAD 一卡一 Story，逐卡读原设计并核实依赖。按 Matt 逐 AC 做 Red → Green，全绿后按需重构，仅跑 RSI-EDA 的回归和严格类型检查，末尾做 Standards 与 Spec 两项 code-review。
每卡写 doc/records/<卡号>.md 并单独提交，通过后自动继续下一张就绪卡。已验收的卡跳过，缺证时记录断点并暂停依赖卡。正式实验交 S0 核准授权和预算后启动。组末按 docs-temp/06-handoff.md 向 S0 汇报逐卡提交与证据，不合并、不推送。
```

<a id="g10"></a>

## G10　可选 · 共享发布与 E4 消融

[61-shared](61-shared/README.md) · [62-experiments](62-experiments/README.md) · 8 张卡

```text
$pua
执行 RSI-EDA G10。确认 G08 的 E99 已验收并合入本地 main。基于该版本使用独立工作树和开发分支，读 doc/workflow.md、doc/contracts.md。按组连续执行 docs-temp/61-shared、docs-temp/62-experiments 下的卡，顺序为
C01 C02 C03 C04 C05 C06 C99 X02
在隔离目录验证单机并发、冲突、重送与中断恢复，C99 仅审查文字模式，不直接开启共享写入。启用技能的共享验证另需 K99。X02 是独立 E4 调度消融，按单独清单和额度执行，不依赖 C99 或 G09。
Superpowers 管外层循环和终审。BMAD 一卡一 Story，逐卡读原设计并核实依赖。按 Matt 逐 AC 做 Red → Green，全绿后按需重构，仅跑 RSI-EDA 的回归和严格类型检查，末尾做 Standards 与 Spec 两项 code-review。
每卡写 doc/records/<卡号>.md 并单独提交，通过后自动继续下一张就绪卡。已验收的卡跳过，缺证时记录断点并暂停依赖卡。正式实验交 S0 核准授权和预算后启动。组末按 docs-temp/06-handoff.md 向 S0 汇报逐卡提交与证据，不合并、不推送。
```
