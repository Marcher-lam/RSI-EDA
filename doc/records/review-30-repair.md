# 终审　真实修复组（docs-temp/30-repair）

- 范围：分支 `feature/g03`，基点 `6055f3a`（main，D99 集成提交），终点 `69cc31b`；到它共 25 个提交、新增 36 个文件（本记录是第 26 个提交）。基点上已有的文件一个没改。
- 方法：按 `doc/workflow.md`「任务评审」与 `docs-temp/06-handoff.md`「阶段终审指令」。两个新上下文并行评审，只读、不跑测试套件：Standards 轴看跨卡接线、重复、类型、测试与记录；Spec 轴看验收矩阵、原设计各节、组的「环节验收」与各卡交接。每条发现都对照代码核实后才处置；采纳的修正先写失败断言再改。
- 逐卡提交：R01 `e38566e`、`d8270e3`；R02 `a3e4875`、`1d669af`；R03 `9b220c3`；R04 `b4d7d25`；R05 `69a2159`、`75ca228`、`e8f46e0`、`eb08639`；R06 `24e4c0d`；R07 `e0317b3`；R08 `711b870`；R09 `18b421a`；R10 `15b2eb8`；R11 `191be01`、`9f66ef6`、`08528ba`（两次接口补记）；R99 `1d88c39`。R02、R05、R11 的第二个及以后的提交是下游卡按契约提的接口补记。

## 结论

在「不接真实物理工具」的前提下，本组可以作为「待 S0 验收」的候选：12 张卡的两条 AC 都在受控后端与录制决策上红→绿，全量回归与严格类型检查通过，验收矩阵点名的反例都有测试为证。**真实初态、真实 KLayout、开发区块与在线模型没有接**，须由 S0 以新授权显式运行（见各卡记录的「待外部验证」）。终审查出两条阻断，都已补失败测试并修复。

## 发现与处置

两路合计：Standards 1 阻断、8 should-fix、5 note；Spec 1 阻断、5 should-fix、3 note。逐条核实后的处置：

| 发现 | 核实 | 处置 |
|---|---|---|
| **阻断**（Spec）接受步骤没把读回绑到候选：只查摘要变了、报告已验证，不查图形。后端交一个新摘要配原图的图形也算接受（§4.2.3 L245、L247） | 属实。补的断言在修正前跑出 `COMPLETED`（`r11/final-red.log`） | 已修：读回的对象须与候选草稿逐个相等，否则记未验证、父图不动（`5c11efe`） |
| **阻断**（Standards）R07 `decode` 解析遇 `MemoryError` 会抛出，与「模型返回什么都不抛」不符；R08 第二轮修过同一缺陷 | 属实（`r07/final-red.log`） | 已修：`_UNREADABLE` 与 R08 一致（`151ab22`） |
| should-fix（Spec）R99 交接对真实后端的要求漏了 `settles`——它是「越权不提交」「连通缺证不提交」的唯一闸门 | 属实 | 已补进 `doc/records/R99.md`（`69cc31b`） |
| should-fix（Spec）R99 档案不存编辑依据（§5.1 L277） | 属实：只有答复原话，没有结构 | 已修：program 事件写入 `basis`（`69cc31b`） |
| should-fix（Spec）`settles`、`read_back` 不入账 | 属实。本组的 `Tools` 协议不替后端记账；`read_back` 应复用检查已出的报告 | 写进 `doc/records/R99.md`，交 S0 |
| should-fix（Spec）A10「同一事件重送返回原结果、内容不同则拒绝」在本组没有落点 | 属实：这是 M 系列事件账的事；本组保证同一份草稿不送验两次、不接受两次 | 写进 `doc/records/R99.md`，交 S0 |
| should-fix（Spec）R06 交接把 `expand` 的调用方写成 R09 | 属实：调用方是 R11 | 已更正（`733c303`） |
| should-fix（Standards）`replay` 对嵌套过深的档案抛 `RecursionError` | 属实（`r99/final-red.log`） | 已修（`69cc31b`） |
| should-fix（Standards）R99 解析 R11 `shown` 的 JSON 取父图，靠的是没承诺的形状 | 属实；单卡评审时保留过 | 已修：R11 接口补记三 `Round.parent`（`5c11efe`），R99 改用（`69cc31b`） |
| should-fix（Standards）五张卡各有一份同名的 `Outcome` 字面量，成员重叠、语义无关 | 属实 | 未改：跨五张卡改名，收益是可读性，留给 S0 |
| should-fix（Standards）`doc/contracts.md` 没有登记本组的任何类型 | 属实 | 未改：共享索引不在本组的写入范围，交 S0 |
| should-fix（Standards）私有函数在多张卡里重复，`_said` 的守卫范围已漂移：R09 `except Exception`，R10、R11、R99 `except BaseException` | 属实。试着统一时撞上 R11 自己的既有用例（`__str__` 抛 `SystemExit` 须被吞）；两种口径各有用例撑着 | 未改，撤回了试改，交 S0 裁定。R08 的 `_describe` 没有守卫，但只用于解析器与内建异常，子集里造不出会抛的 `__str__`，不改 |
| should-fix（Standards）测试替身 `_shape` 在七个测试文件各有一份，签名已漂移 | 属实 | 未改：跨七个文件，留给 S0 |
| should-fix（Standards）R11 手写 G2 的 `Decision` 成员 | 属实 | 未改：换成另一组字面量同样不被类型检查约束 |
| note（Spec）R04 记录说工具抛的 `ValueError`「被拒」 | 属实：R09 记成失败（`failed`） | 已更正（`733c303`） |
| note（Standards）三行 93 列；三个未用的导入 | 属实 | 已修（`590d071`、`5c11efe`、`ae697eb`） |
| note（Standards）`Side` 三种词表（上下在 R04 叫 bottom/top，在 R05 叫 below/above）；R11 用 `cast` 把 `InitialStatus` 当 `Outcome`；超时一支的失败说法丢 `Type:` | 属实 | 未改，交 S0 |
| note（Spec）§7「缺关键证据且无法补齐 → 保留最近接受版」没有单独的箭头 | 与 `doc/records/R11.md` 的说法一致：靠 Actor 停、程序重复或预算停，结果等价 | 未改 |
| note（Spec）§5.2 的七分账在 R99 的 `Cost` 里按资源合并（显式预演、验证里的预演、补查都是 `preview`） | 属实；`purpose` 在 spend 事件里分得开 | 未改，交 S0 |

## 复验

- 全量回归 909 passed，无失败/跳过（`final/suite.log`）；严格 mypy 104 files 无诊断（`final/strict.log`）；本组代码文件行宽均不超过 92 列（中文按 2 列）。
- 变异：R07 定向 1 项（`final/mutation-r07.log`）、R11 135 项（`final/mutation-r11.log`）、R99 240 项（`final/mutation-r99.log`）全部被抓住，无等价项。R01 只改了排版、R09 只删了一个未用的导入、R04 与 R06 只改记录，没有重跑它们的变异清单。
- 红绿证据：R07 `r07/final-red.log` → `final-green.log`；R11 `r11/final-red.log` → `final-green.log`；R99 `r99/final-red.log` → `final-card.log`（32 passed）。
- 证据根 `~/Developer/RSI-EDA-workspace/evidence/RSI-EDA-g03.jQjEqtuC/`；终审评审人的探针在 `review-spec/`。

## 验收矩阵对照

由终审 Spec 轴核对、逐个节点名复核存在：

| 反例 | 证据 |
|---|---|
| A10 接受后再拒、耗尽额度 | R99 `test_failed_next`、`test_the_budget_running_out_after_an_acceptance_keeps_the_first`；R11 `test_exhausted` |
| A10 旧父 | R09 `test_post_verify`；R99 `test_a_check_that_names_another_parent_is_no_verdict` |
| A10 验后编辑 | R09 `test_post_verify`；R99 `test_an_edit_after_the_verify_changes_nothing` |
| A10 重发同一事件 | R11 `test_a_draft_is_sent_for_a_formal_check_once`（停机，不是「返回原结果」）；「内容不同则拒绝」不在本组 |
| A11 共享定义、不可编辑 | R09 `test_a_shared_definition_moves_all_of_its_placements`、`test_a_shape_that_may_not_be_edited_stays` |
| A11 远端新增不提交 | R11 `test_exhausted`（G2 `new_location`）；真实后端的 `settles` 要求见 `doc/records/R99.md` |
| A12 对象与关系截断 | R02 `test_next_page`；R05 `test_relation_cap`；R99 `test_a_truncated_looking_turns_a_page_before_the_check` |
| A12 扩窗无进展 | R06 `test_no_progress`；R99 `test_how_the_looking_went_is_written_down` |
| A12 只预演 | R05 `test_local_veto`；R11 `test_an_eliminated_candidate_is_never_checked` |
| §8.3 跨窗与远端 | R06 `test_remote_gap` |
| §8.3 分别截断、补不齐即停 | R06 `test_pages_objects_and_relations_separately` |
| §8.3 局部阻碍不跑正式检查 | R05 `test_local_veto`；R11 `test_an_eliminated_candidate_is_never_checked` |
| §8.3 全图新增、连通缺证 | R11 `test_exhausted`、`test_a_candidate_short_of_evidence_is_not_sent`；R99 `test_a_candidate_short_of_connectivity_evidence_keeps_the_first` |
| §8.3 验后改稿、预算耗尽 | R99 `test_an_edit_after_the_verify_changes_nothing`、`test_the_budget_running_out_after_an_acceptance_keeps_the_first` |

## 未覆盖项

- 真实物理工具一项都没接：真实初态、真实 KLayout 的正式检查、开发区块（Block5）、在线模型、评分器。
- 独立低权限进程与资源限制未实现（R08 起）。闸门 `RepairBudget.edits` 与 `Context.edits` 默认关；本组的测试在内存里的受控后端上打开它。
- 技能默认关闭；文字经验视图只接显式空库；开发回流构造期即拒。这三样按验收矩阵的说法是「未启用，未验收」。
- R09–R11、R99 的跨解释器核实未跑（本机只有 3.12 的 klayout）；R01–R08 已在 3.10–3.13 上核过。
- 各卡单卡评审之后的修正与本终审的修正，都没有再送一轮评审。

## 留给 S0 的裁定

1. `_said`、`_digest`、`_text`、`_DATA`、`_overlaps`、`_violations_left`/`_remaining` 等私有函数的跨卡重复：哪几组合并、放哪个模块。其中 `_said` 的守卫范围两种口径都有用例，合并前要先定「`__str__` 抛宿主中断时吞不吞」。
2. 同名不同物的类型（`Outcome`、`Side`、`Limits`、`_names`、`_named`）要不要统一改名。
3. `doc/contracts.md` 登记本组的接口：`Tools`、`Backend`、`run_repair`、档案 schema、R07 的响应协议、隔离闸门。
4. 测试替身（`_shape` 七份等）要不要收成共用的测试模块。
5. 各卡记录「交接」节里请 S0 确认的裁定：R07 四处、R08 的白名单、R09、R10、R11 的 1–7、R99 的 1–5。

## 集成补记（第二批合入 main；R99 未合入）

本记录先在 `feature/g03` 上写成，随第二批合入 main 时补记如下。上文涉及 R99 的提交号与用例数只在 `feature/g03` 上成立。

- **合入 main 的是**：R08–R11 与 5 个终审修正提交。R08–R11 经合并提交 `--no-ff` 合入（父提交为 main `367bdae` 与 `feature/g03` 的 `08528ba`），原提交号不变：R08 `711b870`、R09 `18b421a`、R10 `15b2eb8`、R11 `191be01`、`9f66ef6`、`08528ba`。
- **挑拣来的提交，哈希变了**：R01 `590d071`→`906c0f0`；R04/R06 `733c303`→`22e16ec`；R07 `151ab22`→`7d5152f`；R09 `ae697eb`→`2f4081c`；R11 `5c11efe`→`4d4dd0b`；本记录 `13709a4`→`724c863`、`20a840a`→`7d696a9`。另补一条文档修正 `1ea5b26`（R11 交接写上「读回的对象须与候选草稿逐个相等」）。
- **没有合入**：R99 的 `1d88c39`、`69cc31b`（`src/rsi_eda/repair/run.py`、`tests/repair/test_run.py`、`doc/records/R99.md`）。R99 的 AC1 点名真实 KLayout 与开发块，现有证据只是受控后端与录制决策；按 `doc/workflow.md`「没有真实记录时，只能报告逻辑用例通过」「已验收要求……该卡要求的真实证据齐备」，它停在「待外部验证」。
- **集成树上的复验**（main `367bdae` 起到 `1ea5b26`，其后的本补记只改本文件）：受影响测试 `tests/actor tests/repair tests/tools` 279 passed；全量回归 1007 passed，无失败/跳过；严格 mypy 155 files 无诊断。证据在 `~/Developer/RSI-EDA-workspace/evidence/RSI-EDA-g03-s0-int.cHgi0UEa/`（`affected.log`、`suite.log`、`strict.log`、`acceptance.md`）。
- **阶段出口的整体终审**（两个新上下文，分别看集成与修正质量、Spec 与就绪度）：无阻断，结论都是可以推进 main。should-fix 四条：
  1. R11 交接没同步「读回须等于候选」——已补（`1ea5b26`）。
  2. `doc/contracts.md` 没登记本组接口与隔离闸门——不在卡片写入范围，须 S0 来做；在任何人打开 `edits` 之前，把「未实证前不得启用模型编辑」写进契约。
  3. R99 自建 `ExperienceView`，与 G05 的 L22（`memory/view.py` 的 `FrozenView`）是两回事——R99 合入前应改为消费 `FrozenView`。
  4. R99 不记初态检查的账——归属须 S0 定。
- **R99 合入前还欠**：真实后端上的 AC1（独占输出目录里跑一次 `run_repair`，再对同一目录跑 `replay`，保留凭据）；R09–R11 与 R99 的跨解释器核实。
- **下游因此卡住**：W00、W07、W99、E13 的直接依赖里有 R99；G06 的开门条件是 R99 与 L99 都已验收并合入。
- **R99 合入补记（2026-12-25 晚）**：R99 返工后合入 main（`feature/g03-r99` 经 `integration/g03-on-02a0e4e`）。上面 should-fix 第 3 条（`ExperienceView` → `FrozenView`）与第 4 条（初态检查记账）已解决：视图改用 L22 `FrozenView`（构造函数与回放都以 `verify_frozen_view` 重核，只收空库视图）；初态检查归调用方基线（D12 `begin_block` 记一笔 `drc`），`Backend.opening()` 只读不记账，`run_repair` 的 `cost` 与 spend 只算本运行在账本上记的那些（账本可先有调用方的账）。R99 的 AC1 真实部分仍待 S0 授权的显式运行，记录标「待外部验证」；`doc/contracts.md` 未登记本组接口与隔离闸门仍留 S0。
