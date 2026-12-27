# G05 阶段终审记录

- 阶段：G05 经验冲突与检索（L17–L25、L99）。
- 起点：本地 main `0fc35d0`（含 G04 L16 `65008b1` 与 G03 集成）。终审版本：`6108115`（feature/g05），其后仅并入本次终审小项修正与记录订正（`fix(G05)` 收尾提交）。
- 范围：`git diff 0fc35d0..HEAD` 共 10 个卡提交，31 个文件：10 个 `src/rsi_eda/memory/*.py` 新模块、10 个 `tests/memory/test_*.py`、10 份 `doc/records/L17–L25,L99.md`，`commit.py` 仅在 `SettlementStatus` 增补 `DEFERRED`；无越界路径，无未提交/未跟踪残留，未合并、未推送。

## 终审核对

- 提交归属与顺序：L17→L25→L99 与 31-memory 依赖表一致；基点 `65008b1` 为 main 祖先；逐卡单一提交。
- 接口连通：`compare_scopes`→`rebase`→`open_dispute`→`resolve_dispute` 类型/数据衔接；`view`→`binding`→`match`→`retrieval`；`settlement` 组合 `eligibility/evidence/g3/learn/commit/coordinator/binding/retrieval` 与离线回放。终审确认 `compare_scopes`/`open_dispute`/`resolve_dispute` 尚无生产调用方（供 W12/P08 集成），`coordinate` 遇 `rebase` 的 `coordinate` 仅记 `CONFLICT` 审计而不自动开争议/出计划，属 G05 库函数边界，记入未覆盖项。
- 负例证据：A06（旧绑定复现、新绑定排除收窄范围、无重复发布/争议）；A11（远端/放置/VIA 保护过滤）；A13（移走 `current.json` 恢复原绑定、同编号异文视图/清单/内部不一致 → INVALID）；A14（评测/验收来源 propose 零调用、settle DENIED 且 commits/snapshots/views/experiences/audit 无新增）。
- 最终检查复跑（终审小项修正后）：`python -m pytest -q -p no:cacheprovider` → 797 passed，0 失败/跳过（`final/suite.log`）；`python -m mypy --strict src/rsi_eda tests` → 147 files 无诊断（`final/strict.log`）。
- 逐卡证据齐全（`l17`–`l25`、`l99` 的 ac1/ac2-red/green、card、strict、suite 日志；终审后已重跑 L20/L22/L23/L24/L99 受影响 ac/card 日志与 `final` 日志）。
- 真实实验：未启动任何模型、DRC、RSI-EDA 或官方评分调用；本组为纯文字与受控夹具。

## 终审发现与处理

- 无阻断问题。minor 处理：L20 两项防御分支补测与记录订正；L22/L23/L24/L99 ac-green 日志按评审后计数重跑（5/8/20/5）；`BindingRequest.retrieval_strategy` 默认改为 `rank-v1`；`replay_settlement` 证据引用解析纳入失配报告；A14 阻断用例补视图目录无新增断言。
- 保留未覆盖项（交 S0）：争议→裁决生产接线与跨 ID 范围冲突（`compare_scopes` 生产调用）待 W12/P08/W17/K03 集成；A06/A11/A13/A14 目前仅为组内逻辑证据，系统验收待 P08/P09/E04/E05/E07/E99/K99；真实实验与外部评分需 S0 按清单授权与预算后另行登记。

## 结论

通过。可交 S0 审查与集成。
