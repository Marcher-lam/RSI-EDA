"""L03: Learn sees only the sealed task context and records the decision."""

from rsi_eda.memory.learn import (
    Claim,
    LearnBinding,
    LearnContext,
    Proposal,
    ProposerDecision,
    SealedTask,
    TaskRecord,
    propose,
)


def _binding() -> LearnBinding:
    return LearnBinding(
        task_id="task-1",
        revision=1,
        origin="wide",
        split="development",
        view_id="view-001",
        view=("view:rule-bundle:asap7-config-a", "view:batch-open:batch-1"),
    )


def _task() -> SealedTask:
    return SealedTask(
        task_id="task-1",
        run_id="run-1",
        revision=1,
        origin="wide",
        split="development",
        sealed=True,
        terminal="failed",
        inputs=("input:gap_dbu=4", "input:topology=same_net_overlapping_metal"),
        actions=("action:translate_x:right_route",),
        evidence=("evidence-00001",),
        scope="same_net_overlapping_metal",
        prohibitions=("禁止整对象删除",),
        recheck=("目标间距", "通孔覆盖", "要求保持的连接"),
        siblings=(
            TaskRecord(
                task_id="task-2",
                revision=1,
                terminal="passed",
                inputs=("sibling secret input",),
                actions=("action:other",),
                evidence=("evidence-00002",),
            ),
        ),
        session_summaries=("冲突会话摘要：兄弟题已成功删除目标图形。",),
    )


def test_sealed_context() -> None:
    binding = _binding()
    task = _task()
    seen: list[LearnContext] = []

    def recorded(context: LearnContext) -> ProposerDecision:
        seen.append(context)
        flat = " ".join(
            (
                *context.inputs,
                *context.actions,
                *context.evidence,
                *context.view,
                context.scope,
                *context.prohibitions,
                *context.recheck,
            )
        )
        assert "sibling secret" not in flat
        assert "兄弟题已成功" not in flat
        assert not hasattr(context, "siblings")
        assert not hasattr(context, "session_summaries")
        assert context.task_id == "task-1"
        assert context.terminal == "failed"
        assert context.view == binding.view
        return ProposerDecision(
            operation="add",
            reason="记录同网重叠场景的有效边经验",
            citations=("evidence-00001",),
            claims=(
                Claim(
                    text="退让单片金属不保证有效边等量退让",
                    kind="negative",
                    scope="same_net_overlapping_metal",
                ),
            ),
        )

    proposal = propose(binding, task, recorded, 1)

    assert isinstance(proposal, Proposal)
    assert proposal.admitted is True
    assert proposal.operation == "add"
    assert proposal.calls == 1
    assert proposal.budget == 1
    assert proposal.task_id == "task-1"
    assert proposal.view_id == "view-001"
    assert proposal.scope == "same_net_overlapping_metal"
    assert proposal.prohibitions == ("禁止整对象删除",)
    assert proposal.recheck == ("目标间距", "通孔覆盖", "要求保持的连接")
    assert proposal.citations == ("evidence-00001",)
    assert proposal.claims[0].kind == "negative"
    assert proposal.publish_request is None
    assert len(seen) == 1
    assert seen[0].inputs == task.inputs
    assert seen[0].actions == task.actions
    assert seen[0].evidence == task.evidence
    assert seen[0].view == binding.view


def test_no_learn_access() -> None:
    from dataclasses import replace

    calls: list[LearnContext] = []

    def recorded(context: LearnContext) -> ProposerDecision:
        calls.append(context)
        raise AssertionError("proposer must not be called")

    eval_binding = replace(_binding(), origin="evaluation", split="evaluation")
    eval_task = replace(_task(), origin="evaluation", split="evaluation")
    blocked_eval = propose(eval_binding, eval_task, recorded, 1)
    assert calls == []
    assert blocked_eval.admitted is False
    assert blocked_eval.calls == 0
    assert blocked_eval.publish_request is None
    assert blocked_eval.operation == "no_update"

    accept_task = replace(_task(), origin="acceptance", split="acceptance")
    blocked_accept = propose(_binding(), accept_task, recorded, 1)
    assert calls == []
    assert blocked_accept.admitted is False
    assert blocked_accept.calls == 0

    unsealed_terminal = replace(_task(), terminal=None)
    blocked_terminal = propose(_binding(), unsealed_terminal, recorded, 1)
    assert calls == []
    assert blocked_terminal.admitted is False
    assert blocked_terminal.calls == 0
    assert blocked_terminal.publish_request is None

    unsealed = replace(_task(), sealed=False)
    blocked_unsealed = propose(_binding(), unsealed, recorded, 1)
    assert calls == []
    assert blocked_unsealed.admitted is False
    assert blocked_unsealed.calls == 0


def test_invalid_decision_counts_the_call() -> None:
    seen: list[LearnContext] = []

    def invalid(context: LearnContext) -> ProposerDecision:
        seen.append(context)
        return ProposerDecision(
            operation="add", reason="invalid citation",
            citations=("evidence-99999",),
        )

    proposal = propose(_binding(), _task(), invalid, 1)

    assert len(seen) == 1
    assert proposal.admitted is False
    assert proposal.calls == 1
    assert proposal.operation == "no_update"
    assert "citation" in proposal.reason
