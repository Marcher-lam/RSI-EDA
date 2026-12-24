"""L02: permit-only learning source transfer."""

from rsi_eda.memory.eligibility import (
    LearningPermit,
    SealedSource,
    SourceRef,
    admit_learning,
)


def test_permitted_transfer() -> None:
    seal = SealedSource(
        seal_id="seal-repair-1",
        origin="repair",
        split="development",
        sealed=True,
    )
    permits = (
        LearningPermit(
            seal_id="seal-repair-1",
            purposes=("learn",),
            async_transfer=True,
        ),
    )
    decision = admit_learning(seal, "learn", permits)
    assert decision.admitted is True
    assert isinstance(decision.source_ref, SourceRef)
    assert decision.source_ref.seal_id == "seal-repair-1"
    assert decision.source_ref.origin == "repair"
    assert decision.source_ref.split == "development"
    assert decision.source_ref.purpose == "learn"

    for purpose in ("dispute", "selection", "skill_evidence"):
        rejected = admit_learning(seal, purpose, permits)
        assert rejected.admitted is False
        assert rejected.source_ref is None
        assert purpose in rejected.reason or "purpose" in rejected.reason

    no_transfer = LearningPermit(
        seal_id="seal-repair-1", purposes=("learn",), async_transfer=False
    )
    denied = admit_learning(seal, "learn", (no_transfer,))
    assert denied.admitted is False
    assert denied.source_ref is None
    assert "transfer" in denied.reason


def test_forbid_relabel() -> None:
    all_purposes = ("learn", "dispute", "selection", "skill_evidence")
    permits = (
        LearningPermit(
            seal_id="seal-eval-1",
            purposes=all_purposes,
            async_transfer=True,
        ),
        LearningPermit(
            seal_id="seal-accept-1",
            purposes=all_purposes,
            async_transfer=True,
        ),
        LearningPermit(
            seal_id="seal-mystery-1",
            purposes=all_purposes,
            async_transfer=True,
        ),
        LearningPermit(
            seal_id="seal-derived-1",
            purposes=all_purposes,
            async_transfer=True,
        ),
        LearningPermit(
            seal_id="seal-unpermitted-1",
            purposes=("learn",),
            async_transfer=True,
        ),
    )

    relabeled_eval = SealedSource(
        seal_id="seal-eval-1",
        origin="evaluation",
        split="development",
        sealed=True,
        declared_mode="repair",
    )
    relabeled_accept = SealedSource(
        seal_id="seal-accept-1",
        origin="acceptance",
        split="development",
        sealed=True,
        declared_mode="repair",
    )
    unknown = SealedSource(
        seal_id="seal-mystery-1",
        origin="imported",
        split="development",
        sealed=True,
        declared_mode="repair",
    )
    derived_eval = SealedSource(
        seal_id="seal-derived-1",
        origin="repair",
        split="development",
        sealed=True,
        derived_from=("evaluation",),
    )
    missing_permit = SealedSource(
        seal_id="seal-no-permit",
        origin="wide",
        split="development",
        sealed=True,
    )
    reserved_split = SealedSource(
        seal_id="seal-unpermitted-1",
        origin="repair",
        split="development",
        sealed=True,
        reserved=True,
    )

    for source in (
        relabeled_eval,
        relabeled_accept,
        unknown,
        derived_eval,
        missing_permit,
        reserved_split,
    ):
        for purpose in all_purposes:
            decision = admit_learning(source, purpose, permits)
            assert decision.admitted is False, (source.seal_id, purpose)
            assert decision.source_ref is None, (source.seal_id, purpose)
            assert decision.reason != ""
