"""R03: read one rule's original text from the frozen rule bundle."""

from dataclasses import fields, replace
from pathlib import Path

import pytest

from rsi_eda.tools.rules import RuleBundle, RuleEntry, RuleText, rule

_TARGET = RuleEntry("M1.S.1: same-layer M1 spacing >= 27", "DBU")
_SECONDARY = RuleEntry("V1.EN.1: V1 enclosure by M1 >= 4", "DBU")
_BUNDLE = RuleBundle(
    bundle_sha256="d" * 64,
    version="asap7-block-v1",
    entries={"M1.S.1": _TARGET, "V1.EN.1": _SECONDARY},
)


def test_secondary_rule() -> None:
    # 报告里出现任务未预期的 V1.EN.1：按 ID 直接可取同包原文、量纲和版本。
    secondary = rule(_BUNDLE, "V1.EN.1")

    assert secondary == RuleText("V1.EN.1", _SECONDARY, "d" * 64, "asap7-block-v1")
    assert secondary.registered is True

    # 已知规则与新出现的规则出自同一个冻结规则包。
    known = rule(_BUNDLE, "M1.S.1")

    assert known.registered is True
    assert (known.entry, known.bundle_sha256, known.version) == (
        _TARGET,
        "d" * 64,
        "asap7-block-v1",
    )


def test_foreign_deck() -> None:
    before = rule(_BUNDLE, "M1.S.1")
    other_deck = RuleBundle(
        bundle_sha256="e" * 64,
        version="asap7-block-v2",
        entries={"M9.S.1": RuleEntry("M9.S.1: only in the other deck", "DBU")},
    )

    # 想提供路径、deck 或脚本文件名、带 deck 前缀的名字：一律被拒。
    for offered in (
        "/bench/testcase/asap7/block/rules.lydrc",
        "bench/rules",
        "rules.lydrc",
        "Block2:V1.EN.1",
        "./deck.drc",
    ):
        with pytest.raises(ValueError, match="rule id"):
            rule(_BUNDLE, offered)

    # 想直接换成别的 deck：这个位置只收规则 ID，换成别的东西同样被拒。
    for substitute in (
        Path("/bench/testcase/asap7/block/rules.lydrc"),
        other_deck,
        {"deck": "rules-v2.lydrc", "rule_id": "V1.EN.1"},
        1,
    ):
        with pytest.raises(ValueError, match="rule id"):
            rule(_BUNDLE, substitute)  # type: ignore[arg-type]

    # 只在别的 deck 里才有的规则：明示未登记，不退到那个 deck 去取。
    unknown = rule(_BUNDLE, "M9.S.1")

    assert unknown.registered is False
    assert unknown.entry is None
    assert unknown.rule_id == "M9.S.1"
    assert (unknown.bundle_sha256, unknown.version) == ("d" * 64, "asap7-block-v1")

    # 原绑定不变：规则包不能就地改，也不随传入的字典事后变化，查询仍指向原来那一份。
    swapped = RuleEntry("V1.EN.1: swapped in place", "nm")
    with pytest.raises(TypeError):
        _BUNDLE.entries["V1.EN.1"] = swapped  # type: ignore[index]
    source = {"M1.S.1": _TARGET}
    detached = RuleBundle("c" * 64, "asap7-block-v3", source)
    source["M9.S.1"] = RuleEntry("M9.S.1: added afterwards", "DBU")
    assert "M9.S.1" not in detached.entries
    assert rule(_BUNDLE, "M1.S.1") == before

    # 规则包的身份是摘要和版本，不是路径：路径、非摘要或空白版本在绑定时就被拒。
    for bad_digest in ("/bench/testcase/asap7/block/rules.lydrc", "abc", None):
        with pytest.raises(ValueError, match="digest"):
            RuleBundle(bad_digest, "asap7-block-v1", {})  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="version"):
        replace(_BUNDLE, version=" ")

    # 查询结果只含规则正文、量纲和版本：没有原始路径，也不带任何权限。
    assert [field.name for field in fields(RuleText)] == [
        "rule_id",
        "entry",
        "bundle_sha256",
        "version",
    ]
    assert [field.name for field in fields(RuleEntry)] == ["text", "unit"]
