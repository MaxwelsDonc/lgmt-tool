"""Fidelity-audit wiring: realization must record what `lgmt audit` checks."""
from lgmt.core.audit import audit_mgs, audit_summary
from lgmt.core.builder import build_metamorphic_groups, make_realize_fn
from lgmt.core.structure import TestCase
from lgmt.models.mock import MockLLMClient


def _source_case() -> TestCase:
    return TestCase(
        premises_logic=[
            "all x. (Patient(x) -> Recover(x))",
            "Patient(alice)",
        ],
        conclusion_logic="Recover(alice)",
        premises_text=[
            "Every patient who takes the medication recovers within a week.",
            "Alice takes the medication.",
        ],
        conclusion_text="Alice recovers within a week.",
        metadata={"label": "True"},
    )


def _build(client: MockLLMClient):
    return build_metamorphic_groups(
        [_source_case()],
        max_per_case=20,
        realize_fn=make_realize_fn(client, "mock-consistent"),
    )


def test_realization_records_audit_items():
    mgs = _build(MockLLMClient("consistent"))

    realized = [
        item
        for mg in mgs
        for item in (mg.followup_case.metadata.get("realized_items") or [])
    ]

    assert realized, "realization should record at least one re-generated statement"
    for item in realized:
        assert item["kind"].startswith(("premise_", "conclusion"))
        assert item["fol"] and item["nl"]


def test_realization_does_not_touch_source_metadata():
    case = _source_case()
    build_metamorphic_groups(
        [case],
        max_per_case=20,
        realize_fn=make_realize_fn(MockLLMClient("consistent"), "mock-consistent"),
    )

    assert "realized_items" not in case.metadata


def test_audit_checks_recorded_items():
    client = MockLLMClient("consistent")
    mgs = _build(client)

    records = audit_mgs(mgs, client, "mock-consistent", max_workers=2)
    summary = audit_summary(records)

    assert records, "audit should have items to check"
    assert summary["total"] == len(records)
    assert summary["valid"] == summary["total"]
    assert summary["fidelity"] == 1.0
    assert records[0]["judge_model"] == "mock-consistent"
    assert {"mg_id", "mr_index", "kind", "fol", "nl", "valid"} <= set(records[0])


def test_audit_skips_groups_without_realized_items():
    client = MockLLMClient("consistent")
    mgs = build_metamorphic_groups(
        [_source_case()],
        max_per_case=20,
        realize_fn=None,
    )

    summary = audit_summary(audit_mgs(mgs, client, "mock-consistent"))

    assert summary == {"total": 0, "valid": 0, "failed": 0, "fidelity": None}


def test_legacy_benchmark_includes_mr_c3_and_premises():
    from pathlib import Path
    from lgmt.utils.io import load_metamorphic_groups

    path = Path(__file__).resolve().parents[1] / "data/metamorphic_group/processed_mgs_core/processed_mgs_3091.jsonl"
    groups = {g.metadata["mg_id"]: g for g in load_metamorphic_groups(str(path))}
    examples = [groups["mg_1"], groups["mg_1537"]]
    results = audit_mgs(examples, MockLLMClient("consistent"), "mock")
    assert [r["kind"] for r in results] == ["premise_0", "premise_1", "conclusion"]
    assert results[0]["nl"] == examples[0].followup_case.premises_text[0]
    assert results[-1]["fol"] == examples[1].followup_case.conclusion_logic
    assert results[-1]["nl"] == examples[1].followup_case.conclusion_text


def test_audit_metadata_precedence_and_duplicate_indices(demo_mgs_sample):
    from lgmt.core.audit import _realized_items

    mg = demo_mgs_sample[0]
    mg.metadata["translation_index"] = [0, 0, -1, False, 999, "conclusion", "conclusion"]
    mg.followup_case.metadata = {}
    assert [r["kind"] for r in _realized_items(mg)] == ["premise_0", "conclusion"]
    modern = [{"kind": "conclusion", "fol": "A", "nl": "alpha"}]
    mg.followup_case.metadata["realized_items"] = modern
    assert _realized_items(mg) == modern


def test_judge_failures_are_excluded_from_fidelity(demo_mgs_sample):
    class Judge:
        def generate(self, prompt, **kwargs):
            return next(replies)

    replies = iter(['{"label":"True"}', '{"label":"False"}', '{}', ''])
    mg = demo_mgs_sample[0]
    mg.followup_case.metadata["realized_items"] = [
        {"kind": f"premise_{i}", "fol": "A", "nl": "alpha"} for i in range(4)
    ]
    records = audit_mgs([mg], Judge(), "judge")
    assert [r["valid"] for r in records] == [True, False, None, None]
    assert audit_summary(records) == {"total": 4, "valid": 1, "failed": 2, "fidelity": 0.5}
    assert audit_summary(records[2:])["fidelity"] is None
