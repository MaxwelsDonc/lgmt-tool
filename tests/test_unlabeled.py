"""Unlabeled cases contribute to consistency but cannot be scored for accuracy."""
import json

import pytest

from lgmt import webapp
from lgmt.core.builder import parse_and_normalize_cases
from lgmt.core.runner import run_inference
from lgmt.models import MockLLMClient
from lgmt.utils.io import load_inference_records
from lgmt.utils.metrics import compute_metrics, format_metrics_table
from lgmt.utils.report import _record_view, render_report_body


@pytest.mark.parametrize("label,expected", [
    (None, None), ("  ", None), ("invalid", None), (False, "False"),
    ("Unknown", "Unknown"), ("Uncertain", "Unknown"),
])
def test_input_label(label, expected):
    case = {"premises_logic": ["P(a)"], "conclusion_logic": "Q(a)", "metadata": {"label": label}}
    assert parse_and_normalize_cases(json.dumps(case))[0].metadata["label"] == expected


def test_unlabeled_end_to_end(demo_mgs_sample, tmp_path):
    assert parse_and_normalize_cases("P(a)\nQ(a)")[0].metadata["label"] is None
    mg = demo_mgs_sample[0]
    mg.source_case.metadata.pop("label", None)
    mg.metadata["mr_index"] = "MR-E1.1"
    path = str(tmp_path / "unlabeled.jsonl")
    run_inference([mg], MockLLMClient("flawed"), "mock-flawed", prompting="zero_direct",
                  result_save_path=path, max_workers=1, quiet=True)
    records = load_inference_records(path)
    assert records[0]["ground_truth"] is None
    for side in ("source_response", "followup_response"):
        assert records[0][side]["is_correct"] is None
    metrics = compute_metrics(records)
    for row in [metrics, *metrics["per_mr"], *metrics["per_category"]]:
        assert row["mvr"] == 1 and row["violation_count"] == 1
        assert row["pairs"] == 0 and row["total"] == 1
        assert all(row[k] is None for k in ("acc_static", "acc_cons", "hdr", "fur"))
    assert "N/A" in format_metrics_table(metrics)
    assert webapp._metrics_rows(metrics)[1][-4:] == ["N/A"] * 4
    assert webapp._violation_rows(records)[1][2] == "N/A"
    view = json.loads(_record_view(records, {}))[0]
    assert view["gt"] == "N/A" and view["src_ok"] is None and view["fol_ok"] is None
    html = render_report_body(records, metrics, extra_runs=[{"model": "other", "metrics": metrics}])
    assert "<td>N/A</td>" in html and "<th>Labeled</th>" in html


def test_mixed_labeled_denominators():
    def record(label, src, fol, consistent):
        return dict(ground_truth=label, is_consistent=consistent, mr_index="MR-C3",
                    source_response={"is_correct": src}, followup_response={"is_correct": fol})

    rows = [
        record(None, None, None, False),
        record("Unknown", True, False, False),
        record("False", False, False, True),
        record("True", True, True, True),
        {"is_valid": False, "is_consistent": False},
    ]
    metrics = compute_metrics(rows)
    assert metrics["failed"] == 1
    for row in [metrics, *metrics["per_mr"], *metrics["per_category"]]:
        assert (row["total"], row["pairs"], row["mvr"]) == (4, 3, 0.5)
        assert row["acc_static"] == 2 / 3
        assert row["acc_cons"] == row["hdr"] == row["fur"] == 1 / 3
