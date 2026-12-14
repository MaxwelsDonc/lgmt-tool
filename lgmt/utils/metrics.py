"""Metamorphic evaluation metrics (MVR / acc / HDR / FUR).

Formulas follow the LGMT evaluation:

- MVR (Metamorphic Violation Rate): fraction of MGs whose source and
  follow-up verdicts disagree.
- acc_static: accuracy on source cases; acc_cons: accuracy on both cases.
- HDR (Hidden Defect Rate): among judged pairs, fraction where the
  source verdict is correct and the follow-up verdict is wrong.
- FUR (False Unreported Rate): fraction of MGs where both verdicts
  are wrong yet consistent (the consistency oracle cannot flag them).
"""
from typing import Any, Dict, List, Optional

from lgmt.utils.labels import canonical_label, ground_truth_label


def _flag(record: Dict[str, Any], side: str) -> Optional[bool]:
    response = record.get(f"{side}_response")
    if not isinstance(response, dict):
        return None
    flag = response.get("is_correct")
    return flag if flag is True or flag is False else None


def _is_consistent(record: Dict[str, Any]) -> Optional[bool]:
    value = record.get("is_consistent")
    return value if value is True or value is False else None


def _mr_category(mr_index: str) -> str:
    # "MR-E1.5" -> "E", "MR-P1" -> "P"
    parts = str(mr_index).split("-")
    if len(parts) >= 2 and parts[1]:
        return parts[1][0].upper()
    return "?"


def compute_metrics(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute overall metrics plus per-MR and per-category breakdowns.

    Records flagged with ``is_valid: False`` (e.g. responses whose parsing
    exhausted all retries) are excluded from every denominator and counted
    under ``failed``.
    """
    def empty_bucket():
        return dict(total=0, pairs=0, violations=0, src_correct=0, both_correct=0,
                    hdr_count=0, fur_count=0)

    overall = empty_bucket()
    per_mr = {}
    per_category = {}
    for record in records:
        consistent = _is_consistent(record)
        if not record.get("is_valid", True) or record.get("error") or consistent is None:
            continue
        mr = str(record.get("mr_index", ""))
        src = _flag(record, "source")
        fol = _flag(record, "followup")
        labeled = (ground_truth_label(record.get("ground_truth")) is not None
                   and src is not None and fol is not None)
        for bucket in (overall, per_mr.setdefault(mr, empty_bucket()),
                       per_category.setdefault(_mr_category(mr), empty_bucket())):
            bucket["total"] += 1
            bucket["violations"] += int(not consistent)
            if labeled:
                bucket["pairs"] += 1
                bucket["src_correct"] += int(src)
                bucket["both_correct"] += int(src and fol)
                bucket["hdr_count"] += int(src and not fol)
                bucket["fur_count"] += int(not src and not fol and consistent)

    def finalize(bucket):
        total, pairs = bucket["total"], bucket["pairs"]

        def labeled_rate(key):
            if pairs:
                return bucket[key] / pairs
            # Preserve the empty-run API for callers handling all-failed runs.
            return None if total else 0.0

        return {
            "total": total,
            "pairs": pairs,
            "violation_count": bucket["violations"],
            "mvr": bucket["violations"] / total if total else 0.0,
            "acc_static": labeled_rate("src_correct"),
            "acc_cons": labeled_rate("both_correct"),
            "hdr": labeled_rate("hdr_count"),
            "fur": labeled_rate("fur_count"),
        }

    return {
        **finalize(overall),
        "failed": len(records) - overall["total"],
        "hdr_count": overall["hdr_count"],
        "fur_count": overall["fur_count"],
        "per_mr": [dict(key=k, **finalize(b)) for k, b in sorted(per_mr.items())],
        "per_category": [dict(key=k, **finalize(b)) for k, b in sorted(per_category.items())],
    }


def format_percent(value: Optional[float], digits: int = 2) -> str:
    return "N/A" if value is None else f"{value * 100:.{digits}f}%"


def format_metrics_table(metrics: Dict[str, Any]) -> str:
    """Render valid and labeled denominators alongside the metrics."""
    header = (
        f"{'Scope':<12} {'Total':>6} {'Labeled':>7} {'MVR ↓':>9} {'Acc_src':>9} "
        f"{'Acc_cons':>9} {'HDR':>8} {'FUR':>8}"
    )
    sep = "─" * len(header)

    def row(label, m):
        return (
            f"{label:<12} {m['total']:>6} {m['pairs']:>7} {format_percent(m['mvr']):>9} "
            f"{format_percent(m['acc_static']):>9} {format_percent(m['acc_cons']):>9} "
            f"{format_percent(m['hdr']):>8} {format_percent(m['fur']):>8}"
        )

    lines = [sep, header, sep, row("ALL", metrics)]
    if metrics.get("per_category"):
        lines.append(sep)
        lines.extend(row(f"Cat {r['key']}", r) for r in metrics["per_category"])
    return "\n".join([*lines, sep])


__all__ = ["compute_metrics", "format_metrics_table", "format_percent", "canonical_label"]
