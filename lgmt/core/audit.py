"""Back-translation fidelity audit.

``build-mgs`` records every follow-up premise/conclusion that the LLM
re-realized from its transformed FOL formula in
``followup_case.metadata["realized_items"]``.  This module replays those
items (or the bundled benchmark’s translation indices) through a judge model and asks whether the natural language still
preserves the FOL structure (reuses the FOL2NL_validate prompt).
"""
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Dict, List

from json_repair import repair_json
from loguru import logger

from lgmt.core.structure import MetamorphicGroups
from lgmt.models.base import LLMClient
from lgmt.prompts.fol2nl_validate import SYSTEM_PROMPT, get_FOL2NL_validate_prompt


def _parse_verdict(raw: str) -> bool:
    obj = json.loads(repair_json(raw.strip().strip("`")))
    label = str(obj.get("label", "")).strip().lower() if isinstance(obj, dict) else ""
    if label not in ("true", "false"):
        raise ValueError("Judge response lacks a True/False label")
    return label == "true"


def _realized_items(mg: MetamorphicGroups) -> List[Dict[str, Any]]:
    """Return the re-generated statements recorded for ``mg``'s follow-up."""
    case = mg.followup_case
    items = (case.metadata or {}).get("realized_items") or []
    recorded = [item for item in items if isinstance(item, dict)
                and item.get("fol") and item.get("nl")]
    if recorded:
        return recorded

    # Legacy benchmark: indices refer to the follow-up, not the source.
    indices = (mg.metadata or {}).get("translation_index")
    if not isinstance(indices, list):
        return []
    seen = set()
    for index in indices:
        if index == "conclusion":
            kind = "conclusion"
            fol, nl = case.conclusion_logic, case.conclusion_text
        elif type(index) is int and 0 <= index < min(
            len(case.premises_logic or []), len(case.premises_text or [])
        ):
            kind = f"premise_{index}"
            fol, nl = case.premises_logic[index], case.premises_text[index]
        else:
            logger.warning("Invalid translation index {} for {}", index, mg.metadata.get("mg_id"))
            continue
        if kind not in seen and fol and nl:
            recorded.append({"kind": kind, "fol": fol, "nl": nl})
            seen.add(kind)
    return recorded


def audit_mgs(
    mgs: List[MetamorphicGroups],
    client: LLMClient,
    model: str,
    max_workers: int = 8,
) -> List[Dict[str, Any]]:
    """Audit every re-generated follow-up text for FOL→NL faithfulness.

    Statements recorded in realized_items or legacy translation_index are
    audited: they are the ones whose natural language was written by an
    LLM and therefore may have drifted from the transformed formula.
    Groups built with ``--no-realize`` have no such items and yield no
    records.

    Args:
        mgs: metamorphic groups to audit.
        client: LLM client used as the judge.
        model: judge model name.
        max_workers: thread-pool size.

    Returns:
        One record per audited item, each with ``mg_id``, ``mr_index``,
        ``kind`` (``"premise_<i>"`` or ``"conclusion"``), ``fol``, ``nl``,
        a nullable boolean ``valid`` verdict, and ``judge_model``.
    """

    def _audit_item(mg: MetamorphicGroups) -> List[Dict[str, Any]]:
        records = []
        for item in _realized_items(mg):
            kind = item.get("kind", "")
            fol = item["fol"]
            nl = item["nl"]
            prompt = {
                "system": SYSTEM_PROMPT,
                "user": get_FOL2NL_validate_prompt(fol=fol, nl=nl),
            }
            try:
                raw = client.generate(
                    prompt, model=model, context={"task": "validate"}, max_retries=0
                )
                valid = _parse_verdict(raw or "")
            except Exception as e:
                logger.warning(f"Audit failed | {mg.metadata.get('mg_id')} | {kind}: {e}")
                valid = None
            records.append(
                {
                    "mg_id": mg.metadata.get("mg_id", ""),
                    "mr_index": mg.metadata.get("mr_index", ""),
                    "kind": kind,
                    "fol": fol,
                    "nl": nl,
                    "valid": valid,
                    "judge_model": model,
                }
            )
        return records

    results: List[Dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [executor.submit(_audit_item, mg) for mg in mgs]
        for future in as_completed(futures):
            results.extend(future.result())
    results.sort(key=lambda r: (r["mg_id"], r["kind"]))
    return results


def audit_summary(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Exclude failed judge calls from fidelity, retaining the attempted count."""
    total = len(records)
    valid = sum(r.get("valid") is True for r in records)
    failed = sum(r.get("valid") is None for r in records)
    judged = total - failed
    return {
        "total": total,
        "valid": valid,
        "failed": failed,
        "fidelity": valid / judged if judged else None,
    }
