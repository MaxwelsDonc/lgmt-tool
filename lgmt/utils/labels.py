"""Label canonicalization shared by inference, metrics, and reporting.

The paper and the tool use "Unknown" for the undetermined verdict; older
inference prompts and result files may carry the legacy "Uncertain" tag.
Both spellings are accepted and normalized to "Unknown".
"""

_VALID_LABELS = ("True", "False", "Unknown")
_LEGACY_ALIASES = {"Uncertain": "Unknown"}


def ground_truth_label(label) -> str | None:
    """Keep absent or unrecognized ground truth separate from logical Unknown."""
    if label is None:
        return None
    text = str(label).strip().capitalize()
    text = _LEGACY_ALIASES.get(text, text)
    return text if text in _VALID_LABELS else None


def canonical_label(label) -> str:
    """Canonicalize a prediction, retaining the legacy Unknown fallback."""
    return ground_truth_label(label) or "Unknown"
