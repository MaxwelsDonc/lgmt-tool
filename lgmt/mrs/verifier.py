"""Check custom MRs on applicable examples, without claiming a general proof."""
from copy import deepcopy
from typing import Any, Dict

from nltk.sem.logic import LogicParser

from lgmt.core.structure import TestCase
from lgmt.utils.z3check import check_entailment_equivalence, entailment_label

# Each premise set has an entailed query and an independent query.
# Negating the entailed query supplies the corresponding False case.
_EXAMPLES = (
    (("all x.(P(x) -> Q(x))", "P(a)"), "Q(a)", "Q(b)"),
    (("A & B",), "A | B", "A & C"),
    (("-(A | B)",), "-A & -B", "-A & -C"),
    (("exists x.(R(x) & S(x))", "all x.(S(x) -> T(x))"),
     "exists x.(R(x) & T(x))", "all x.(R(x) -> T(x))"),
    (("A <-> B", "A"), "B", "B <-> C"),
)
STANDARD_SAMPLES = [
    (premises, query, label)
    for premises, entailed, independent in _EXAMPLES
    for query, label in ((entailed, "True"), (f"-({entailed})", "False"), (independent, "Unknown"))
]


def verify_mr_equivalence_with_z3(mr) -> Dict[str, Any]:
    """Verify ``mr`` on the standard samples; raise ValueError on any failure.

    Returns ``{"verified_count": k, "tested": n}`` where ``k`` is the number
    of applicable samples verified equivalent and ``n`` the number of
    applicable samples.
    """
    parser = LogicParser()
    verified = 0
    tested = 0
    failures = []
    for premises, conclusion, label in STANDARD_SAMPLES:
        tc = TestCase(
            premises_logic=list(premises),
            conclusion_logic=conclusion,
            premises_text=list(premises),
            conclusion_text=conclusion,
            metadata={"label": label},
        )
        try:
            applicable = mr.check_applicability(deepcopy(tc))
        except Exception as e:
            raise ValueError(
                f"check_applicability raised on sample {premises!r}: {e}"
            ) from e
        if not applicable:
            continue
        tested += 1
        try:
            follow = mr.transform(deepcopy(tc))
        except Exception as e:
            raise ValueError(f"transform raised on sample {premises!r}: {e}") from e
        # both sides must be well-formed FOL
        try:
            for f in list(follow.premises_logic) + [follow.conclusion_logic]:
                parser.parse(f)
            for f in list(tc.premises_logic) + [tc.conclusion_logic]:
                parser.parse(f)
        except Exception as e:
            raise ValueError(
                f"transform output is not parseable FOL on sample {premises!r}: {e}"
            ) from e
        verdict = check_entailment_equivalence(
            tc.premises_logic,
            tc.conclusion_logic,
            list(follow.premises_logic),
            follow.conclusion_logic,
        )
        if verdict == "equivalent":
            # Equivalent implications alone need not preserve False vs Unknown.
            actual = entailment_label(follow.premises_logic, follow.conclusion_logic)
            if actual == label:
                verified += 1
                continue
            verdict = f"expected {label}, got {actual}"
        failures.append(f"sample {premises!r} => {conclusion!r}: Z3 verdict={verdict}")
    if failures:
        raise ValueError(
            f"MR {getattr(mr, 'index', '?')} failed Z3 equivalence: " + "; ".join(failures)
        )
    return {"verified_count": verified, "tested": tested}
