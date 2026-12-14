Extending LGMT with a custom MR
===============================

Inspect all currently registered MRs at any time:

.. code-block:: bash

    lgmt list-mrs

Implementing a relation
-----------------------

Subclass :class:`~lgmt.core.structure.MetamorphicRelation` and implement
four methods:

.. code-block:: python

    from lgmt.core.structure import MetamorphicRelation, TestCase

    class MyMR(MetamorphicRelation):
        def __init__(self):
            self.index = "MR-X1"          # unique id, shown in reports
            self.name = "My Relation"     # human-readable name

        def check_applicability_logic(self, fol: str) -> bool:
            ...                            # can a single FOL formula use this MR?

        def source_templates(self) -> list[str]:
            return []                      # minimal applicable patterns ([] = universal)

        def check_applicability(self, tc: TestCase) -> bool:
            ...                            # can this test case use this MR?

        def transform(self, tc: TestCase) -> TestCase:
            ...                            # the follow-up case: (Γ, q) => (Γ', q')

By default :func:`~lgmt.mrs.verifier.verify_mr_equivalence_with_z3`
checks applicable examples from a set of 15 FOL cases spanning True, False
and Unknown. Registration requires at least one applicable case. Z3 must
establish implication equivalence and preservation of the three-valued
verdict on each applicable example. This check does not establish
correctness for arbitrary inputs.

Three ways to register
----------------------

1. **Web Studio drawer** — in Workflow 3 click ``➕ Register Custom MR``,
   edit the pre-filled template, and press ``Verify with Z3 & Register``.
   A green bar confirms ``Z3 checks passed (15/15 applicable examples)`` and the MR
   joins the category row. *(Executes Python locally — only paste code
   you trust.)*
2. **CLI file loading** — save the class in a ``.py`` file and pass it to
   any MR-consuming command:

   .. code-block:: bash

       lgmt list-mrs --mr-file examples/custom_mr_example.py
       lgmt build-mgs --input my_cases.jsonl --output my_mgs.jsonl \
                      --mr-file my_mr.py --mr MR-X1 --no-realize

   `examples/custom_mr_example.py
   <https://github.com/MaxwelsDonc/lgmt-tool/blob/main/examples/custom_mr_example.py>`_
   is the runnable reference implementation.
3. **Package drop-in** — save the class in any module under ``lgmt/mrs/``;
   it is discovered and registered automatically on the next import.

Python API
----------

The same machinery is available programmatically
(:mod:`lgmt.mrs`):

- :func:`~lgmt.mrs.load_mr_from_source` — load and register every
  ``MetamorphicRelation`` subclass defined in a source string;
- :func:`~lgmt.mrs.register_mr_class` — validate and register one class;
- :func:`~lgmt.mrs.get_mr` — resolve an MR by class name, index, or fuzzy
  key.

The 20 built-in MRs (see :doc:`/mr-catalog`) use this exact API, and
their equivalence preservation is guarded by Z3-backed tests.
