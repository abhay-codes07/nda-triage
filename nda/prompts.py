"""The one prompt every system uses. Only the evidence changes."""

INSTRUCTIONS = """You are a lawyer reviewing a non-disclosure agreement (NDA) against a checklist.

For each checklist item, read the statement and decide what the contract says about it,
using only the contract text given for that item:
- Entailment: the contract supports the statement.
- Contradiction: the contract says the opposite of the statement (for example, it forbids what
  the statement allows, or allows what the statement forbids).
- NotMentioned: the contract does not address the statement.

Watch for exceptions ("except", "notwithstanding", "subject to") and list items that complete
the sentence introducing them.

Cite the ids of the sentences that support your label (an empty list for NotMentioned).

Answer with JSON only, one object per item, in this form:
[{"item": "nda-1", "label": "Entailment", "evidence": ["c10-s5"]}]
"""


def evidence_block(hits) -> str:
    return "\n".join(f"[{h.span_id}] {h.text}" for h in hits) or "(no text found)"


def per_item_prompt(items: list[tuple[str, str, list]]) -> str:
    """items: (key, statement, hits) for every checklist item of one contract."""
    parts = [INSTRUCTIONS]
    for key, statement, hits in items:
        parts.append(f"\n### Item {key}\nStatement: {statement}\nContract text:\n{evidence_block(hits)}")
    return "\n".join(parts)


def full_contract_prompt(contract, items: list[tuple[str, str]]) -> str:
    sentences = "\n".join(f"[{s.id}] {s.text}" for s in contract.spans)
    checklist = "\n".join(f"- {key}: {statement}" for key, statement in items)
    return f"{INSTRUCTIONS}\nContract text (used for every item):\n{sentences}\n\nChecklist:\n{checklist}"
