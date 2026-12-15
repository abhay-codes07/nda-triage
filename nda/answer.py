"""Answer all checklist items of one contract with one LLM call."""

import json
import re
import time

from nda.data import LABELS, Contract, Question
from nda.llm import ask_llm
from nda.prompts import full_contract_prompt, per_item_prompt


def parse_answers(text: str) -> dict[str, dict]:
    """LLM JSON -> {item key: {"label", "evidence"}}. Unknown labels become NotMentioned."""
    match = re.search(r"\[.*\]", text, re.S)
    try:
        rows = json.loads(match.group(0) if match else text)
    except json.JSONDecodeError:
        return {}
    answers = {}
    for row in rows if isinstance(rows, list) else []:
        if not isinstance(row, dict) or "item" not in row:
            continue
        label = row.get("label", "NotMentioned")
        answers[row["item"]] = {
            "label": label if label in LABELS else "NotMentioned",
            "evidence": [str(e) for e in row.get("evidence", [])],
        }
    return answers


def answer_contract(contract: Contract, questions: list[Question], retriever) -> list[dict]:
    """Retrieve per item, ask once, return one result row per question."""
    retrieved, retrieval_ms = {}, {}
    for q in questions:
        start = time.perf_counter()
        retrieved[q.key] = retriever.retrieve(contract, q) if retriever else []
        retrieval_ms[q.key] = (time.perf_counter() - start) * 1000

    if retriever is None:
        prompt = full_contract_prompt(contract, [(q.key, q.hypothesis) for q in questions])
    else:
        prompt = per_item_prompt([(q.key, q.hypothesis, retrieved[q.key]) for q in questions])

    reply = ask_llm(prompt)
    answers = parse_answers(reply.text)
    n = len(questions)

    rows = []
    for q in questions:
        got = answers.get(q.key, {"label": "NotMentioned", "evidence": []})
        hits = retrieved[q.key]
        rows.append(
            {
                "contract": contract.id,
                "item": q.key,
                "gold": q.label,
                "pred": got["label"],
                "gold_evidence": q.evidence,
                "cited": got["evidence"],
                "context": [h.span_id for h in hits] if retriever else [s.id for s in contract.spans],
                "paths": {h.span_id: h.path for h in hits if h.path},
                "retrieval_ms": retrieval_ms[q.key],
                "llm_s": reply.seconds / n,
                "tokens_in": reply.tokens_in / n,
                "tokens_out": reply.tokens_out / n,
                "cached": reply.cached,
            }
        )
    return rows
