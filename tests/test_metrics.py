from nda.answer import parse_answers
from nda.metrics import accuracy, evidence_recall, f1, paired_test
from nda.retrieve.base import Hit, pack


def row(item, gold, pred, gold_ev=(), context=()):
    return {
        "contract": "c1",
        "item": item,
        "gold": gold,
        "pred": pred,
        "gold_evidence": list(gold_ev),
        "context": list(context),
    }


def test_accuracy_and_f1():
    rows = [row("a", "Entailment", "Entailment"), row("b", "Contradiction", "Entailment")]
    assert accuracy(rows) == 0.5
    assert f1(rows, "Contradiction") == 0.0
    assert round(f1(rows, "Entailment"), 3) == 0.667


def test_evidence_recall():
    rows = [row("a", "Entailment", "Entailment", ["s1", "s2"], ["s1"])]
    assert evidence_recall(rows) == 0.5


def test_paired_test_counts_wins():
    ours = [row("a", "Entailment", "Entailment"), row("b", "NotMentioned", "NotMentioned")]
    base = [row("a", "Entailment", "Contradiction"), row("b", "NotMentioned", "NotMentioned")]
    t = paired_test(ours, base, rounds=50)
    assert (t["wins"], t["losses"]) == (1, 0)


def test_pack_respects_budget():
    hits = [Hit("s1", "x" * 400, 1), Hit("s2", "x" * 400, 1), Hit("s3", "x" * 40, 1)]
    assert [h.span_id for h in pack(hits, 120)] == ["s1", "s3"]


def test_parse_answers_handles_bad_labels():
    text = '[{"item": "nda-1", "label": "Yes", "evidence": []}, {"item": "nda-2", "label": "Entailment"}]'
    answers = parse_answers(text)
    assert answers["nda-1"]["label"] == "NotMentioned"
    assert answers["nda-2"]["label"] == "Entailment"
