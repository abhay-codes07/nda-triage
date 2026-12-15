"""Scores: accuracy, per-label F1, evidence recall, latency, cost, and paired significance."""

import math
import random

import numpy as np

from nda.config import CONFIG


def f1(rows: list[dict], label: str) -> float:
    tp = sum(r["pred"] == label and r["gold"] == label for r in rows)
    fp = sum(r["pred"] == label and r["gold"] != label for r in rows)
    fn = sum(r["pred"] != label and r["gold"] == label for r in rows)
    return 2 * tp / (2 * tp + fp + fn) if tp else 0.0


def accuracy(rows: list[dict]) -> float:
    return sum(r["pred"] == r["gold"] for r in rows) / len(rows)


def evidence_recall(rows: list[dict]) -> float:
    """Share of gold evidence sentences that made it into the LLM's context."""
    gold = [(r, e) for r in rows for e in r["gold_evidence"]]
    return sum(e in r["context"] for r, e in gold) / len(gold) if gold else 0.0


def full_coverage(rows: list[dict]) -> float:
    """Share of items (with evidence) where ALL gold sentences were in context."""
    with_evidence = [r for r in rows if r["gold_evidence"]]
    return sum(set(r["gold_evidence"]) <= set(r["context"]) for r in with_evidence) / len(with_evidence)


def cost_per_question(rows: list[dict]) -> float:
    """Paid-tier list-price equivalent in USD (the free tier costs $0)."""
    tokens_in = np.mean([r["tokens_in"] for r in rows])
    tokens_out = np.mean([r["tokens_out"] for r in rows])
    return (tokens_in * CONFIG.price_in + tokens_out * CONFIG.price_out) / 1e6


def summary(rows: list[dict]) -> dict:
    latency = [r["retrieval_ms"] / 1000 + r["llm_s"] for r in rows]
    return {
        "questions": len(rows),
        "accuracy": accuracy(rows),
        "f1_contradiction": f1(rows, "Contradiction"),
        "f1_entailment": f1(rows, "Entailment"),
        "f1_notmentioned": f1(rows, "NotMentioned"),
        "evidence_recall": evidence_recall(rows),
        "full_coverage": full_coverage(rows),
        "tokens_in": float(np.mean([r["tokens_in"] for r in rows])),
        "cost_usd": cost_per_question(rows),
        "retrieval_ms_p50": float(np.median([r["retrieval_ms"] for r in rows])),
        "latency_s_p50": float(np.median(latency)),
        "latency_s_p95": float(np.percentile(latency, 95)),
    }


def paired_test(ours: list[dict], base: list[dict], rounds: int = 2000) -> dict:
    """Accuracy difference with a bootstrap 95% CI and an exact McNemar p-value."""

    def key(r):
        return r["contract"], r["item"]

    base_by_key = {key(r): r for r in base}
    pairs = [(r["pred"] == r["gold"], base_by_key[key(r)]["pred"] == r["gold"]) for r in ours if key(r) in base_by_key]

    diffs = [int(a) - int(b) for a, b in pairs]
    rng = random.Random(0)
    boot = sorted(np.mean([rng.choice(diffs) for _ in diffs]) for _ in range(rounds))

    wins = sum(a and not b for a, b in pairs)
    losses = sum(b and not a for a, b in pairs)
    n, k = wins + losses, min(wins, losses)
    p = min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2**n) if n else 1.0

    return {
        "diff": float(np.mean(diffs)),
        "ci_low": float(boot[int(0.025 * rounds)]),
        "ci_high": float(boot[int(0.975 * rounds)]),
        "wins": wins,
        "losses": losses,
        "p_value": p,
    }
