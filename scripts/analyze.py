"""Where does the graph help, and why does accuracy barely move? Writes results/analysis_<split>.md

python scripts/analyze.py --split test
"""

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from nda.config import CONFIG
from nda.data import load_split
from nda.extract import extract_edges
from nda.metrics import accuracy, evidence_recall, paired_test


def load(name: str, split: str) -> list[dict]:
    path = CONFIG.results_dir / f"{name}_{split}.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def structural_spans(split) -> dict[str, set[str]]:
    """Spans that sit on a list (PARENT_OF) or exception (EXCEPTS) edge, per contract."""
    result = {}
    for contract in split.contracts.values():
        edges, _, _ = extract_edges(contract.spans)
        result[contract.id] = {s for e in edges if e.type in ("PARENT_OF", "EXCEPTS") for s in (e.src, e.dst)}
    return result


def recall_gain_ci(vector: list[dict], graph: list[dict]) -> tuple[float, float, float]:
    """Bootstrap CI for the difference in gold-sentence recall (graph minus vector)."""
    graph_by_key = {(r["contract"], r["item"]): r for r in graph}
    diffs = []
    for v in vector:
        g = graph_by_key[(v["contract"], v["item"])]
        diffs += [(e in g["context"]) - (e in v["context"]) for e in v["gold_evidence"]]
    rng = random.Random(0)
    boot = sorted(sum(rng.choice(diffs) for _ in diffs) / len(diffs) for _ in range(1000))
    return sum(diffs) / len(diffs), boot[25], boot[975]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="test")
    args = parser.parse_args()

    split = load_split(args.split, CONFIG.data_dir)
    rows = {name: load(name, args.split) for name in ("vector", "graph", "full")}
    structural = structural_spans(split)

    groups = {
        "gold evidence on a list/exception edge": lambda r: any(
            e in structural[r["contract"]] for e in r["gold_evidence"]
        ),
        "other gold evidence": lambda r: (
            r["gold_evidence"] and not any(e in structural[r["contract"]] for e in r["gold_evidence"])
        ),
        "NotMentioned (no evidence)": lambda r: not r["gold_evidence"],
    }

    out = [f"# Analysis: ContractNLI {args.split}\n", "## By question type\n"]
    out.append(
        "| group | questions | evidence recall vector | evidence recall graph | accuracy vector "
        "| accuracy graph | accuracy full | graph vs vector (95% CI) |"
    )
    out.append("|---|---|---|---|---|---|---|---|")
    for name, keep in groups.items():
        v, g, f = ([r for r in rows[s] if keep(r)] for s in ("vector", "graph", "full"))
        t = paired_test(g, v)
        out.append(
            f"| {name} | {len(v)} | {evidence_recall(v):.3f} | {evidence_recall(g):.3f} | {accuracy(v):.3f} "
            f"| {accuracy(g):.3f} | {accuracy(f):.3f} | {t['diff']:+.3f} [{t['ci_low']:+.3f}, {t['ci_high']:+.3f}] |"
        )

    gain, low, high = recall_gain_ci(rows["vector"], rows["graph"])
    out.append(f"\nGold-sentence recall, graph minus vector: {gain:+.3f} (95% CI {low:+.3f} to {high:+.3f}).\n")

    wrong = [r for r in rows["vector"] if r["pred"] != r["gold"]]
    missing = [r for r in wrong if r["gold_evidence"] and not set(r["gold_evidence"]) & set(r["context"])]
    out.append("## Why vector RAG is wrong\n")
    no_evidence = [r for r in wrong if not r["gold_evidence"]]
    out.append(
        f"- {len(wrong)} wrong answers. Only {len(missing)} had none of the gold evidence in context "
        f"(a pure retrieval miss). {len(no_evidence)} are NotMentioned questions (nothing to retrieve), and "
        f"{len(wrong) - len(missing) - len(no_evidence)} had gold evidence in context and were still answered wrong."
    )
    for (gold, pred), n in Counter((r["gold"], r["pred"]) for r in wrong).most_common(4):
        out.append(f"- gold {gold}, answered {pred}: {n}")

    report = "\n".join(out) + "\n"
    (CONFIG.results_dir / f"analysis_{args.split}.md").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
