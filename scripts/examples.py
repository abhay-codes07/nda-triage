"""Print questions where the graph found gold evidence that vector RAG missed,
and the graph answer was right while the vector answer was wrong.

    python scripts/examples.py --split test --n 5
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from nda.config import CONFIG
from nda.data import load_split


def load(name: str, split: str) -> dict:
    path = CONFIG.results_dir / f"{name}_{split}.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    return {(r["contract"], r["item"]): r for r in rows}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="test")
    parser.add_argument("--n", type=int, default=5)
    args = parser.parse_args()

    split = load_split(args.split, CONFIG.data_dir)
    vector, graph = load("vector", args.split), load("graph", args.split)

    shown = 0
    for key, g in graph.items():
        v = vector.get(key)
        if not v or g["pred"] != g["gold"] or v["pred"] == v["gold"]:
            continue
        found = [s for s in g["gold_evidence"] if s in g["paths"] and s not in v["context"]]
        if not found:
            continue
        contract = split.contracts[key[0]]
        print(f"\n## {key[0]} / {key[1]}: {split.checklist[key[1]]}")
        print(f"gold: {g['gold']} | vector RAG: {v['pred']} | graph: {g['pred']}")
        for span_id in found:
            print(f"  path: {' / '.join(g['paths'][span_id])}")
            print(f"  found by graph: {contract.span(span_id).text[:300]}")
        shown += 1
        if shown == args.n:
            break


if __name__ == "__main__":
    main()
