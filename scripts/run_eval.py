"""Run systems on a split and write results/.

python scripts/run_eval.py --split test --systems vector,graph,full
python scripts/run_eval.py --split dev --systems vector,graph --retrieval-only
"""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from nda.answer import answer_contract
from nda.config import CONFIG
from nda.data import load_split
from nda.graph_store import open_graph
from nda.metrics import paired_test, summary
from nda.models import Models
from nda.retrieve.graph import ALL_EDGES, FOLLOW, GraphRetriever
from nda.retrieve.vector import VectorRetriever

ABLATIONS = {
    "graph-no-parent": [f for f in FOLLOW if f[0] != "PARENT_OF"],
    "graph-no-excepts": [f for f in FOLLOW if f[0] != "EXCEPTS"],
    "graph-all-edges": ALL_EDGES,
}


def build_retrievers(names: list[str], graph, share_models: bool) -> dict:
    """With share_models=False the graph systems get their own model cache, so their
    measured latency includes the reranking they need (no free ride on the baseline)."""
    if not names:
        return {}
    models = Models()
    if share_models:
        models.load_scores()
    vector = VectorRetriever(models)
    seeds = vector if share_models or "vector" not in names else VectorRetriever(Models())
    retrievers = {"vector": vector, "full": None, "graph": GraphRetriever(seeds, graph)}
    for name, follow in ABLATIONS.items():
        retrievers[name] = GraphRetriever(seeds, graph, follow=follow, name=name)
    return {name: retrievers[name] for name in names}


def retriever_models(retriever) -> Models:
    return retriever.models if isinstance(retriever, VectorRetriever) else retriever.vector.models


def load_rows(name: str, split: str) -> list[dict]:
    path = CONFIG.results_dir / f"{name}_{split}.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def retrieval_rows(contract, questions, retriever) -> list[dict]:
    """Context only, no LLM: enough to measure evidence recall for free."""
    rows = []
    for q in questions:
        hits = retriever.retrieve(contract, q)
        rows.append(
            {
                "contract": contract.id,
                "item": q.key,
                "gold": q.label,
                "gold_evidence": q.evidence,
                "context": [h.span_id for h in hits],
            }
        )
    return rows


def write_report(split: str, results: dict[str, list[dict]], retrieval_only: bool) -> str:
    lines = [f"# Results: ContractNLI {split} split\n"]
    contracts = {r["contract"] for rows in results.values() for r in rows}
    lines.append(f"Contracts: {len(contracts)} (the first {len(contracts)} of the split, in file order).\n")
    if retrieval_only:
        from nda.metrics import evidence_recall, full_coverage

        lines.append("| system | evidence recall | all evidence in context |\n|---|---|---|")
        for name, rows in results.items():
            lines.append(f"| {name} | {evidence_recall(rows):.3f} | {full_coverage(rows):.3f} |")
        return "\n".join(lines) + "\n"

    lines.append(
        "| system | questions | accuracy | F1 contradiction | F1 entailment | F1 not-mentioned "
        "| evidence recall | tokens in / q | cost / q (paid-tier equiv.) | retrieval p50 ms "
        "| latency p50 s | latency p95 s |"
    )
    lines.append("|" + "---|" * 12)
    for name, rows in results.items():
        s = summary(rows)
        lines.append(
            f"| {name} | {s['questions']} | {s['accuracy']:.3f} | {s['f1_contradiction']:.3f} "
            f"| {s['f1_entailment']:.3f} | {s['f1_notmentioned']:.3f} | {s['evidence_recall']:.3f} "
            f"| {s['tokens_in']:.0f} | ${s['cost_usd']:.6f} | {s['retrieval_ms_p50']:.0f} "
            f"| {s['latency_s_p50']:.2f} | {s['latency_s_p95']:.2f} |"
        )
    if "vector" in results:
        lines.append("\n## Paired comparison against vector RAG (same questions)\n")
        lines.append("| system | accuracy diff | 95% CI | wins / losses | McNemar p |\n|---|---|---|---|---|")
        for name, rows in results.items():
            if name != "vector":
                t = paired_test(rows, results["vector"])
                lines.append(
                    f"| {name} | {t['diff']:+.3f} | [{t['ci_low']:+.3f}, {t['ci_high']:+.3f}] "
                    f"| {t['wins']} / {t['losses']} | {t['p_value']:.4f} |"
                )
    lines.append(
        f"\nLLM: {CONFIG.llm_provider} / {CONFIG.llm_model}, temperature 0, same prompt for all systems. "
        f"Evidence budget per item: {CONFIG.budget_tokens} tokens (vector and graph)."
    )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="dev")
    parser.add_argument("--systems", default="vector,graph,full")
    parser.add_argument("--contracts", type=int, default=0, help="only the first N contracts (0 = all)")
    parser.add_argument("--retrieval-only", action="store_true")
    parser.add_argument("--report-only", action="store_true", help="skip running, rebuild the report from results/")
    parser.add_argument("--report", default="", help="systems to include in the report (default: --systems)")
    args = parser.parse_args()

    split = load_split(args.split, CONFIG.data_dir)
    by_contract = defaultdict(list)
    for q in split.questions:
        by_contract[q.contract_id].append(q)
    contract_ids = list(split.contracts)[: args.contracts or None]

    CONFIG.results_dir.mkdir(parents=True, exist_ok=True)
    results = {}
    systems = [] if args.report_only else args.systems.split(",")
    with open_graph() as graph:
        retrievers = build_retrievers(systems, graph, share_models=args.retrieval_only)
        for name, retriever in retrievers.items():
            rows = []
            for n, cid in enumerate(contract_ids, 1):
                contract, questions = split.contracts[cid], by_contract[cid]
                if args.retrieval_only:
                    rows += retrieval_rows(contract, questions, retriever)
                    if n % 10 == 0:
                        print(f"{name} [{n}/{len(contract_ids)}]", flush=True)
                else:
                    rows += answer_contract(contract, questions, retriever)
                    print(f"{name} [{n}/{len(contract_ids)}] {cid}", flush=True)
            results[name] = rows
            if args.retrieval_only and retriever is not None:
                retriever_models(retriever).save_scores()
            if not args.retrieval_only:
                out = CONFIG.results_dir / f"{name}_{args.split}.jsonl"
                out.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    if not args.retrieval_only:
        # the report always reads the saved rows, so systems can be run in separate processes
        names = (args.report or args.systems).split(",")
        results = {name: load_rows(name, args.split) for name in names}

    suffix = "_retrieval" if args.retrieval_only else ""
    report = write_report(args.split, results, args.retrieval_only)
    (CONFIG.results_dir / f"results_{args.split}{suffix}.md").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
