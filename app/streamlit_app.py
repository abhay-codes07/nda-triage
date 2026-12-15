"""NDA Triage demo: review one NDA against the 17-point checklist, with evidence and graph paths.

streamlit run app/streamlit_app.py
"""

import json
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from nda.answer import answer_contract
from nda.config import CONFIG
from nda.data import load_split
from nda.graph_store import open_graph
from nda.models import Models
from nda.retrieve.graph import GraphRetriever
from nda.retrieve.vector import VectorRetriever

COLORS = {"Entailment": "🟢 Yes", "Contradiction": "🔴 Conflicts", "NotMentioned": "⚪ Not mentioned"}


@st.cache_resource
def load():
    split = load_split("test", CONFIG.data_dir)
    graph = open_graph()
    graph.__enter__()
    retriever = GraphRetriever(VectorRetriever(Models()), graph)
    return split, retriever


def review_page(split, retriever):
    names = {c.id: f"{c.id}  {c.name[:60]}" for c in split.contracts.values()}
    cid = st.selectbox("Contract", list(names), format_func=names.get)
    contract = split.contracts[cid]
    questions = [q for q in split.questions if q.contract_id == cid]

    if not st.button("Review this NDA", type="primary"):
        return
    with st.spinner("Retrieving from HydraDB and asking the LLM..."):
        try:
            rows = answer_contract(contract, questions, retriever)
        except Exception as error:  # usually the free-tier LLM quota
            st.error(f"The LLM call failed: {str(error)[:300]}")
            return

    gold = {q.key: q.label for q in questions}
    correct = sum(r["pred"] == gold[r["item"]] for r in rows)
    st.caption(f"Agrees with the ContractNLI gold labels on {correct}/{len(rows)} items.")

    for r, q in zip(rows, questions):
        with st.expander(f"{COLORS[r['pred']]}  ·  {q.hypothesis}"):
            st.write(f"Gold label: **{gold[q.key]}**")
            for span_id in r["context"]:
                text = contract.span(span_id).text
                mark = "**cited** · " if span_id in r["cited"] else ""
                path = r["paths"].get(span_id)
                via = f"  \n  ↳ graph path: `{' / '.join(path)}`" if path else ""
                st.markdown(f"- {mark}`{span_id}` {text}{via}")


def portfolio_page(split):
    path = CONFIG.results_dir / "graph_test.jsonl"
    if not path.exists():
        st.info("Run `make eval` first to review the whole portfolio.")
        return
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    verdicts = {}
    for r in rows:
        verdicts.setdefault(r["contract"], {})[r["item"]] = r["pred"]

    must_allow = st.multiselect("Contract must say YES to", list(split.checklist), format_func=split.checklist.get)
    must_lack = st.multiselect("...and must NOT say yes to", list(split.checklist), format_func=split.checklist.get)
    hits = [
        cid
        for cid, v in verdicts.items()
        if all(v.get(k) == "Entailment" for k in must_allow) and all(v.get(k) != "Entailment" for k in must_lack)
    ]
    st.write(f"**{len(hits)}** of {len(verdicts)} NDAs match.")
    for cid in hits[:50]:
        st.write(f"- {cid}  {split.contracts[cid].name}")


def main():
    st.set_page_config(page_title="NDA Triage", layout="wide")
    st.title("NDA Triage")
    st.write(
        "Every answer shows its sources and the graph path that found them. "
        "Graph: SelfGraph on HydraDB. Data: ContractNLI test split."
    )
    split, retriever = load()
    review, portfolio = st.tabs(["Review one NDA", "Portfolio"])
    with review:
        review_page(split, retriever)
    with portfolio:
        portfolio_page(split)


main()
