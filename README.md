# NDA Triage

**Vector search finds the sentence that looks like the question. NDA Triage also follows the contract's
structure to the sentence it depends on: the lead-in a list item belongs to, and the carve-out that limits a clause.**

A contract-review tool for NDAs, built for the HydraDB "Prove It" hackathon (legal track).
SelfGraph turns each contract into a graph stored in HydraDB: sections, list items, defined terms,
carve-outs and cross-references. Every answer shows its sources and the graph path that found them.

## The problem

Legal and procurement teams review NDAs against the same playbook again and again. May we share with consultants?
Do obligations survive termination? Must we return the information? Vector RAG retrieves the sentence that
*looks like* the question. In contracts, the deciding sentence often doesn't look like it:

- **List items.** The evidence is often "(ii) given the nature of the information... reasonably should be deemed
  confidential". Embedded alone it has no subject. Its meaning comes from the lead-in sentence above it.
- **Carve-outs.** "The Receiving Party shall not disclose..." is limited by "*Except as set forth in Section 2.06*",
  which can be pages away and shares no words with the question.
- **Definitions.** Whether verbal information is protected is decided in the definition of "Confidential
  Information", not in the clause that uses it.

## How it works

```
contract text ──► SelfGraph insert.text (custom LegalExtractor: rules, no LLM) ──► HydraDB
   (Contract)-[HAS_SPAN]->(Span)-[IN_SECTION]->(Section)      (Term)-[DEFINED_IN]->(Span)
   (Span)-[PARENT_OF | EXCEPTS | REFERS_TO | USES_DEFINITION]->(Span)

checklist item ──► same vector top-20 + cross-encoder rerank as the baseline
               ──► for the top 8 spans, follow PARENT_OF and EXCEPTS edges in HydraDB (graph.neighbors)
               ──► same 700-token budget, same prompt, same LLM ──► label + cited sentences + path
```

The baseline and the graph system search **the same contract** with the same embedder (bge-small), reranker
(MiniLM cross-encoder), evidence budget, prompt and LLM. The only difference is the graph edges.
REFERS_TO and USES_DEFINITION are stored and shown in the app, but on the dev split following them used up budget
without adding gold evidence, so retrieval does not follow them.

## Benchmark

**ContractNLI** (Koreeda & Manning, EMNLP Findings 2021, CC BY 4.0): real NDAs from SEC EDGAR and the web,
17 checklist statements per contract, gold labels (Entailment / Contradiction / NotMentioned) and gold evidence
sentences. All tuning was done on the **dev** split. The **official test split** was run once.

## Results (official test split)

**Coverage.** The free Gemini tier allows 500 requests per day, and the run used them up after 94 of the
123 test contracts. The tables below cover **the first 94 test contracts in file order: 1,598 questions**, for every
system. The retrieval ablation needs no LLM and covers all 123 contracts. `make eval CONTRACTS=0` runs
the whole split (it needs a Gemini key for the uncached contracts).

| system | accuracy | F1 contradiction | F1 entailment | F1 not-mentioned | evidence recall | tokens in / q | cost / q | latency p50 / p95 |
|---|---|---|---|---|---|---|---|---|
| vector RAG (baseline) | 0.782 | 0.562 | 0.811 | 0.799 | 0.666 | 693 | $0 (free tier); $0.000085 paid | 0.76 s / 1.44 s |
| **graph (SelfGraph + HydraDB)** | **0.788** | **0.567** | **0.818** | **0.804** | **0.693** | 696 | $0 (free tier); $0.000085 paid | 0.81 s / 1.62 s |
| full contract in prompt (reference) | 0.815 | 0.595 | 0.851 | 0.832 | 1.000 | 190 | $0 (free tier); $0.000036 paid | 0.18 s / 0.55 s |

LLM: `gemini-3.5-flash-lite`, temperature 0. Cost is the paid list-price equivalent of logged tokens.
Latency is retrieval plus the LLM call shared by the 17 items of a contract.

**What the graph wins, with statistics:**

| | graph vs vector | 95% CI | significant? |
|---|---|---|---|
| gold-sentence recall (all questions) | **+2.7 pts** | +1.5 to +4.1 | yes |
| evidence recall where gold evidence sits on a list or exception edge (399 questions) | **+7.4 pts** (0.610 → 0.684) | n/a | n/a |
| answer accuracy | +0.6 pts (45 wins / 35 losses) | −0.4 to +1.8 | no (McNemar p = 0.31) |

**Ablation (retrieval only, all 123 test contracts):**

| system | evidence recall | all gold evidence in context |
|---|---|---|
| vector RAG | 0.621 | 0.574 |
| graph | **0.650** | **0.611** |
| graph without PARENT_OF | 0.620 | 0.574 |
| graph without EXCEPTS | 0.648 | 0.612 |
| graph with all edges | 0.644 | 0.608 |

The list-structure edge (PARENT_OF) does the work. Without it, the graph is no better than vector search.
Exceptions add almost nothing on test, even though they helped on dev.

### The honest reading

- **The graph does what a vector index can't.** It retrieves list items and the lead-ins that give them meaning,
  with no textual similarity to the question. The recall gain is real and significant.
- **On this benchmark, better retrieval barely moves accuracy.** Of vector RAG's 349 wrong answers, only **35**
  were retrieval misses. 188 were NotMentioned questions (nothing to retrieve), where the LLM over-reads related
  text and answers "Entailment" (149 times). See `results/analysis_test.md`.
- **NDAs are short** (about 2,800 tokens), so putting the whole contract in the prompt is the most accurate and
  cheapest option here. Retrieval, and the graph, matter for documents and portfolios that don't fit in context:
  long MSAs, credit agreements, data rooms.

### Real examples (test split): vector RAG wrong, graph right

- **c2 / "All Confidential Information shall be expressly identified"** (gold: Contradiction). The graph followed
  `c2-s15 -PARENT_OF-> c2-s17` to "(ii) given the nature of the information... reasonably should be deemed
  confidential". Information can be confidential *without* being marked. Vector RAG said NotMentioned.
- **c50 / "shall not disclose the fact that Agreement was agreed"** (gold: Entailment). The graph followed
  `c50-s18 <-PARENT_OF- c50-s8` to the lead-in "YOU AGREE WITH US:", which turns the item into an obligation.
  Vector RAG said Contradiction.
- **c53 / "may share with employees"** (gold: Entailment). The graph followed the carve-out edge
  `c53-s49 -EXCEPTS-> c53-s48` to the clause allowing disclosure where necessary for the Purpose.

Generate more with `python scripts/examples.py --split test`.

## Rerun every number

```bash
cp .env.example .env          # optional: a free Gemini key, only needed for uncached contracts
make setup                    # python deps + HydraDB token
make eval                     # HydraDB up, data, SelfGraph ingest, all systems, analysis (first 94 test NDAs)
make ablations                # which graph edges do the work (no LLM needed)
make demo                     # Streamlit app
make test
```

LLM answers are cached in `cache/llm/`, which is committed to the repo, so a rerun makes no API calls and gives
identical numbers.
Without it, a full test run needs about 370 LLM calls (one per contract per system).
Per-question outputs, with context, citations and graph paths, are in `results/*.jsonl`.

## Repo layout

```
nda/data.py            load ContractNLI
nda/extract.py         contract structure rules (sections, lists, exceptions, references, definitions)
nda/graph_store.py     SelfGraph extractor + HydraDB store + neighbour lookups
nda/models.py          local embedder and cross-encoder (fastembed, CPU)
nda/retrieve/          vector.py (baseline), graph.py (ours), base.py (Hit, pack)
nda/prompts.py         the one prompt
nda/llm.py             Gemini / Ollama client with cache and rate limit
nda/answer.py          one LLM call per contract, 17 answers
nda/metrics.py         accuracy, F1, evidence recall, cost, latency, paired tests
scripts/               get_data.sh, ingest.py, run_eval.py, analyze.py, examples.py
app/streamlit_app.py   demo: review one NDA, or query the whole portfolio
tests/                 unit tests
```

## Who pays for this

- **In-house legal and procurement teams.** NDAs are the contract a company signs most often, and first-pass review
  against a playbook is routine work for junior lawyers and paralegals. A checklist with cited sentences turns that
  first pass into a quick check.
- **Law firms doing diligence**, which review stacks of NDAs and need portfolio answers ("which of these let the
  counterparty share with consultants and have no survival clause?"). The Portfolio tab answers this across the
  test NDAs.
- **Contract lifecycle management (CLM) vendors**, as an API behind their review screens.

Why they would trust it: every verdict cites the exact sentences and the path that found them, and the whole stack
(HydraDB, SelfGraph, local embedder and reranker) can run on-premises, so confidential contracts stay in-house.

## Limitations

- Test results cover 94 of 123 contracts (free-tier quota). Accuracy gains over vector RAG are not significant.
- The structure rules are regular expressions tuned for English contracts. Scanned PDFs need OCR first.
- To fit the free tier, one call answers all 17 items of a contract (each item with its own evidence).
  Every system uses the same batching.

## Credits

ContractNLI dataset © Hitachi / Stanford, CC BY 4.0. Built on [SelfGraph](https://github.com/hydra-db/selfgraph)
and [HydraDB](https://github.com/hydra-db/hydradb).
