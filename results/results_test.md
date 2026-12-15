# Results: ContractNLI test split

Contracts: 94 (the first 94 of the split, in file order).

| system | questions | accuracy | F1 contradiction | F1 entailment | F1 not-mentioned | evidence recall | tokens in / q | cost / q (paid-tier equiv.) | retrieval p50 ms | latency p50 s | latency p95 s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| vector | 1598 | 0.782 | 0.562 | 0.811 | 0.799 | 0.666 | 693 | $0.000085 | 533 | 0.76 | 1.44 |
| graph | 1598 | 0.788 | 0.567 | 0.818 | 0.804 | 0.693 | 696 | $0.000085 | 586 | 0.81 | 1.62 |
| full | 1598 | 0.815 | 0.595 | 0.851 | 0.832 | 1.000 | 190 | $0.000036 | 0 | 0.18 | 0.55 |

## Paired comparison against vector RAG (same questions)

| system | accuracy diff | 95% CI | wins / losses | McNemar p |
|---|---|---|---|---|
| graph | +0.006 | [-0.004, +0.018] | 45 / 35 | 0.3143 |
| full | +0.033 | [+0.017, +0.049] | 115 / 62 | 0.0001 |

LLM: gemini / gemini-3.5-flash-lite, temperature 0, same prompt for all systems. Evidence budget per item: 700 tokens (vector and graph).
