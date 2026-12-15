# Results: ContractNLI dev split

| system | questions | accuracy | F1 contradiction | F1 entailment | F1 not-mentioned | evidence recall | tokens in / q | cost / q (paid-tier equiv.) | retrieval p50 ms | latency p50 s | latency p95 s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| full | 1037 | 0.807 | 0.584 | 0.863 | 0.790 | 1.000 | 220 | $0.000040 | 0 | 0.15 | 0.22 |

LLM: gemini / gemini-3.5-flash-lite, temperature 0, same prompt for all systems. Evidence budget per item: 350 tokens (vector and graph).
