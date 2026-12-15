# Analysis: ContractNLI test

## By question type

| group | questions | evidence recall vector | evidence recall graph | accuracy vector | accuracy graph | accuracy full | graph vs vector (95% CI) |
|---|---|---|---|---|---|---|---|
| gold evidence on a list/exception edge | 399 | 0.610 | 0.684 | 0.820 | 0.820 | 0.890 | +0.000 [-0.020, +0.020] |
| other gold evidence | 447 | 0.732 | 0.704 | 0.801 | 0.801 | 0.857 | +0.000 [-0.022, +0.022] |
| NotMentioned (no evidence) | 752 | 0.000 | 0.000 | 0.750 | 0.763 | 0.750 | +0.013 [-0.003, +0.029] |

Gold-sentence recall, graph minus vector: +0.027 (95% CI +0.015 to +0.041).

## Why vector RAG is wrong

- 349 wrong answers. Only 35 had none of the gold evidence in context (a pure retrieval miss). 188 are NotMentioned questions (nothing to retrieve), and 126 had gold evidence in context and were still answered wrong.
- gold NotMentioned, answered Entailment: 149
- gold Entailment, answered NotMentioned: 63
- gold NotMentioned, answered Contradiction: 39
- gold Contradiction, answered Entailment: 38
