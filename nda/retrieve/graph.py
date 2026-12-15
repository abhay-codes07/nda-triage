"""Ours: start from the same ranked spans as the baseline, then follow contract
structure stored in HydraDB to pull in what similarity search misses:

    item  <-PARENT_OF-  lead-in sentence   ("may disclose to:" gives "(b) consultants" its meaning)
    span  -EXCEPTS->    carve-out target   ("except as set forth in Section 2.06")
    span  <-EXCEPTS-    the exception that limits this span
    span  -REFERS_TO->  referenced section
    span  -USES_DEFINITION-> definition of a defined term

The evidence budget is the same as the baseline's.
"""

from nda.config import CONFIG
from nda.data import Contract, Question
from nda.graph_store import span_neighbors
from nda.retrieve.base import Hit, pack
from nda.retrieve.vector import VectorRetriever

# (edge type, direction) pairs we follow, in priority order. Tuned on the dev split:
# REFERS_TO and USES_DEFINITION are stored in the graph (and shown in the app) but following
# them used up the evidence budget without adding gold evidence, so they are off by default.
FOLLOW = [
    ("PARENT_OF", "in"),
    ("EXCEPTS", "in"),
    ("EXCEPTS", "out"),
    ("PARENT_OF", "out"),
]
ALL_EDGES = FOLLOW + [("REFERS_TO", "out"), ("USES_DEFINITION", "out")]


class GraphRetriever:
    def __init__(self, vector: VectorRetriever, graph, follow=FOLLOW, name: str = "graph") -> None:
        self.vector = vector
        self.graph = graph
        self.follow = follow
        self.name = name
        self._links: dict[str, list[tuple[str, str, str]]] = {}

    def _neighbors(self, span_id: str) -> list[tuple[str, str, str]]:
        if span_id not in self._links:
            self._links[span_id] = span_neighbors(self.graph, span_id)
        return self._links[span_id]

    def _expand(self, contract: Contract, question: Question, seed: Hit, seen: set[str]) -> list[Hit]:
        """Best structural neighbours of one seed, ranked by the same cross-encoder."""
        options = []
        for edge_type, direction, other in self._neighbors(seed.span_id):
            if (edge_type, direction) in self.follow and other not in seen:
                arrow = f"-{edge_type}->" if direction == "out" else f"<-{edge_type}-"
                options.append(Hit(other, contract.span(other).text, 0.0, [f"{seed.span_id} {arrow} {other}"]))
        if not options:
            return []
        scores = self.vector.models.rerank(question.hypothesis, [h.text for h in options])
        for hit, score in zip(options, scores):
            hit.score = score
        options.sort(key=lambda h: -h.score)
        return options[: CONFIG.graph_neighbors]

    def retrieve(self, contract: Contract, question: Question) -> list[Hit]:
        ranked = self.vector.ranked(contract, question)
        ordered, seen = [], set()
        for i, seed in enumerate(ranked):
            if seed.span_id in seen:
                continue
            ordered.append(seed)
            seen.add(seed.span_id)
            if i < CONFIG.graph_seeds:
                for extra in self._expand(contract, question, seed, seen):
                    ordered.append(extra)
                    seen.add(extra.span_id)
        return pack(ordered, CONFIG.budget_tokens)
