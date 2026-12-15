"""Baseline: classic vector RAG inside one contract (embed, top-k, rerank, pack)."""

import numpy as np

from nda.config import CONFIG
from nda.data import Contract, Question
from nda.models import Models
from nda.retrieve.base import Hit, pack


class VectorRetriever:
    name = "vector"

    def __init__(self, models: Models) -> None:
        self.models = models
        self._query_cache: dict[str, np.ndarray] = {}

    def _query_vector(self, text: str) -> np.ndarray:
        if text not in self._query_cache:
            self._query_cache[text] = self.models.embed([text])[0]
        return self._query_cache[text]

    def ranked(self, contract: Contract, question: Question) -> list[Hit]:
        """Top candidates by cosine similarity, then ordered by the cross-encoder."""
        scores = self.models.span_vectors(contract) @ self._query_vector(question.hypothesis)
        best = np.argsort(-scores)[: CONFIG.candidates]
        spans = [contract.spans[i] for i in best]
        scores = self.models.rerank(question.hypothesis, [s.text for s in spans])
        hits = [Hit(s.id, s.text, r) for s, r in zip(spans, scores)]
        return sorted(hits, key=lambda h: -h.score)

    def retrieve(self, contract: Contract, question: Question) -> list[Hit]:
        return pack(self.ranked(contract, question), CONFIG.budget_tokens)
