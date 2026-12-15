"""Local embedding and reranking models (free, CPU). Shared by every retriever."""

import pickle

import numpy as np
from fastembed import TextEmbedding
from fastembed.rerank.cross_encoder import TextCrossEncoder

from nda.config import CONFIG
from nda.data import Contract


class Models:
    def __init__(self) -> None:
        self.embedder = TextEmbedding(CONFIG.embed_model)
        self.reranker = TextCrossEncoder(CONFIG.rerank_model)
        self._span_vectors: dict[str, np.ndarray] = {}
        self._scores: dict[tuple[str, str], float] = {}
        self._scores_file = CONFIG.cache_dir / "rerank_scores.pkl"

    def load_scores(self) -> None:
        """Reuse cross-encoder scores from earlier runs (only for speed; scores are deterministic)."""
        if self._scores_file.exists():
            self._scores.update(pickle.loads(self._scores_file.read_bytes()))

    def save_scores(self) -> None:
        self._scores_file.parent.mkdir(parents=True, exist_ok=True)
        self._scores_file.write_bytes(pickle.dumps(self._scores))

    def embed(self, texts: list[str]) -> np.ndarray:
        vectors = np.array(list(self.embedder.embed(texts)))
        return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)

    def span_vectors(self, contract: Contract) -> np.ndarray:
        """Embeddings of a contract's spans, cached on disk so reruns are fast."""
        if contract.id not in self._span_vectors:
            path = CONFIG.cache_dir / "embeddings" / f"{contract.id}.npy"
            if path.exists():
                vectors = np.load(path)
            else:
                vectors = self.embed([s.text for s in contract.spans])
                path.parent.mkdir(parents=True, exist_ok=True)
                np.save(path, vectors)
            self._span_vectors[contract.id] = vectors
        return self._span_vectors[contract.id]

    def rerank(self, query: str, texts: list[str]) -> list[float]:
        """Cross-encoder scores, remembered per (query, text) so systems share the work."""
        todo = [t for t in dict.fromkeys(texts) if (query, t) not in self._scores]
        if todo:
            for text, score in zip(todo, self.reranker.rerank(query, todo)):
                self._scores[(query, text)] = float(score)
        return [self._scores[(query, t)] for t in texts]
