from dataclasses import dataclass, field
from typing import Protocol

from nda.data import Contract, Question


@dataclass
class Hit:
    span_id: str
    text: str
    score: float
    path: list[str] = field(default_factory=list)  # how the graph reached this span; empty for direct hits


class Retriever(Protocol):
    name: str

    def retrieve(self, contract: Contract, question: Question) -> list[Hit]: ...


def approx_tokens(text: str) -> int:
    return max(1, len(text) // 4)


def pack(hits: list[Hit], budget: int) -> list[Hit]:
    """Keep hits in order until the token budget is used. The first hit is always kept."""
    kept, used = [], 0
    for hit in hits:
        cost = approx_tokens(hit.text)
        if kept and used + cost > budget:
            continue
        kept.append(hit)
        used += cost
    return kept
