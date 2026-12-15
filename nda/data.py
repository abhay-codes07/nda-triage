"""Load ContractNLI into small dataclasses."""

import json
from dataclasses import dataclass, field
from pathlib import Path

LABELS = ["Entailment", "Contradiction", "NotMentioned"]


@dataclass
class Span:
    id: str  # "c12-s5"
    idx: int
    text: str


@dataclass
class Contract:
    id: str  # "c12"
    name: str
    text: str
    spans: list[Span]

    def span(self, span_id: str) -> Span:
        return self.spans[int(span_id.rsplit("-s", 1)[1])]


@dataclass
class Question:
    contract_id: str
    key: str  # "nda-7"
    hypothesis: str
    label: str
    evidence: list[str] = field(default_factory=list)  # gold span ids


@dataclass
class Split:
    contracts: dict[str, Contract]
    questions: list[Question]
    checklist: dict[str, str]  # key -> hypothesis text


def load_split(name: str, data_dir: str | Path) -> Split:
    raw = json.loads((Path(data_dir) / f"{name}.json").read_text(encoding="utf-8"))
    checklist = {key: item["hypothesis"] for key, item in raw["labels"].items()}

    contracts, questions = {}, []
    for doc in raw["documents"]:
        cid = f"c{doc['id']}"
        spans = [
            Span(id=f"{cid}-s{i}", idx=i, text=doc["text"][start:end].strip())
            for i, (start, end) in enumerate(doc["spans"])
        ]
        contracts[cid] = Contract(id=cid, name=doc["file_name"], text=doc["text"], spans=spans)

        for key, ann in doc["annotation_sets"][0]["annotations"].items():
            questions.append(
                Question(
                    contract_id=cid,
                    key=key,
                    hypothesis=checklist[key],
                    label=ann["choice"],
                    evidence=[f"{cid}-s{i}" for i in ann["spans"]],
                )
            )
    return Split(contracts=contracts, questions=questions, checklist=checklist)
