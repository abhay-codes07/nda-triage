"""SelfGraph + HydraDB: turn each contract into a graph, and read neighbours back.

Graph shape (per contract):
    (Contract)-[HAS_SPAN]->(Span)-[IN_SECTION]->(Section)
    (Term)-[DEFINED_IN]->(Span)
    (Span)-[PARENT_OF | EXCEPTS | REFERS_TO | USES_DEFINITION]->(Span)
"""

from selfgraph import Extraction, ParsedDocument, SyncSelfGraph
from selfgraph.stores import HydraDBStore

from nda.config import CONFIG
from nda.data import Contract, Span
from nda.extract import extract_edges

SPAN_EDGES = ["PARENT_OF", "EXCEPTS", "REFERS_TO", "USES_DEFINITION"]


def span_node(span_id: str) -> str:
    return f"span:{span_id}"


def _slug(text: str) -> str:
    return "".join(ch if ch.isalnum() else "-" for ch in text.lower()).strip("-")


class LegalExtractor:
    """SelfGraph extractor: contract text (with its span list in metadata) -> entities + relations."""

    tier = "legal-rules"

    async def extract(self, document: ParsedDocument) -> Extraction:
        cid = document.metadata["contract_id"]
        spans = [Span(id=f"{cid}-s{i}", idx=i, text=t) for i, t in enumerate(document.metadata["spans"])]
        edges, sections, terms = extract_edges(spans)

        entities = [{"id": f"contract:{cid}", "type": "Contract", "name": document.metadata["name"]}]
        relations = []
        for span in spans:
            entities.append(
                {
                    "id": span_node(span.id),
                    "type": "Span",
                    "name": span.id,
                    "properties": {"text": span.text, "idx": span.idx, "contract": cid},
                }
            )
            relations.append({"from_entity": f"contract:{cid}", "type": "HAS_SPAN", "to_entity": span_node(span.id)})

        for key in sorted(set(sections.values()) - {""}):
            entities.append({"id": f"section:{cid}-{_slug(key)}", "type": "Section", "name": f"{cid} section {key}"})
        for idx, key in sections.items():
            if key:
                relations.append(
                    {
                        "from_entity": span_node(f"{cid}-s{idx}"),
                        "type": "IN_SECTION",
                        "to_entity": f"section:{cid}-{_slug(key)}",
                    }
                )

        for term, span_id in terms.items():
            entities.append({"id": f"term:{cid}-{_slug(term)}", "type": "Term", "name": term})
            relations.append(
                {"from_entity": f"term:{cid}-{_slug(term)}", "type": "DEFINED_IN", "to_entity": span_node(span_id)}
            )

        for edge in edges:
            relations.append({"from_entity": span_node(edge.src), "type": edge.type, "to_entity": span_node(edge.dst)})

        return Extraction.model_validate({"entities": entities, "relations": relations})


def open_graph() -> SyncSelfGraph:
    store = HydraDBStore(CONFIG.hydradb_uri, auth=("neo4j", CONFIG.hydradb_token))
    return SyncSelfGraph(
        store=store,
        extractor=LegalExtractor(),
        namespace=CONFIG.namespace,
        resolver="exact",
    )


def ingest_contract(graph: SyncSelfGraph, contract: Contract) -> int:
    """SelfGraph turns the contract text into the graph. Returns relations written."""
    result = graph.insert.text(
        contract.text,
        source_id=contract.id,
        metadata={"contract_id": contract.id, "name": contract.name, "spans": [s.text for s in contract.spans]},
        replace_source=True,
    )
    return len(result.relations)


def span_neighbors(graph: SyncSelfGraph, span_id: str) -> list[tuple[str, str, str]]:
    """Structural neighbours of one span as (edge type, direction, other span id)."""
    found = graph.neighbors(span_node(span_id), depth=1, direction="both", types=SPAN_EDGES, limit=50)
    me = span_node(span_id)
    links = []
    for rel in found.relations:
        if rel.from_entity == me and rel.to_entity.startswith("span:"):
            links.append((rel.type, "out", rel.to_entity.split(":", 1)[1]))
        elif rel.to_entity == me and rel.from_entity.startswith("span:"):
            links.append((rel.type, "in", rel.from_entity.split(":", 1)[1]))
    return links
