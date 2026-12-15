"""Find contract structure with plain rules: sections, list items, exceptions,
cross-references and defined terms. No LLM, so it is free and repeatable.

Everything here works on a list of Span objects and returns Edge tuples.
"""

import re
from dataclasses import dataclass

from nda.data import Span

HEADING = re.compile(r"^(?:article|section)?\s*(\d+(?:\.\d+)*)\s*[.):\-]?\s", re.I)
LIST_ITEM = re.compile(r"^\(?([a-z]|[ivx]{1,4}|\d{1,2})\)\s", re.I)
EXCEPTION = re.compile(
    r"\b(except|notwithstanding|provided,? however|provided that|unless|other than|subject to)\b", re.I
)
SECTION_REF = re.compile(r"\b(?:sections?|paragraphs?|clauses?|articles?)\s+(\d+(?:\.\d+)*)", re.I)
QUOTED_TERM = re.compile(r"[\"“]([A-Z][A-Za-z\-' ]{2,40}?)[\"”]")

TARGETS_PER_REF = 3


@dataclass(frozen=True)
class Edge:
    src: str
    type: str
    dst: str


def section_key(number: str) -> str:
    """'2.06' and '2.6.' both become '2.6'."""
    return ".".join(str(int(p)) for p in number.strip(".").split(".") if p.isdigit())


def find_sections(spans: list[Span]) -> dict[int, str]:
    """Map each span index to the section it sits in ('' before the first heading)."""
    current, result = "", {}
    for span in spans:
        match = HEADING.match(span.text)
        if match and not LIST_ITEM.match(span.text):
            current = section_key(match.group(1))
        result[span.idx] = current
    return result


def section_members(sections: dict[int, str]) -> dict[str, list[int]]:
    members: dict[str, list[int]] = {}
    for idx, key in sections.items():
        if key:
            members.setdefault(key, []).append(idx)
    return members


def find_list_items(spans: list[Span]) -> list[Edge]:
    """A sentence ending in ':' is the lead-in for the (a), (b), (i)... items after it."""
    edges, lead = [], None
    for span in spans:
        if LIST_ITEM.match(span.text) and lead is not None:
            edges.append(Edge(lead.id, "PARENT_OF", span.id))
        elif span.text.rstrip().endswith(":"):
            lead = span
        else:
            lead = None
    return edges


def _section_targets(key: str, members: dict[str, list[int]], spans: list[Span], skip: int) -> list[str]:
    """The first few real sentences of a section (headings are skipped)."""
    picked = []
    for idx in members.get(key, []):
        if idx != skip and len(spans[idx].text) > 40:
            picked.append(spans[idx].id)
        if len(picked) == TARGETS_PER_REF:
            break
    return picked


def find_references(spans: list[Span], sections: dict[int, str]) -> list[Edge]:
    """'except as set forth in Section 2.06' -> EXCEPTS; any other 'Section 5' -> REFERS_TO.
    An exception with no section number limits the sentence just before it."""
    members = section_members(sections)
    edges = []
    for span in spans:
        is_exception = bool(EXCEPTION.search(span.text))
        refs = {section_key(n) for n in SECTION_REF.findall(span.text)}
        refs.discard(sections[span.idx])

        for key in refs:
            for target in _section_targets(key, members, spans, span.idx):
                edges.append(Edge(span.id, "EXCEPTS" if is_exception else "REFERS_TO", target))

        if is_exception and not refs and span.idx > 0 and not LIST_ITEM.match(span.text):
            previous = spans[span.idx - 1]
            if len(previous.text) > 40:
                edges.append(Edge(span.id, "EXCEPTS", previous.id))
    return edges


def find_definitions(spans: list[Span]) -> dict[str, str]:
    """Defined term -> span id of its definition. Only real definitions
    ('"X" means ...') or multi-word terms, so party nicknames do not flood the graph."""
    terms = {}
    for span in spans:
        for match in QUOTED_TERM.finditer(span.text):
            term = match.group(1).strip()
            after = span.text[match.end() : match.end() + 30].lower()
            if term not in terms and ("mean" in after or "includ" in after or " " in term):
                terms[term] = span.id
    return terms


def find_term_uses(spans: list[Span], terms: dict[str, str]) -> list[Edge]:
    edges = []
    for term, def_id in terms.items():
        pattern = re.compile(rf"\b{re.escape(term)}\b")
        for span in spans:
            if span.id != def_id and pattern.search(span.text):
                edges.append(Edge(span.id, "USES_DEFINITION", def_id))
    return edges


def extract_edges(spans: list[Span]) -> tuple[list[Edge], dict[int, str], dict[str, str]]:
    """All span-to-span edges, plus the section map and defined terms (for display)."""
    sections = find_sections(spans)
    terms = find_definitions(spans)
    edges = find_list_items(spans) + find_references(spans, sections) + find_term_uses(spans, terms)
    return sorted(set(edges), key=lambda e: (e.src, e.type, e.dst)), sections, terms
