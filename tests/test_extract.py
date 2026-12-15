from nda.data import Span
from nda.extract import extract_edges, find_sections, section_key


def spans(*texts):
    return [Span(id=f"c1-s{i}", idx=i, text=t) for i, t in enumerate(texts)]


CONTRACT = spans(
    '1. "Confidential Information" means all information disclosed by the Disclosing Party.',
    "2. Disclosure",
    "Except as set forth in Section 3, the Receiving Party shall not disclose Confidential Information.",
    "The Receiving Party may disclose Confidential Information to:",
    "(a) its employees who need to know; and",
    "(b) its attorneys and accountants.",
    "3. Required Disclosure",
    "The Receiving Party may disclose Confidential Information if required by law, after notifying the other party.",
)


def test_section_key_normalises_numbers():
    assert section_key("2.06") == "2.6"
    assert section_key("3.") == "3"


def test_sections_follow_headings():
    sections = find_sections(CONTRACT)
    assert sections[2] == "2"
    assert sections[7] == "3"


def test_edges():
    edges, _, terms = extract_edges(CONTRACT)
    found = {(e.src, e.type, e.dst) for e in edges}
    assert ("c1-s3", "PARENT_OF", "c1-s4") in found
    assert ("c1-s3", "PARENT_OF", "c1-s5") in found
    assert ("c1-s2", "EXCEPTS", "c1-s7") in found
    assert terms == {"Confidential Information": "c1-s0"}
    assert ("c1-s2", "USES_DEFINITION", "c1-s0") in found
