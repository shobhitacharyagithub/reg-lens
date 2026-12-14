"""Offline tests: no network, no API keys."""

from reglens.config import REGULATIONS
from reglens.evaluate import Question, matches, retrieval_metrics
from reglens.ingest import build_versions
from reglens.parse import parse_part
from reglens.search import Hit, cited_keys, fts_query, rrf

REG_Z = REGULATIONS[0]

XML = """<?xml version="1.0"?>
<DIV5 N="1026" TYPE="PART">
<HEAD>PART 1026—TRUTH IN LENDING (REGULATION Z)</HEAD>
<DIV8 N="1026.18" TYPE="SECTION" hierarchy_metadata="{&quot;path&quot;:&quot;/on/_SUBSTITUTE_DATE_/title-12/section-1026.18&quot;}">
<HEAD>§ 1026.18 Content of disclosures.</HEAD>
<P>For each transaction, the creditor shall disclose the following information as applicable:</P>
<P>(a) <I>Creditor.</I> The identity of the creditor making the disclosures.</P>
<P>(c) <I>Itemization of amount financed.</I> (1) Except as provided in paragraph (c)(2), a separate written itemization:</P>
<P>(i) The amount of any proceeds distributed directly to the consumer.</P>
<P>(ii) The amount credited to the consumer's account.</P>
<P>(2) The creditor need not comply with paragraph (c)(1) if it provides a statement.</P>
<P>(d) <I>Finance charge.</I> The finance charge, using that term.</P>
<P>(1) <I>Mortgage loans.</I> In a transaction secured by real property, the finance charge is accurate if it:</P>
<P>(i) Is understated by no more than $100; or</P>
<P>(ii) Is greater than the amount required to be disclosed.</P>
<P>(h) <I>Total of payments.</I> The total of payments.</P>
<P>(i) <I>Demand feature.</I> If the obligation has a demand feature, that fact.</P>
</DIV8>
<DIV9 N="Supplement I to Part 1026" TYPE="APPENDIX" hierarchy_metadata="{&quot;path&quot;:&quot;/on/_SUBSTITUTE_DATE_/title-12/part-1026/appendix-Supplement I to Part 1026&quot;}">
<HEAD>Supplement I to Part 1026—Official Interpretations</HEAD>
<HD2>Section 1026.18—Content of Disclosures</HD2>
<HD3>18(d) Finance Charge</HD3>
<P>1. <I>Disclosure required.</I> The creditor must disclose the finance charge as a dollar amount.</P>
<P>i. An example.</P>
<P>2. <I>Tolerance.</I> Another comment.</P>
</DIV9>
</DIV5>"""


def chunks():
    return {c.key: c for c in parse_part(XML.encode(), REG_Z, max_tokens=900)}


def test_section_chunks_follow_paragraphs():
    cs = chunks()
    assert {"1026.18", "1026.18(a)", "1026.18(c)", "1026.18(d)", "1026.18(h)", "1026.18(i)"} <= set(cs)
    assert cs["1026.18(d)"].title == "§ 1026.18(d) Finance charge"
    assert cs["1026.18(c)"].title == "§ 1026.18(c) Itemization of amount financed"


def test_paragraph_citations_track_nesting():
    cites = [b.cite for b in chunks()["1026.18(c)"].blocks]
    assert cites == ["§ 1026.18(c)(1)", "§ 1026.18(c)(1)(i)", "§ 1026.18(c)(1)(ii)", "§ 1026.18(c)(2)"]
    cites = [b.cite for b in chunks()["1026.18(d)"].blocks]
    assert cites[-1] == "§ 1026.18(d)(1)(ii)"


def test_letter_i_after_h_is_a_paragraph_not_roman():
    assert "1026.18(i)" in chunks()


def test_commentary_chunk():
    c = chunks()["1026.SuppI.18(d)"]
    assert c.kind == "comment" and c.section == "1026.18"
    assert [b.cite for b in c.blocks] == ["Comment 18(d)-1", "Comment 18(d)-1.i", "Comment 18(d)-2"]


def test_long_paragraph_is_split_at_numbered_subparagraphs():
    cs = {c.key: c for c in parse_part(XML.encode(), REG_Z, max_tokens=30)}
    assert "1026.18(d)(1)" in cs


def test_build_versions_tracks_changes():
    a = parse_part(XML.encode(), REG_Z)
    b = parse_part(XML.replace("$100", "$200").encode(), REG_Z)
    rows = build_versions([("2020-01-01", a), ("2021-01-01", a), ("2022-06-01", b)])
    d = [(r[1], r[2]) for r in rows if r[0].key == "1026.18(d)"]
    assert d == [("2020-01-01", "2022-06-01"), ("2022-06-01", None)]
    unchanged = [(r[1], r[2]) for r in rows if r[0].key == "1026.18(a)"]
    assert unchanged == [("2020-01-01", None)]


def test_cited_keys_and_fts_query():
    assert cited_keys("What does § 1026.18(d)(1) say?") == ["1026.18(d)(1)"]
    assert "1002.SuppI.9(a)" in cited_keys("Explain comment 9(a)-1 of Reg B")
    q = fts_query("What is the finance charge?")
    assert '"finance"' in q and '"the"' not in q


def test_rrf_rewards_agreement():
    s = rrf({"bm25": [1, 2, 3], "vector": [3, 1, 4]})
    assert max(s, key=s.get) == 1
    assert s[3] > s[2]


def test_gold_matching_and_metrics():
    assert matches("1026.18(d)", "1026.18(d)")
    assert matches("1026.18(d)(1)", "1026.18(d)")
    assert matches("1026.18(d)", "1026.18(d)(1)")  # whole paragraph contains the gold sub-paragraph
    assert not matches("1026.18(e)", "1026.18(d)")
    assert not matches("1026.18", "1026.18(d)")  # section intro is not the paragraph
    assert matches("1026.SuppI.18(d)-1", "1026.SuppI.18(d)")
    cs = chunks()
    hits = [Hit(i, cs[k], "2020-01-01", None) for i, k in enumerate(["1026.18(a)", "1026.18(d)"])]
    m = retrieval_metrics(hits, Question(id="x", question="", category="plain", gold=["1026.18(d)"]))
    assert m["hit@1"] == 0 and m["hit@3"] == 1 and m["mrr"] == 0.5


def test_numbering_edge_cases():
    xml = """<DIV5 N="1026" TYPE="PART">
<DIV8 N="1026.22" TYPE="SECTION"><HEAD>§ 1026.22 Determination of annual percentage rate.</HEAD>
<P>(a) <I>Accuracy.</I> (1) The rate.</P>
<P>(4) <I>Mortgage loans.</I> If the rate varies:</P>
<P>(ii)(A) The finance charge.</P>
<P>(B) For rescission.</P>
<P>(5) <I>Additional tolerance.</I> More text.</P>
</DIV8>
<DIV9 N="Supplement I to Part 1026" TYPE="APPENDIX"><HD3>3(b) Threshold</HD3>
<P>4. <I>Open-end credit.</I></P><P>i. Qualifying.</P><P>A. Initial extension.</P>
<P>1. Assume that the threshold is $50,000.</P><P>2. Another example.</P>
<P>ii. Subsequent changes.</P><P>5. <I>Closed-end credit.</I></P>
</DIV9></DIV5>"""
    cs = {c.key: c for c in parse_part(xml.encode(), REG_Z)}
    assert [b.cite for b in cs["1026.22(a)"].blocks][-1] == "§ 1026.22(a)(5)"
    cites = [b.cite for c in cs.values() if c.kind == "comment" for b in c.blocks]
    assert cites == ["Comment 3(b)-4", "Comment 3(b)-4.i", "Comment 3(b)-4.i.A", "Comment 3(b)-4.i.A.1",
                     "Comment 3(b)-4.i.A.2", "Comment 3(b)-4.ii", "Comment 3(b)-5"]
