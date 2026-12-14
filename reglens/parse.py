"""Turn eCFR XML into chunks that follow the regulation's own structure.

Three kinds of chunk:

* section   - a regulation section split at its top-level paragraphs, e.g.
              § 1026.18(d) "Finance charge". A long paragraph is split again
              at its numbered sub-paragraphs, e.g. § 1026.43(c)(2).
* comment   - the official interpretations (Supplement I), one chunk per
              commentary heading, e.g. "Comment 18(d)", split by comment
              number when long.
* appendix  - other appendices, one chunk per heading.

Each chunk keeps a list of *blocks* (one per printed paragraph) with the exact
citation of that paragraph, e.g. "§ 1026.18(d)(1)". Claude cites whole blocks,
so a citation in an answer maps straight back to a paragraph a reader can check.
"""

from __future__ import annotations

import hashlib
import json
import re
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass

from .config import Regulation

ROMAN = {"i", "ii", "iii", "iv", "v", "vi", "vii", "viii", "ix", "x", "xi", "xii", "xiii",
         "xiv", "xv", "xvi", "xvii", "xviii", "xix", "xx", "xxi", "xxii", "xxiii", "xxiv", "xxv"}


def est_tokens(text: str) -> int:
    return max(1, len(text) // 4)


def clean(text: str) -> str:
    return " ".join(text.split())


def node_text(el: ET.Element) -> str:
    return clean("".join(el.itertext()))


@dataclass
class Block:
    text: str
    cite: str  # human citation, e.g. "§ 1026.18(d)(1)" or "Comment 18(d)-1.i"
    anchor: str = ""  # eCFR paragraph anchor, e.g. "1026.18(d)(1)"


@dataclass
class Chunk:
    key: str  # stable identity across versions, e.g. "1026.18(d)"
    part: str
    kind: str  # section | comment | appendix
    section: str  # the section this chunk is or interprets, e.g. "1026.18"
    title: str  # e.g. "§ 1026.18(d) Finance charge"
    path: list[str]  # heading path from the regulation down to this chunk
    blocks: list[Block]
    url_path: str  # eCFR path with _SUBSTITUTE_DATE_ placeholder
    citation: str = ""  # short citation for the whole chunk

    @property
    def text(self) -> str:
        return "\n".join(b.text for b in self.blocks)

    @property
    def heading(self) -> str:
        return " › ".join(self.path)

    def content_hash(self) -> str:
        payload = json.dumps([self.title, self.path, [b.text for b in self.blocks]], ensure_ascii=False)
        return hashlib.sha256(payload.encode()).hexdigest()[:24]

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False)

    @staticmethod
    def from_json(s: str) -> "Chunk":
        d = json.loads(s)
        d["blocks"] = [Block(**b) for b in d["blocks"]]
        return Chunk(**d)


def _meta_path(el: ET.Element) -> str:
    raw = el.get("hierarchy_metadata") or "{}"
    try:
        return json.loads(raw.replace("&quot;", '"')).get("path", "")
    except json.JSONDecodeError:
        return ""


# ---------------------------------------------------------------- sections

LABEL = re.compile(r"^\(([a-z]{1,2}|\d{1,3}|[ivxl]{1,6}|[A-Z]{1,2})\)\s*")
# "(c) Itemization of amount financed. (1) Except ..." -> (c) then (1)
CHAIN_1 = re.compile(r"^\(([a-z]{1,2})\)\s+[^()]{1,160}?(?:\.\s+|\s?—\s?)\((1)\)\s")
# "(1) Mortgage loans. (i) Is understated ..." -> (1) then (i)
CHAIN_I = re.compile(r"^\((\d{1,3})\)\s+[^()]{1,160}?(?:\.\s+|\s?—\s?)\((i)\)\s")


ROMAN_ORDER = ["i", "ii", "iii", "iv", "v", "vi", "vii", "viii", "ix", "x", "xi", "xii", "xiii", "xiv",
               "xv", "xvi", "xvii", "xviii", "xix", "xx", "xxi", "xxii", "xxiii", "xxiv", "xxv"]


def _next_roman(label: str) -> str:
    i = ROMAN_ORDER.index(label) if label in ROMAN_ORDER else -2
    return ROMAN_ORDER[i + 1] if 0 <= i < len(ROMAN_ORDER) - 1 else ""


def _next_letter(label: str) -> str:
    if len(label) == 1:
        return chr(ord(label) + 1) if label != "z" else "aa"
    return label[0] + chr(ord(label[1]) + 1)


class LabelStack:
    """Tracks where a paragraph sits: (d) -> (d)(1) -> (d)(1)(i) -> (d)(1)(i)(A) ..."""

    def __init__(self) -> None:
        self.stack: list[tuple[int, str]] = []  # (level, label)

    def level_for(self, label: str) -> int:
        levels = dict(self.stack)
        if label.isdigit():
            # "(5)" right after "(4)...(B)" is the next numbered paragraph, not a deeper level.
            if 2 in levels and levels[2].isdigit() and int(label) == int(levels[2]) + 1:
                return 2
            return 5 if 4 in levels else 2
        if label.isupper():
            return 4
        if label in ROMAN:
            if 3 in levels and 5 in levels and _next_roman(levels[3]) == label:
                return 3
            lower = levels.get(1)
            if lower and _next_letter(lower) == label and 2 not in levels:
                return 1
            if not self.stack:
                return 1
            return 6 if 5 in levels else 3
        return 1

    def push(self, label: str) -> None:
        level = self.level_for(label)
        self.stack = [(lv, lb) for lv, lb in self.stack if lv < level]
        self.stack.append((level, label))

    @property
    def path(self) -> str:
        return "".join(f"({lb})" for _, lb in self.stack)

    @property
    def top(self) -> str | None:
        return self.stack[0][1] if self.stack and self.stack[0][0] == 1 else None

    @property
    def second(self) -> str | None:
        for lv, lb in self.stack:
            if lv == 2:
                return lb
        return None


def _para_heading(p: ET.Element) -> str:
    """The italic heading of a paragraph, e.g. 'Finance charge' in '(d) <I>Finance charge.</I>'."""
    i = p.find("I")
    if i is not None and i.text:
        h = clean(i.text).rstrip(".")
        if 0 < len(h) <= 120:
            return h
    return ""


@dataclass
class _Para:
    text: str
    path: str  # "(d)(1)"
    top: str | None
    second: str | None
    heading: str


def _section_paras(div: ET.Element) -> list[_Para]:
    st = LabelStack()
    out: list[_Para] = []
    for child in div:
        if child.tag in ("HEAD", "CITA", "SECAUTH", "EDNOTE", "XREF"):
            continue
        text = node_text(child)
        if not text:
            continue
        if child.tag in ("P", "FP", "FP-1", "FP-2", "FP-DASH"):
            m = LABEL.match(text)
            if m:
                c1 = CHAIN_1.match(text)
                ci = CHAIN_I.match(text)
                st.push(m.group(1))
                if c1:
                    st.push("1")
                elif ci:
                    st.push("i")
        heading = _para_heading(child) if LABEL.match(text) else ""
        out.append(_Para(text, st.path, st.top, st.second, heading))
    return out


def parse_section(div: ET.Element, reg: Regulation, max_tokens: int) -> list[Chunk]:
    sec = div.get("N", "")
    head = node_text(div.find("HEAD")) if div.find("HEAD") is not None else sec
    sec_title = re.sub(r"^§+\s*[\d.]+\s*", "", head).rstrip(".")
    paras = _section_paras(div)
    if not paras or "[Reserved]" in head and len(paras) <= 1:
        return []
    url_path = _meta_path(div) or f"/on/_SUBSTITUTE_DATE_/title-12/section-{sec}"
    reg_label = f"{reg.short} ({reg.name})"
    sec_label = f"§ {sec} {sec_title}"

    def block(p: _Para) -> Block:
        return Block(text=p.text, cite=f"§ {sec}{p.path}", anchor=f"{sec}{p.path}" if p.path else "")

    # Group by top-level paragraph, keeping the order of the text.
    groups: list[tuple[str | None, list[_Para]]] = []
    for p in paras:
        if groups and groups[-1][0] == p.top:
            groups[-1][1].append(p)
        else:
            groups.append((p.top, [p]))

    chunks: list[Chunk] = []
    seen: dict[str, int] = {}

    def add(key: str, title: str, path: list[str], ps: list[_Para]) -> None:
        n = seen.get(key, 0)
        seen[key] = n + 1
        if n:
            key = f"{key}#{n + 1}"
        chunks.append(Chunk(
            key=key, part=reg.part, kind="section", section=sec, title=title,
            path=path, blocks=[block(p) for p in ps], url_path=url_path,
            citation=f"§ {key.split('#')[0]}",
        ))

    for top, ps in groups:
        lead = ps[0].heading if top else ""
        if top is None:
            key, title = sec, f"§ {sec} {sec_title}"
            path = [reg_label, sec_label]
        else:
            key = f"{sec}({top})"
            title = f"§ {key} {lead}".rstrip()
            path = [reg_label, sec_label, f"({top}) {lead}".rstrip()]
        size = sum(est_tokens(p.text) for p in ps)
        if size <= max_tokens:
            add(key, title, path, ps)
            continue
        # Too long: split at the numbered sub-paragraphs, then pack.
        subs: list[tuple[str | None, list[_Para]]] = []
        for p in ps:
            if subs and subs[-1][0] == p.second:
                subs[-1][1].append(p)
            else:
                subs.append((p.second, [p]))
        for second, sps in subs:
            sub_head = _sub_heading(sps[0].text, second) if second else ""
            skey = f"{key}({second})" if second else key
            stitle = f"§ {skey} {sub_head}".rstrip() if second else title
            spath = path + ([f"({second}) {sub_head}".rstrip()] if second else [])
            for packed in _pack(sps, max_tokens):
                add(skey, stitle, spath, packed)
    return chunks


def _sub_heading(text: str, second: str) -> str:
    """Heading of a numbered sub-paragraph, e.g. 'Mortgage loans' in '(1) Mortgage loans. In a ...'."""
    m = re.search(r"\(" + re.escape(second) + r"\)\s+([A-Z][^.()]{2,100})\.\s", text)
    return m.group(1) if m else ""


def _pack(items: list, max_tokens: int, size=lambda p: est_tokens(p.text)) -> list[list]:
    out: list[list] = [[]]
    total = 0
    for it in items:
        s = size(it)
        if out[-1] and total + s > max_tokens:
            out.append([])
            total = 0
        out[-1].append(it)
        total += s
    return [o for o in out if o]


# ---------------------------------------------------------------- commentary

HD_LABEL = re.compile(r"^(?:Paragraphs?\s+)?(\d+[a-z]?(?:\([^)]+\))*)(?:\s+and\s+\([^)]+\)(?:\([^)]+\))*)?\s*(.*)$")
COMMENT_NUM = re.compile(r"^(\d{1,3})\.\s")
COMMENT_SUB = re.compile(r"^([ivx]{1,6})\.\s")
COMMENT_SUB2 = re.compile(r"^([A-Z])\.\s")
SECTION_HD2 = re.compile(r"^Section\s+(\d+\.\d+)\s*[—-]\s*(.*)$")


def parse_commentary(div: ET.Element, reg: Regulation, max_tokens: int) -> list[Chunk]:
    url_path = _meta_path(div)
    reg_label = f"{reg.short} ({reg.name})"
    supp = f"Official Interpretations (Supplement I to Part {reg.part})"
    hd1 = hd2 = ""
    section = ""
    label = ""  # e.g. "18(d)"
    label_title = ""
    comment: list[str] = []  # e.g. ["1", "i"]

    groups: list[dict] = []

    def start_group() -> None:
        groups.append({"hd1": hd1, "hd2": hd2, "section": section, "label": label,
                       "label_title": label_title, "items": []})

    for child in div:
        if child.tag in ("HEAD", "XREF", "CITA", "EDNOTE"):
            continue
        text = node_text(child)
        if not text:
            continue
        if child.tag == "HD1":
            hd1, hd2, label, label_title, section = text, "", "", "", ""
            start_group()
            continue
        if child.tag == "HD2":
            hd2, label, label_title = text, "", ""
            m = SECTION_HD2.match(text)
            section = m.group(1) if m else ""
            start_group()
            continue
        if child.tag == "HD3" or (child.tag == "P" and len(text) < 140 and re.match(r"^\d+[a-z]?\(", text)
                                  and not COMMENT_NUM.match(text)):
            m = HD_LABEL.match(text)
            if m:
                label, label_title = m.group(1), m.group(2).rstrip(".")
            else:
                label, label_title = "", text
            comment = []
            start_group()
            continue
        if not groups:
            start_group()
        # Comment numbering: 1. -> i. -> A. -> 1. (examples) -> i. ...
        # A number is a new top-level comment only if it follows the current one.
        m = COMMENT_NUM.match(text)
        if m:
            n = m.group(1)
            if not comment or int(n) == int(comment[0]) + 1 or len(comment) < 3:
                comment = [n]
            else:
                comment = comment[:3] + [n]
        elif (m := COMMENT_SUB.match(text)) and comment:
            r = m.group(1)
            if len(comment) >= 4 and not (len(comment) > 1 and _next_roman(comment[1]) == r):
                comment = comment[:4] + [r]
            else:
                comment = comment[:1] + [r]
        elif (m := COMMENT_SUB2.match(text)) and len(comment) >= 2:
            comment = comment[:2] + [m.group(1)]
        groups[-1]["items"].append((text, list(comment)))

    chunks: list[Chunk] = []
    seen: dict[str, int] = {}
    for g in groups:
        if not g["items"]:
            continue
        lab = g["label"]
        lab_num = re.match(r"(\d+)", lab).group(1) if lab else ""
        sec = g["section"] or (f"{reg.part}.{lab_num}" if lab else "")
        if lab:
            base_key = f"{reg.part}.SuppI.{lab}"
            title = f"Comment {lab} {g['label_title']}".rstrip()
        elif g["hd2"]:
            base_key = f"{reg.part}.SuppI.{g['hd2'][:60]}"
            title = f"Commentary: {g['hd2']}"
        else:
            base_key = f"{reg.part}.SuppI.{g['hd1'][:60] or 'intro'}"
            title = f"Commentary: {g['hd1'] or 'Introduction'}"
        path = [reg_label, supp] + [h for h in (g["hd2"],) if h] + ([title] if lab else [])

        # Comments under a section heading with no paragraph heading are designated by the
        # section number alone, e.g. "comment 4-1" for Section 1002.4.
        designator = lab or (sec.split(".", 1)[1] if "." in sec else "")

        def cite(c: list[str]) -> str:
            if not c or not designator:
                return f"Comment {designator}" if designator else title
            tail = ".".join(c[1:])
            return f"Comment {designator}-{c[0]}" + (f".{tail}" if tail else "")

        # Group items by top-level comment number, then pack.
        by_num: list[tuple[str, list[tuple[str, list[str]]]]] = []
        for text, c in g["items"]:
            num = c[0] if c else ""
            if by_num and by_num[-1][0] == num:
                by_num[-1][1].append((text, c))
            else:
                by_num.append((num, [(text, c)]))
        # A single comment can be very long; split it into pieces of whole paragraphs.
        split: list[tuple[str, list[tuple[str, list[str]]]]] = []
        for num, items in by_num:
            for piece in _pack(items, max_tokens, size=lambda e: est_tokens(e[0])):
                split.append((num, piece))
        by_num = split
        total = sum(est_tokens(t) for t, _ in g["items"])
        packs = [by_num] if total <= max_tokens else _pack(
            by_num, max_tokens, size=lambda e: sum(est_tokens(t) for t, _ in e[1]))
        for pack in packs:
            key = base_key if len(packs) == 1 else f"{base_key}-{pack[0][0] or '0'}"
            n = seen.get(key, 0)
            seen[key] = n + 1
            if n:
                key = f"{key}#{n + 1}"
            blocks = [Block(text=t, cite=cite(c)) for _, items in pack for t, c in items]
            nums = [num for num, _ in pack if num]
            ptitle = title if len(packs) == 1 or not nums else f"{title} (comments {nums[0]}–{nums[-1]})" if len(nums) > 1 else f"{title} (comment {nums[0]})"
            chunks.append(Chunk(key=key, part=reg.part, kind="comment", section=sec, title=ptitle,
                                path=path, blocks=blocks, url_path=url_path,
                                citation=f"Comment {lab}" if lab else title))
    return chunks


# ---------------------------------------------------------------- appendices

def parse_appendix(div: ET.Element, reg: Regulation, max_tokens: int) -> list[Chunk]:
    name = div.get("N", "")
    head = node_text(div.find("HEAD")) if div.find("HEAD") is not None else name
    if "[Reserved]" in head:
        return []
    url_path = _meta_path(div)
    reg_label = f"{reg.short} ({reg.name})"
    short = re.sub(r"\s+to Part \d+", "", name)  # "Appendix H"
    groups: list[tuple[str, list[str]]] = [("", [])]
    for child in div:
        if child.tag in ("HEAD", "XREF", "CITA", "EDNOTE", "img"):
            continue
        text = node_text(child)
        if not text:
            continue
        if child.tag in ("HD1", "HD2", "HD3"):
            groups.append((text, []))
        else:
            groups[-1][1].append(text)
    chunks: list[Chunk] = []
    seen: dict[str, int] = {}
    for heading, texts in groups:
        if not texts:
            continue
        for pack in _pack(texts, max_tokens, size=est_tokens):
            key = f"{reg.part}.{short.replace(' ', '')}.{heading[:60]}"
            n = seen.get(key, 0)
            seen[key] = n + 1
            if n:
                key = f"{key}#{n + 1}"
            title = f"{short} to Part {reg.part}" + (f" — {heading}" if heading else "")
            chunks.append(Chunk(
                key=key, part=reg.part, kind="appendix", section=short, title=title,
                path=[reg_label, head] + ([heading] if heading else []),
                blocks=[Block(text=t, cite=f"{short} to Part {reg.part}") for t in pack],
                url_path=url_path, citation=f"{short} to Part {reg.part}"))
    return chunks


# ---------------------------------------------------------------- whole part

def parse_part(xml: bytes, reg: Regulation, max_tokens: int = 900) -> list[Chunk]:
    root = ET.fromstring(xml)
    chunks: list[Chunk] = []
    for el in root.iter():
        if el.tag == "DIV8" and el.get("TYPE") == "SECTION":
            chunks.extend(parse_section(el, reg, max_tokens))
        elif el.tag == "DIV9" and el.get("TYPE") == "APPENDIX":
            if el.get("N", "").startswith("Supplement I"):
                chunks.extend(parse_commentary(el, reg, max_tokens))
            else:
                chunks.extend(parse_appendix(el, reg, max_tokens))
    return chunks
