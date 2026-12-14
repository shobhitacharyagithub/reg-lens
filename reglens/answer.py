"""Grounded answers with citations.

Retrieved passages go to Claude as `search_result` blocks with citations enabled.
Each printed paragraph is its own text block, so every citation Claude returns
points to exact paragraphs (e.g. § 1026.18(d)(1)) that we link to on eCFR.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from datetime import date

from .config import PRICES, Settings
from .search import Hit, Retriever

NOT_COVERED = "The loaded regulations do not answer this question."

SYSTEM = f"""You answer questions about two US consumer-lending regulations: Regulation Z (Truth in Lending, 12 CFR 1026) and Regulation B (Equal Credit Opportunity, 12 CFR 1002), including their official interpretations (commentary).

Rules:
- Use only the search results provided. Do not rely on memory of the regulations, other laws, state law or agency guidance.
- Support every statement with the search results; keep each sentence close to what the cited passage says.
- Name the paragraph you rely on, for example "§ 1026.18(d)" or "comment 18(d)-1".
- If the search results do not answer the question, reply with exactly: "{NOT_COVERED}" Then, in one sentence, say what the results do cover, if anything relevant.
- If the results answer only part of the question, answer that part and say which part is not covered.
- The user asks about the rules in force on a specific date, given with the question. Each result says which version it is.
- Be concise: a direct answer first, then the key conditions or exceptions. Plain business language, no legal advice."""


@dataclass
class Citation:
    n: int
    cite: str  # e.g. "§ 1026.18(d)(1)"
    title: str
    url: str
    quote: str
    version: str  # e.g. "in force 2021-03-01 to today"
    key: str = ""  # chunk key, e.g. "1026.18(d)"


@dataclass
class Answer:
    question: str
    as_of: str
    compare_to: str | None
    segments: list[dict]  # [{"text": str, "cites": [n, ...]}]
    citations: list[Citation]
    sources: list[dict]
    not_covered: bool
    refused: bool
    model: str
    usage: dict = field(default_factory=dict)
    cost_usd: float = 0.0
    seconds: float = 0.0

    @property
    def text(self) -> str:
        return "".join(s["text"] for s in self.segments)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["text"] = self.text
        return d


def claude_cost(model: str, usage) -> float:
    p = PRICES.get(model)
    if not p or usage is None:
        return 0.0
    cache_read = getattr(usage, "cache_read_input_tokens", 0) or 0
    cache_write = getattr(usage, "cache_creation_input_tokens", 0) or 0
    return ((usage.input_tokens or 0) * p["in"]
            + cache_write * p["in"] * 1.25
            + cache_read * p.get("cache_read", p["in"] * 0.1)
            + (usage.output_tokens or 0) * p["out"]) / 1e6


def _version(h: Hit) -> str:
    return f"in force {h.valid_from} to {h.valid_to or 'today'}"


def _source_url(h: Hit, as_of: str, block_idx: int | None = None) -> str:
    path = h.chunk.url_path.replace("/on/_SUBSTITUTE_DATE_", f"/on/{as_of}")
    url = "https://www.ecfr.gov" + path.replace(" ", "%20")
    if block_idx is not None and h.chunk.kind == "section":
        anchor = h.chunk.blocks[block_idx].anchor
        if anchor:
            url += f"#p-{anchor}"
    return url


def _search_result(h: Hit, as_of: str, label: str = "") -> dict:
    title = f"{h.chunk.title} ({_version(h)}){label}"
    return {
        "type": "search_result",
        "source": _source_url(h, as_of),
        "title": title,
        "content": [{"type": "text", "text": b.text} for b in h.chunk.blocks],
        "citations": {"enabled": True},
    }


class Answerer:
    def __init__(self, s: Settings, retriever: Retriever):
        self.s = s
        self.retriever = retriever
        self._client = None

    @property
    def client(self):
        if self._client is None:
            import anthropic
            self._client = anthropic.Anthropic(max_retries=4)
        return self._client

    def answer(self, question: str, *, as_of: str | None = None, compare_to: str | None = None,
               mode: str = "hybrid_rerank", variant: str = "path", k: int | None = None,
               hits: list[Hit] | None = None) -> tuple[Answer, list[Hit]]:
        t0 = time.time()
        as_of = as_of or date.today().isoformat()
        if hits is None:
            hits = self.retriever.search(question, mode=mode, variant=variant, as_of=as_of, k=k)
        results = [(h, as_of, "") for h in hits]
        if compare_to:
            older = self.retriever.search(question, mode=mode, variant=variant, as_of=compare_to, k=k)
            results = ([(h, compare_to, f" [text in force on {compare_to}]") for h in older]
                       + [(h, as_of, f" [text in force on {as_of}]") for h in hits])

        if compare_to:
            ask = (f"Question: {question}\n\nCompare the rules in force on {compare_to} with those in force on "
                   f"{as_of}. Say what changed and what stayed the same, citing both versions.")
        else:
            ask = f"Question: {question}\n\nAnswer for the rules in force on {as_of}."
        content = [_search_result(h, d, lab) for h, d, lab in results] + [{"type": "text", "text": ask}]

        resp = self.client.beta.messages.create(
            model=self.s.answer_model,
            max_tokens=8000,
            system=SYSTEM,
            output_config={"effort": "medium"},
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
            messages=[{"role": "user", "content": content}],
        )
        refused = resp.stop_reason == "refusal"

        citations: list[Citation] = []
        seen: dict[tuple, int] = {}
        segments = []
        for block in resp.content:
            if block.type != "text":
                continue
            nums = []
            for c in block.citations or []:
                if getattr(c, "type", "") != "search_result_location":
                    continue
                if not 0 <= c.search_result_index < len(results):
                    continue
                h, d, _ = results[c.search_result_index]
                start = c.start_block_index
                end = max(start + 1, c.end_block_index)
                key = (c.search_result_index, start, end)
                if key not in seen:
                    blocks = h.chunk.blocks[start:end]
                    cite = blocks[0].cite if blocks else h.chunk.citation
                    if len(blocks) > 1 and blocks[-1].cite != cite:
                        cite = f"{cite} – {blocks[-1].cite.split(' ')[-1]}"
                    seen[key] = len(citations) + 1
                    citations.append(Citation(
                        n=seen[key], cite=cite, title=h.chunk.title,
                        url=_source_url(h, d, start), quote=c.cited_text,
                        version=_version(h), key=h.chunk.key))
                nums.append(seen[key])
            segments.append({"text": block.text, "cites": list(dict.fromkeys(nums))})

        text = "".join(s["text"] for s in segments)
        u = resp.usage
        ans = Answer(
            question=question, as_of=as_of, compare_to=compare_to, segments=segments,
            citations=citations,
            sources=[{"title": h.chunk.title, "key": h.chunk.key, "version": _version(h),
                      "url": _source_url(h, d), "ranks": h.ranks} for h, d, _ in results],
            not_covered=text.strip().startswith(NOT_COVERED[:40]),
            refused=refused, model=resp.model,
            usage={"input": u.input_tokens, "output": u.output_tokens,
                   "cache_read": getattr(u, "cache_read_input_tokens", 0) or 0},
            cost_usd=round(claude_cost(self.s.answer_model, u), 5),
            seconds=round(time.time() - t0, 2),
        )
        return ans, hits
