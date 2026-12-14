"""Evaluation: retrieval quality and answer quality.

Retrieval (no Claude calls, so cheap to run for every setup):
  hit@k     - did any gold paragraph appear in the top k?
  recall@k  - share of gold paragraphs found in the top k
  MRR       - 1 / rank of the first gold paragraph (0 if none in the top 20)

Answers (Claude Sonnet answers, Claude Haiku grades):
  correct          - judge compares the answer with the reference key points (0, 0.5 or 1)
  faithful         - share of cited sentences that the cited text actually supports
  cites_gold       - did the answer cite at least one gold paragraph? (checked in code)
  abstain_ok       - for questions the rules don't answer: did it say so? (checked in code)
  cost, seconds    - per question
"""

from __future__ import annotations

import concurrent.futures as cf
import json
import statistics
import time
from dataclasses import dataclass, field
from pathlib import Path

from pydantic import BaseModel

from .answer import Answer, Answerer, claude_cost
from .config import ROOT, Settings
from .search import Hit, Retriever

QUESTIONS = ROOT / "eval" / "questions.jsonl"
RESULTS = ROOT / "eval" / "results"


@dataclass
class Question:
    id: str
    question: str
    category: str
    gold: list[str] = field(default_factory=list)  # chunk-key prefixes, any one counts
    reference: str = ""  # key points of a correct answer
    as_of: str | None = None
    compare_to: str | None = None
    not_covered: bool = False
    evidence: str = ""  # a phrase the gold text must contain (checked by `reglens eval --check`)


def load_questions(path: Path = QUESTIONS) -> list[Question]:
    return [Question(**json.loads(line)) for line in path.read_text().splitlines() if line.strip()]


def matches(key: str, gold: str) -> bool:
    key = key.split("#")[0]
    return (key == gold or key.startswith(gold + "(") or key.startswith(gold + "-")
            # a whole paragraph contains its sub-paragraphs, but a section's intro text does not
            or ("(" in key and gold.startswith(key + "("))
            # a whole commentary group contains its numbered comments
            or (".SuppI." in key and gold.startswith(key + "-")))


def chunk_matches(key: str, cites: list[str], gold: str) -> bool:
    """Like matches(), but a gold comment such as "1026.SuppI.4(a)-2" also matches any
    chunk of that commentary group that contains comment 4(a)-2."""
    if matches(key, gold):
        return True
    if ".SuppI." in gold and "-" in gold:
        group, num = gold.rsplit("-", 1)
        label = group.split(".SuppI.", 1)[1]
        if key.split("#")[0].startswith(group):
            want = f"Comment {label}-{num}"
            return any(c == want or c.startswith(want + ".") for c in cites)
    return False


def hit_matches(h: Hit, gold: str) -> bool:
    return chunk_matches(h.chunk.key, [b.cite for b in h.chunk.blocks], gold)


def gold_rank(hits: list[Hit], gold: list[str]) -> int | None:
    for i, h in enumerate(hits, 1):
        if any(hit_matches(h, g) for g in gold):
            return i
    return None


def retrieval_metrics(hits: list[Hit], q: Question, ks=(1, 3, 5, 8)) -> dict:
    if not q.gold:
        return {}
    out = {}
    for k in ks:
        top = hits[:k]
        found = [g for g in q.gold if any(hit_matches(h, g) for h in top)]
        out[f"hit@{k}"] = 1.0 if found else 0.0
        out[f"recall@{k}"] = len(found) / len(q.gold)
    r = gold_rank(hits, q.gold)
    out["mrr"] = 1.0 / r if r else 0.0
    return out


# ---------------------------------------------------------------- judge

class Grade(BaseModel):
    correct: float  # 1 = all key points, 0.5 = some, 0 = wrong or missing
    missing: list[str]
    reason: str


class Faithfulness(BaseModel):
    supported: int
    unsupported: int
    unsupported_examples: list[str]


JUDGE_CORRECT = """You grade answers about US lending regulations against reference key points.

Question: {question}
Reference key points: {reference}

Answer to grade:
<answer>
{answer}
</answer>

Score "correct": 1 if the answer states all the reference key points (wording can differ), 0.5 if it states some of them or is vague, 0 if it misses them or contradicts them. Extra correct detail is fine. List any missing key points."""

JUDGE_FAITHFUL = """Check whether each cited sentence of an answer is supported by the passage it cites.

{pairs}

Count "supported" sentences (the cited passage states or directly implies the sentence) and "unsupported" ones (the sentence adds facts, numbers or conditions the passage does not contain). Quote up to three unsupported sentences."""


class Judge:
    def __init__(self, s: Settings):
        import anthropic
        self.s = s
        self.client = anthropic.Anthropic(max_retries=6)
        self.cost = 0.0

    def _parse(self, prompt: str, model_cls):
        resp = self.client.messages.parse(
            model=self.s.judge_model, max_tokens=4000, output_config={"effort": "low"},
            messages=[{"role": "user", "content": prompt}], output_format=model_cls)
        self.cost += claude_cost(self.s.judge_model, resp.usage)
        return resp.parsed_output

    def correctness(self, q: Question, a: Answer) -> Grade:
        return self._parse(JUDGE_CORRECT.format(question=q.question, reference=q.reference,
                                                answer=a.text), Grade)

    def faithfulness(self, a: Answer) -> Faithfulness | None:
        by_n = {c.n: c for c in a.citations}
        pairs = []
        for seg in a.segments:
            if seg["cites"] and seg["text"].strip():
                quotes = "\n".join(by_n[n].quote for n in seg["cites"] if n in by_n)
                pairs.append(f"<sentence>{seg['text'].strip()}</sentence>\n<cited_passage>{quotes}</cited_passage>")
        if not pairs:
            return None
        return self._parse(JUDGE_FAITHFUL.format(pairs="\n\n".join(pairs)), Faithfulness)


# ---------------------------------------------------------------- runners

def run_retrieval(s: Settings, retriever: Retriever, questions: list[Question], mode: str,
                  variant: str) -> dict:
    rows = []
    for q in questions:
        if not q.gold:
            continue
        hits = retriever.search(q.question, mode=mode, variant=variant, as_of=q.as_of, k=20)
        m = retrieval_metrics(hits, q)
        rows.append({"id": q.id, "category": q.category, **m,
                     "top": [h.chunk.key for h in hits[:5]]})
    return {"mode": mode, "variant": variant, "n": len(rows), "summary": summarize(rows), "rows": rows}


def run_answers(s: Settings, answerer: Answerer, questions: list[Question], mode: str, variant: str,
                workers: int = 4, log=print) -> dict:
    judge = Judge(s)

    def one(q: Question) -> dict:
        hits = answerer.retriever.search(q.question, mode=mode, variant=variant, as_of=q.as_of)
        a, _ = answerer.answer(q.question, as_of=q.as_of, compare_to=q.compare_to, hits=hits,
                               mode=mode, variant=variant)
        row = {"id": q.id, "category": q.category, "answer": a.text, "cost": a.cost_usd,
               "seconds": a.seconds, "refused": a.refused,
               "citations": [c.cite for c in a.citations]}
        row.update(retrieval_metrics(hits, q, ks=(8,)))
        if q.not_covered:
            row["abstain_ok"] = 1.0 if a.not_covered else 0.0
        else:
            row["abstained_wrongly"] = 1.0 if a.not_covered else 0.0
            g = judge.correctness(q, a)
            row["correct"] = g.correct
            row["missing"] = g.missing
            if q.gold:
                row["cites_gold"] = 1.0 if any(chunk_matches(c.key, [c.cite], g_)
                                               for c in a.citations for g_ in q.gold) else 0.0
        f = judge.faithfulness(a)
        if f and (f.supported + f.unsupported):
            row["faithful"] = f.supported / (f.supported + f.unsupported)
            row["unsupported"] = f.unsupported_examples
        return row

    rows = []
    t0 = time.time()
    with cf.ThreadPoolExecutor(workers) as pool:
        for i, row in enumerate(pool.map(one, questions), 1):
            rows.append(row)
            if i % 10 == 0 or i == len(questions):
                log(f"  answered {i}/{len(questions)}")
    summary = summarize(rows)
    summary["judge_cost"] = round(judge.cost, 4)
    summary["answer_cost"] = round(sum(r["cost"] for r in rows), 4)
    summary["wall_seconds"] = round(time.time() - t0, 1)
    return {"mode": mode, "variant": variant, "n": len(rows), "summary": summary, "rows": rows}


METRICS = ("hit@1", "hit@3", "hit@5", "hit@8", "recall@5", "recall@8", "mrr", "correct", "faithful",
           "cites_gold", "abstain_ok", "abstained_wrongly", "cost", "seconds")


def summarize(rows: list[dict]) -> dict:
    out = {}
    for m in METRICS:
        vals = [r[m] for r in rows if m in r and r[m] is not None]
        if vals:
            out[m] = round(statistics.mean(vals), 4)
    cats = sorted({r["category"] for r in rows})
    out["by_category"] = {}
    for c in cats:
        cr = [r for r in rows if r["category"] == c]
        out["by_category"][c] = {m: round(statistics.mean([r[m] for r in cr if m in r]), 3)
                                 for m in ("hit@5", "mrr", "correct", "faithful", "abstain_ok")
                                 if any(m in r for r in cr)}
        out["by_category"][c]["n"] = len(cr)
    return out


def save(result: dict, name: str) -> Path:
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / f"{name}.json"
    path.write_text(json.dumps(result, indent=2, ensure_ascii=False))
    return path


def table(results: list[dict], cols: list[str]) -> str:
    head = "| Setup | " + " | ".join(cols) + " |"
    sep = "|---|" + "---|" * len(cols)
    lines = [head, sep]
    for r in results:
        cells = []
        for c in cols:
            v = r["summary"].get(c)
            if v is None:
                cells.append("–")
            elif c in ("cost",):
                cells.append(f"${v:.4f}")
            elif c == "seconds":
                cells.append(f"{v:.1f}s")
            else:
                cells.append(f"{v:.2f}")
        lines.append(f"| {r['mode']} · {r['variant']} | " + " | ".join(cells) + " |")
    return "\n".join(lines)
