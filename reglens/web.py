"""Small web app: ask a question, pick a date, see the cited answer and the sources."""

from __future__ import annotations

import os
import threading
from datetime import date
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

from .answer import Answerer
from .config import ROOT, settings
from .search import MODES, Retriever
from .store import VARIANTS, Store

s = settings()
store = Store(s.db_path)
retriever = Retriever(s, store)
answerer = Answerer(s, retriever)
app = FastAPI(title="reg-lens")

# A simple daily cap so a public demo can't run up a bill.
DAILY_LIMIT = int(os.environ.get("RL_DAILY_QUESTION_LIMIT", "200"))
_count = {"day": "", "n": 0}
_lock = threading.Lock()


def _spend_ok() -> bool:
    with _lock:
        today = date.today().isoformat()
        if _count["day"] != today:
            _count.update(day=today, n=0)
        if _count["n"] >= DAILY_LIMIT:
            return False
        _count["n"] += 1
        return True


class Ask(BaseModel):
    question: str
    as_of: str | None = None
    compare_to: str | None = None
    mode: str = "hybrid_rerank"
    variant: str = "path"


def _hit(h) -> dict:
    return {"title": h.chunk.title, "key": h.chunk.key, "heading": h.chunk.heading,
            "from": h.valid_from, "to": h.valid_to, "ranks": h.ranks,
            "score": round(h.score, 4), "text": h.chunk.text[:1200]}


@app.get("/")
def index():
    return FileResponse(Path(__file__).parent / "static" / "index.html", headers={"Cache-Control": "no-cache"})


@app.get("/api/info")
def info():
    first, last = store.date_range()
    variants = [v for v in VARIANTS if store.get_meta(f"index_{v}")]
    return {"first": first, "last": last, "variants": variants or ["path"], "modes": list(MODES),
            "answers": bool(os.environ.get("ANTHROPIC_API_KEY")),
            "vectors": bool(os.environ.get("VOYAGE_API_KEY"))}


@app.post("/api/search")
def search(req: Ask):
    if req.mode not in MODES or req.variant not in VARIANTS:
        raise HTTPException(400, "unknown mode or variant")
    hits = retriever.search(req.question, mode=req.mode, variant=req.variant, as_of=req.as_of)
    return {"hits": [_hit(h) for h in hits]}


@app.post("/api/ask")
def ask(req: Ask):
    if not req.question.strip() or len(req.question) > 1000:
        raise HTTPException(400, "Ask a question of up to 1,000 characters.")
    if req.mode not in MODES or req.variant not in VARIANTS:
        raise HTTPException(400, "unknown mode or variant")
    if not _spend_ok():
        raise HTTPException(429, "Today's question limit for this demo is used up.")
    ans, hits = answerer.answer(req.question, as_of=req.as_of, compare_to=req.compare_to,
                                mode=req.mode, variant=req.variant)
    return {"answer": ans.to_dict(), "hits": [_hit(h) for h in hits]}


@app.get("/api/history")
def history(key: str):
    from .parse import Chunk
    out = []
    for k in store.find_keys(key)[:20]:
        for r in store.rows_by_key(k):
            c = Chunk.from_json(r["data"])
            out.append({"key": k, "from": r["valid_from"], "to": r["valid_to"], "title": c.title,
                        "text": c.text[:1500]})
    return {"versions": out}


@app.get("/api/eval")
def eval_tables():
    res = ROOT / "eval" / "results"
    return {name: (res / f"{name}-table.md").read_text() if (res / f"{name}-table.md").exists() else ""
            for name in ("retrieval", "answers")}
