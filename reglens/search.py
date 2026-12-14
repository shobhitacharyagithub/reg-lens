"""Retrieval: keyword (BM25), vector, hybrid fusion, reranking, as-of-date filter.

    question ─┬─ citation lookup  ("§ 1026.18(d)" → that paragraph directly)
              ├─ BM25 keyword search  (exact terms, section numbers)
              └─ vector search        (meaning, paraphrases)
                     │
          reciprocal rank fusion (RRF)
                     │
          Voyage reranker on the top pool
                     │
              top-k passages in force on the as-of date
"""

from __future__ import annotations

import re
import threading
from dataclasses import dataclass, field
from datetime import date

import numpy as np

from .config import Settings
from .index import variant_text
from .parse import Chunk
from .store import Store, text_hash

MODES = ("bm25", "vector", "hybrid", "hybrid_rerank")

STOP = set("""a an and are as at be by can do does for from has have how i if in is it its may
must of on or that the their there these this to was what when where which who will with
would should under about any my our your we they than then so not no yes""".split())

CITE = re.compile(
    r"(?:§+\s*|section\s+|sec\.\s*)?\b(1026|1002)\.(\d{1,3}[a-z]?)((?:\([a-zA-Z0-9]{1,5}\))*)", re.I)
COMMENT = re.compile(r"\bcomment\s+(\d{1,3}[a-z]?(?:\([a-zA-Z0-9]{1,5}\))+)(?:-(\d+))?", re.I)
REG_HINT = {"1002": re.compile(r"\b(reg(ulation)?\s*b|ecoa|equal credit)\b", re.I),
            "1026": re.compile(r"\b(reg(ulation)?\s*z|tila|truth in lending)\b", re.I)}


@dataclass
class Hit:
    row_id: int
    chunk: Chunk
    valid_from: str
    valid_to: str | None
    score: float = 0.0
    ranks: dict = field(default_factory=dict)  # retriever -> rank (1-based)


def fts_query(question: str) -> str:
    words = [w.lower() for w in re.findall(r"[A-Za-z0-9]+", question)]
    terms = [w for w in words if w not in STOP and len(w) > 1]
    if not terms:
        return ""
    return " OR ".join(f'"{t}"' for t in dict.fromkeys(terms))


def cited_keys(question: str) -> list[str]:
    """Chunk-key prefixes for citations written in the question."""
    keys = []
    for m in CITE.finditer(question):
        part, sec, paras = m.group(1), m.group(2), m.group(3) or ""
        keys.append(f"{part}.{sec}{paras}")
    for m in COMMENT.finditer(question):
        label = m.group(1)
        parts = [p for p, rx in REG_HINT.items() if rx.search(question)] or ["1026", "1002"]
        keys += [f"{p}.SuppI.{label}" for p in parts]
    return keys


class Retriever:
    def __init__(self, s: Settings, store: Store):
        self.s = s
        self.store = store
        self._mats: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self._lock = threading.Lock()
        self._vo = None
        self._qcache: dict[str, np.ndarray] = {}
        self.usage = {"embed_tokens": 0, "rerank_tokens": 0}

    # ------------------------------------------------------------ helpers

    def _voyage(self):
        if self._vo is None:
            import voyageai
            self._vo = voyageai.Client(max_retries=5)
        return self._vo

    def _matrix(self, variant: str) -> tuple[np.ndarray, np.ndarray]:
        """(row ids, normalized vectors) for a variant, loaded once."""
        with self._lock:
            if variant in self._mats:
                return self._mats[variant]
            rows = self.store.all_rows()
            ctx = self.store.contexts() if variant == "contextual" else {}
            hashes = {}
            for r in rows:
                c = Chunk.from_json(r["data"])
                hashes[r["id"]] = text_hash(variant_text(c, variant, ctx.get(r["hash"])))
            vecs = self.store.cached_vectors(self.s.embed_model, set(hashes.values()))
            ids = [rid for rid, h in hashes.items() if h in vecs]
            if not ids:
                raise RuntimeError(f"No embeddings for variant '{variant}'. Run `reglens index --variant {variant}`.")
            m = np.vstack([vecs[hashes[rid]] for rid in ids]).astype(np.float32)
            m /= np.linalg.norm(m, axis=1, keepdims=True) + 1e-9
            self._mats[variant] = (np.array(ids), m)
            return self._mats[variant]

    def _embed_query(self, q: str) -> np.ndarray:
        if q not in self._qcache:
            res = self._voyage().embed([q], model=self.s.embed_model, input_type="query")
            self.usage["embed_tokens"] += res.total_tokens
            v = np.asarray(res.embeddings[0], dtype=np.float32)
            self._qcache[q] = v / (np.linalg.norm(v) + 1e-9)
        return self._qcache[q]

    # ------------------------------------------------------------ retrievers

    def bm25(self, question: str, variant: str, allowed: set[int], n: int) -> list[int]:
        q = fts_query(question)
        if not q:
            return []
        out = [rid for rid, _ in self.store.bm25(variant, q, n * 8) if rid in allowed]
        return out[:n]

    def vector(self, question: str, variant: str, allowed: set[int], n: int) -> list[int]:
        ids, m = self._matrix(variant)
        scores = m @ self._embed_query(question)
        mask = np.fromiter((i in allowed for i in ids), dtype=bool, count=len(ids))
        scores = np.where(mask, scores, -np.inf)
        top = np.argsort(-scores)[:n]
        return [int(ids[i]) for i in top if np.isfinite(scores[i])]

    def citation(self, question: str, allowed: set[int]) -> list[int]:
        out = []
        for key in cited_keys(question):
            # Walk up from the most specific paragraph until a chunk exists.
            k = key
            while True:
                found = self.store.find_keys(k)
                if found:
                    break
                if "(" not in k:
                    break
                k = k[: k.rfind("(")]
            for fk in found[:6]:
                out += [r["id"] for r in self.store.rows_by_key(fk) if r["id"] in allowed]
        return list(dict.fromkeys(out))

    # ------------------------------------------------------------ main entry

    def search(self, question: str, *, mode: str = "hybrid_rerank", variant: str = "path",
               as_of: str | None = None, k: int | None = None) -> list[Hit]:
        assert mode in MODES, mode
        k = k or self.s.top_k
        as_of = as_of or date.today().isoformat()
        allowed = self.store.ids_in_force(as_of)
        n = self.s.candidates

        lists: dict[str, list[int]] = {}
        if mode in ("bm25", "hybrid", "hybrid_rerank"):
            lists["bm25"] = self.bm25(question, variant, allowed, n)
        if mode in ("vector", "hybrid", "hybrid_rerank"):
            lists["vector"] = self.vector(question, variant, allowed, n)
        if mode in ("hybrid", "hybrid_rerank"):
            lists["citation"] = self.citation(question, allowed)

        fused = rrf(lists, self.s.rrf_k)
        ranked = sorted(fused, key=lambda rid: -fused[rid])
        hits = []
        for rid in ranked[: max(k, self.s.rerank_pool)]:
            r = self.store.row(rid)
            hits.append(Hit(rid, Chunk.from_json(r["data"]), r["valid_from"], r["valid_to"], fused[rid],
                            {name: lst.index(rid) + 1 for name, lst in lists.items() if rid in lst}))

        if mode == "hybrid_rerank" and hits:
            docs = [f"{h.chunk.heading}\n{h.chunk.text}" for h in hits]
            res = self._voyage().rerank(question, docs, model=self.s.rerank_model, top_k=k)
            self.usage["rerank_tokens"] += res.total_tokens
            reranked = []
            for r in res.results:
                h = hits[r.index]
                h.ranks["rerank"] = len(reranked) + 1
                h.score = float(r.relevance_score)
                reranked.append(h)
            # A paragraph the question names explicitly always stays in.
            for h in hits:
                if h.ranks.get("citation") == 1 and h not in reranked:
                    reranked[-1:] = [h]
            return reranked[:k]
        return hits[:k]


def rrf(lists: dict[str, list[int]], k: int = 60) -> dict[int, float]:
    """Reciprocal rank fusion: score = sum over retrievers of 1 / (k + rank)."""
    scores: dict[int, float] = {}
    for name, ids in lists.items():
        weight = 2.0 if name == "citation" else 1.0
        for rank, rid in enumerate(ids, 1):
            scores[rid] = scores.get(rid, 0.0) + weight / (k + rank)
    return scores
