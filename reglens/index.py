"""Build the search indexes for one text *variant* of the chunks.

Variants (compared in the evaluation):
  raw         - the paragraph text only
  path        - heading path + text, e.g. "Reg Z › § 1026.18 Content of disclosures › (d) Finance charge"
  contextual  - a one or two sentence note written by Claude that situates the chunk
                in its section ("contextual retrieval"), + heading path + text

For each variant we fill a BM25 keyword index and embed the texts with Voyage.
Embeddings are cached by the exact text, so unchanged chunks are never re-embedded.
"""

from __future__ import annotations

import concurrent.futures as cf
import json
from collections import defaultdict
from collections.abc import Callable

from .config import Settings
from .parse import Chunk, est_tokens
from .store import VARIANTS, Store, text_hash

CONTEXT_PROMPT = """<document>
{document}
</document>
Here is a passage from the document above, which is part of a US federal regulation:
<passage>
{chunk}
</passage>
Write one or two sentences that situate this passage within the regulation, to improve search retrieval of the passage. Mention the regulation, the section and what the passage covers, using the plain words a lender or compliance analyst would search for. Answer with the context only."""

DOC_TOKEN_CAP = 12000


def variant_text(chunk: Chunk, variant: str, context: str | None = None) -> str:
    if variant == "raw":
        return chunk.text
    if variant == "path":
        return f"{chunk.heading}\n{chunk.title}\n{chunk.text}"
    if variant == "contextual":
        return f"{context or ''}\n{chunk.heading}\n{chunk.title}\n{chunk.text}".strip()
    raise ValueError(variant)


def _section_documents(rows) -> dict[int, str]:
    """For each chunk version, the text of its whole section (same kind) on its start date."""
    by_group = defaultdict(list)
    for r in rows:
        by_group[(r["part"], r["section"], r["kind"])].append(r)
    docs: dict[int, str] = {}
    for group in by_group.values():
        for r in group:
            d = r["valid_from"]
            peers = [p for p in group if p["valid_from"] <= d and (p["valid_to"] is None or p["valid_to"] > d)]
            if r not in peers:
                peers.append(r)
            peers.sort(key=lambda p: p["id"])
            parts, total = [], 0
            for p in peers:
                c = Chunk.from_json(p["data"])
                t = f"{c.title}\n{c.text}"
                if total + est_tokens(t) > DOC_TOKEN_CAP and p["id"] != r["id"]:
                    continue
                parts.append(t)
                total += est_tokens(t)
            docs[r["id"]] = "\n\n".join(parts)
    return docs


def plan_contexts(store: Store) -> tuple[list[tuple[str, str, str]], int]:
    """Work still to do: [(hash, document, chunk_text)] and estimated input tokens."""
    rows = store.all_rows()
    have = store.contexts()
    todo_rows = {}
    for r in rows:
        if r["hash"] not in have and r["hash"] not in todo_rows:
            todo_rows[r["hash"]] = r
    if not todo_rows:
        return [], 0
    docs = _section_documents(rows)
    jobs = []
    tokens = 0
    for h, r in todo_rows.items():
        c = Chunk.from_json(r["data"])
        doc = docs[r["id"]]
        jobs.append((h, doc, f"{c.title}\n{c.text}"))
        tokens += est_tokens(doc) + est_tokens(c.text) + 120
    return jobs, tokens


def write_contexts(s: Settings, store: Store, jobs, log: Callable[[str], None] = print,
                   workers: int = 8, budget: float | None = None) -> dict:
    """Write context notes; stop once `budget` US dollars have been spent."""
    import anthropic

    client = anthropic.Anthropic(max_retries=6)
    usage = {"input": 0, "cache_read": 0, "output": 0}

    def one(job):
        h, doc, chunk_text = job
        resp = client.messages.create(
            model=s.context_model,
            max_tokens=1024,
            output_config={"effort": "low"},
            messages=[{"role": "user", "content": [
                # The section text is the same for every passage in it: cache it.
                {"type": "text", "text": CONTEXT_PROMPT.split("<passage>")[0].format(document=doc),
                 "cache_control": {"type": "ephemeral"}},
                {"type": "text", "text": "<passage>" + CONTEXT_PROMPT.split("<passage>")[1].format(chunk=chunk_text)},
            ]}],
        )
        text = " ".join(b.text for b in resp.content if b.type == "text").strip()
        return h, text, resp.usage

    from .answer import claude_cost

    # Sort so passages of the same section run close together (better cache hits).
    jobs = sorted(jobs, key=lambda j: j[1][:200])
    done = 0
    spent = 0.0
    with cf.ThreadPoolExecutor(workers) as pool:
        # Work in small batches so the spending cap is checked often.
        for i in range(0, len(jobs), 64):
            if budget is not None and spent >= budget:
                log(f"  stopped at the ${budget:.2f} cap after {done} notes; re-run to continue")
                break
            for h, text, u in pool.map(one, jobs[i:i + 64]):
                if text:
                    store.save_context(h, s.context_model, text)
                usage["input"] += (u.input_tokens or 0) + (u.cache_creation_input_tokens or 0)
                usage["cache_read"] += u.cache_read_input_tokens or 0
                usage["output"] += u.output_tokens or 0
                spent += claude_cost(s.context_model, u)
                done += 1
            if done % 256 == 0 or done == len(jobs):
                log(f"  context notes: {done}/{len(jobs)}, ${spent:.2f} spent")
    usage["usd"] = round(spent, 4)
    return usage


def build_index(s: Settings, store: Store, variant: str, embed: bool = True,
                log: Callable[[str], None] = print) -> dict:
    """Fill the keyword index for a variant, and embed it unless embed=False."""
    assert variant in VARIANTS
    rows = store.all_rows()
    contexts = store.contexts() if variant == "contextual" else {}
    if variant == "contextual" and not contexts:
        raise SystemExit("No context notes yet. Run `reglens contexts` first.")
    texts = {}
    for r in rows:
        c = Chunk.from_json(r["data"])
        texts[r["id"]] = variant_text(c, variant, contexts.get(r["hash"]))
    store.fill_fts(variant, texts)
    log(f"Keyword index '{variant}': {len(texts)} chunk versions")
    stats = {"variant": variant, "rows": len(texts), "embedded_tokens": 0}
    if not embed:
        return stats

    import voyageai

    by_hash = {text_hash(t): t for t in texts.values()}
    cached = store.cached_vectors(s.embed_model, by_hash)
    missing = [(h, t) for h, t in by_hash.items() if h not in cached]
    log(f"Embeddings '{variant}': {len(by_hash)} unique texts, {len(missing)} to embed with {s.embed_model}")
    if missing:
        vo = voyageai.Client(max_retries=5)
        batch: list[tuple[str, str]] = []
        batch_tokens = 0
        done = 0

        def flush():
            nonlocal batch, batch_tokens, done
            if not batch:
                return
            res = vo.embed([t for _, t in batch], model=s.embed_model, input_type="document")
            store.save_vectors(s.embed_model, {h: v for (h, _), v in zip(batch, res.embeddings)})
            stats["embedded_tokens"] += res.total_tokens
            done += len(batch)
            log(f"  embedded {done}/{len(missing)}")
            batch, batch_tokens = [], 0

        for h, t in missing:
            n = est_tokens(t)
            if batch and (len(batch) >= 128 or batch_tokens + n > 100_000):
                flush()
            batch.append((h, t))
            batch_tokens += n
        flush()
    store.set_meta(f"index_{variant}", json.dumps({"model": s.embed_model, "rows": len(texts)}))
    return stats
