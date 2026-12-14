"""Command line: reglens <command>. Run `reglens -h` for the list."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

from .config import PRICES, settings
from .store import VARIANTS, Store


def need(var: str, what: str) -> None:
    if not os.environ.get(var):
        sys.exit(f"{var} is not set. {what}\n"
                 f"Set it yourself in your shell (never in code), e.g. add it to a local .env and run: "
                 f"set -a; source .env; set +a")


def cmd_ingest(a, s, store):
    from .ingest import ingest
    ingest(s, store)


def cmd_contexts(a, s, store):
    from .index import plan_contexts, write_contexts
    jobs, tokens = plan_contexts(store)
    if not jobs:
        print("All chunks already have context notes.")
        return
    p = PRICES.get(s.context_model, {"in": 0, "out": 0})
    est = tokens * p["in"] / 1e6 + len(jobs) * 80 * p["out"] / 1e6
    print(f"{len(jobs)} context notes to write with {s.context_model}: about {tokens/1e6:.1f}M input tokens, "
          f"roughly ${est:.2f} before prompt-cache savings.")
    if not a.yes:
        print("Re-run with --yes to go ahead.")
        return
    need("ANTHROPIC_API_KEY", "Context notes are written by Claude.")
    usage = write_contexts(s, store, jobs, budget=a.budget)
    print(f"Done. Tokens: {usage}")


def cmd_index(a, s, store):
    from .index import build_index
    variants = VARIANTS if a.variant == "all" else [a.variant]
    if not a.no_embed:
        need("VOYAGE_API_KEY", "Embeddings come from Voyage AI (https://dash.voyageai.com).")
    for v in variants:
        if v == "contextual" and not store.contexts():
            print("Skipping 'contextual': run `reglens contexts` first.")
            continue
        print(build_index(s, store, v, embed=not a.no_embed))


def cmd_search(a, s, store):
    from .search import Retriever
    r = Retriever(s, store)
    hits = r.search(a.question, mode=a.mode, variant=a.variant, as_of=a.as_of, k=a.k)
    for i, h in enumerate(hits, 1):
        print(f"{i:>2}. {h.chunk.title}  [{h.valid_from} → {h.valid_to or 'today'}]  ranks={h.ranks}")
        print(f"    {h.chunk.text[:160]}…")


def cmd_ask(a, s, store):
    need("ANTHROPIC_API_KEY", "Answers are written by Claude.")
    from .answer import Answerer
    from .search import Retriever
    ans, _ = Answerer(s, Retriever(s, store)).answer(
        a.question, as_of=a.as_of, compare_to=a.compare_to, mode=a.mode, variant=a.variant)
    if a.json:
        print(json.dumps(ans.to_dict(), indent=2, ensure_ascii=False))
        return
    for seg in ans.segments:
        print(seg["text"] + "".join(f"[{n}]" for n in seg["cites"]), end="")
    print("\n")
    for c in ans.citations:
        print(f"[{c.n}] {c.cite} ({c.version})\n    {c.url}")
    print(f"\n{ans.seconds}s · ${ans.cost_usd:.4f} · {ans.model}")


def cmd_history(a, s, store):
    keys = store.find_keys(a.key)
    if not keys:
        sys.exit(f"No chunk with key {a.key}")
    from .parse import Chunk
    for k in keys:
        for r in store.rows_by_key(k):
            c = Chunk.from_json(r["data"])
            print(f"{k}: {r['valid_from']} → {r['valid_to'] or 'today'}  {c.text[:100]}…")


def cmd_eval(a, s, store):
    from . import evaluate as ev
    from .search import Retriever
    qs = ev.load_questions()
    if a.limit:
        qs = qs[: a.limit]
    a.modes = a.modes or ("hybrid_rerank" if a.what == "answers" else "bm25,vector,hybrid,hybrid_rerank")
    if a.what == "check":
        return check_gold(qs, store)
    if a.what == "retrieval":
        r = Retriever(s, store)
        results = []
        for v in a.variants.split(","):
            for m in a.modes.split(","):
                t0 = time.time()
                res = ev.run_retrieval(s, r, qs, m, v)
                res["summary"]["seconds"] = round((time.time() - t0) / max(1, res["n"]), 3)
                ev.save(res, f"retrieval-{m}-{v}")
                results.append(res)
                print(f"{m:>14} · {v:<10} hit@5={res['summary'].get('hit@5')} mrr={res['summary'].get('mrr')}")
        cols = ["hit@1", "hit@3", "hit@5", "recall@8", "mrr"]
        md = ev.table(results, cols)
        print("\n" + md)
        (ev.RESULTS / "retrieval-table.md").write_text(md + "\n")
        print(f"\nVoyage usage: {r.usage}")
        return
    if a.what == "answers":
        need("ANTHROPIC_API_KEY", "Answers and grading use Claude.")
        est = len(qs) * 0.02 * len(a.modes.split(",")) * len(a.variants.split(","))
        print(f"{len(qs)} questions with {s.answer_model}, graded by {s.judge_model}: roughly ${est:.2f}.")
        if not a.yes:
            print("Re-run with --yes to go ahead.")
            return
        from .answer import Answerer
        results = []
        for v in a.variants.split(","):
            for m in a.modes.split(","):
                res = ev.run_answers(s, Answerer(s, Retriever(s, store)), qs, m, v)
                ev.save(res, f"answers-{m}-{v}")
                results.append(res)
        cols = ["correct", "faithful", "cites_gold", "abstain_ok", "abstained_wrongly", "hit@8", "cost", "seconds"]
        md = ev.table(results, cols)
        print("\n" + md)
        (ev.RESULTS / "answers-table.md").write_text(md + "\n")
        for res in results:
            print(f"{res['mode']}·{res['variant']}: answers ${res['summary']['answer_cost']}, "
                  f"grading ${res['summary']['judge_cost']}")


def check_gold(qs, store):
    """Make sure every gold label exists on the question's date and contains its evidence phrase."""
    from datetime import date
    from .evaluate import chunk_matches
    from .parse import Chunk
    rows = store.all_rows()
    bad = 0
    for q in qs:
        if not q.gold:
            continue
        d = q.as_of or date.today().isoformat()
        live = [r for r in rows if r["valid_from"] <= d and (r["valid_to"] is None or r["valid_to"] > d)]
        for g in q.gold:
            found = [c for c in (Chunk.from_json(r["data"]) for r in live)
                     if chunk_matches(c.key, [b.cite for b in c.blocks], g)]
            text = " ".join(c.text for c in found).lower()
            if not found:
                print(f"{q.id}: gold {g} not found on {d}")
                bad += 1
            elif q.evidence and q.evidence.lower() not in text and g == q.gold[0]:
                print(f"{q.id}: evidence '{q.evidence}' not in {g} on {d}")
                bad += 1
    print(f"{len(qs)} questions checked, {bad} problems.")


def cmd_report(a, s, store):
    """Write the latest evaluation tables into README.md between the RESULTS markers."""
    from .config import ROOT
    from .evaluate import RESULTS
    parts = []
    from datetime import date
    first, last = store.date_range()
    today = date.today().isoformat()
    n_now = len(store.ids_in_force(today))
    qs = len([line for line in (ROOT / "eval" / "questions.jsonl").read_text().splitlines() if line.strip()])
    parts.append(f"Corpus: {len(store.all_rows()):,} chunk versions from {first} to today ({n_now:,} in force "
                 f"on {today}; latest text change {last}). Test set: {qs} questions.")
    for name, title in (("retrieval", "Retrieval (top passages vs gold paragraphs)"),
                        ("answers", "Answers (Claude Sonnet 5.5, graded by Claude Haiku 5.5)")):
        f = RESULTS / f"{name}-table.md"
        if f.exists():
            parts.append(f"**{title}**\n\n" + f.read_text().strip())
    block = "\n\n".join(parts)
    readme = ROOT / "README.md"
    text = readme.read_text()
    start, end = "<!-- RESULTS:START -->", "<!-- RESULTS:END -->"
    i, j = text.index(start) + len(start), text.index(end)
    readme.write_text(text[:i] + "\n" + block + "\n" + text[j:])
    print(block)


def cmd_serve(a, s, store):
    import uvicorn
    uvicorn.run("reglens.web:app", host=a.host, port=a.port, reload=False)


def main(argv=None):
    p = argparse.ArgumentParser(prog="reglens", description="Cited Q&A over Reg Z and Reg B, any date since 2017.")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("ingest", help="download every version since RL_SINCE and build chunk versions")
    c = sub.add_parser("contexts", help="write contextual-retrieval notes with Claude (shows cost first)")
    c.add_argument("--yes", action="store_true")
    c.add_argument("--budget", type=float, help="stop after spending this many US dollars")
    c = sub.add_parser("index", help="build keyword index and embeddings")
    c.add_argument("--variant", default="all", choices=[*VARIANTS, "all"])
    c.add_argument("--no-embed", action="store_true", help="keyword index only (no Voyage key needed)")
    for name in ("search", "ask"):
        c = sub.add_parser(name, help="retrieve passages" if name == "search" else "answer with citations")
        c.add_argument("question")
        c.add_argument("--as-of", help="YYYY-MM-DD; default today")
        c.add_argument("--mode", default="hybrid_rerank", choices=["bm25", "vector", "hybrid", "hybrid_rerank"])
        c.add_argument("--variant", default="path", choices=VARIANTS)
        if name == "search":
            c.add_argument("-k", type=int, default=8)
        else:
            c.add_argument("--compare-to", help="YYYY-MM-DD: also show what changed since this date")
            c.add_argument("--json", action="store_true")
    c = sub.add_parser("history", help="show every version of a paragraph, e.g. 1026.18(d)")
    c.add_argument("key")
    c = sub.add_parser("eval", help="run the evaluation")
    c.add_argument("what", choices=["check", "retrieval", "answers"])
    c.add_argument("--modes", help="default: all four for retrieval, hybrid_rerank for answers")
    c.add_argument("--variants", default="path")
    c.add_argument("--limit", type=int)
    c.add_argument("--yes", action="store_true")
    sub.add_parser("report", help="copy the latest evaluation tables into README.md")
    c = sub.add_parser("serve", help="run the web page")
    c.add_argument("--host", default="127.0.0.1")
    c.add_argument("--port", type=int, default=8000)
    a = p.parse_args(argv)
    s = settings()
    store = Store(s.db_path)
    globals()[f"cmd_{a.cmd}"](a, s, store)


if __name__ == "__main__":
    main()
