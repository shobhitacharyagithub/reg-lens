"""reg-lens as a Gradio app, for a free Hugging Face Space (or any machine).

Same engine as the FastAPI page: date-aware hybrid search with reranking, and Claude
answers with paragraph citations. Keys come from environment variables (Space Secrets):
ANTHROPIC_API_KEY and VOYAGE_API_KEY. Optional: RL_DAILY_QUESTION_LIMIT (default 30)
and RL_ACCESS_CODE (if set, "Ask" needs it; "Show passages only" never does).
"""

from __future__ import annotations

import os
import threading
from datetime import date

import gradio as gr

from reglens.answer import Answerer
from reglens.config import settings
from reglens.search import Retriever
from reglens.store import Store

try:  # ZeroGPU hardware expects at least one @spaces.GPU function; reg-lens needs no GPU.
    import spaces

    @spaces.GPU(duration=5)
    def _gpu_placeholder() -> None:
        return None
except ImportError:  # running locally or on CPU hardware
    pass

s = settings()
store = Store(s.db_path)
retriever = Retriever(s, store)
answerer = Answerer(s, retriever)
FIRST, LAST = store.date_range()

DAILY_LIMIT = int(os.environ.get("RL_DAILY_QUESTION_LIMIT", "30"))
ACCESS_CODE = os.environ.get("RL_ACCESS_CODE", "")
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


def _check_date(d: str, label: str) -> str | None:
    d = (d or "").strip()
    if not d:
        return None
    try:
        date.fromisoformat(d)
    except ValueError:
        raise gr.Error(f"{label} must look like 2024-06-01.")
    if d < FIRST:
        raise gr.Error(f"{label}: the loaded history starts on {FIRST}.")
    return d


def _sources_md(hits) -> str:
    rows = []
    for i, h in enumerate(hits, 1):
        to = h.valid_to or "today"
        rows.append(f"**{i}. {h.chunk.title}**  \n*{h.chunk.heading} · in force {h.valid_from} → {to}*\n\n"
                    f"> {h.chunk.text[:400].replace(chr(10), ' ')}…")
    return "\n\n".join(rows) or "_No passages found._"


def passages(question: str, as_of: str):
    if not question.strip():
        raise gr.Error("Type a question first.")
    as_of = _check_date(as_of, "Rules in force on") or date.today().isoformat()
    hits = retriever.search(question, mode="hybrid_rerank", variant="path", as_of=as_of)
    return f"_Passages only (no Claude call), rules in force on {as_of}._", _sources_md(hits)


def ask(question: str, as_of: str, compare_to: str, code: str):
    if not question.strip() or len(question) > 1000:
        raise gr.Error("Ask a question of up to 1,000 characters.")
    if ACCESS_CODE and code.strip() != ACCESS_CODE:
        raise gr.Error("Enter the access code to get answers. 'Show passages only' works without one.")
    as_of = _check_date(as_of, "Rules in force on") or date.today().isoformat()
    compare_to = _check_date(compare_to, "Compare with")
    if not _spend_ok():
        raise gr.Error("Today's question limit for this demo is used up. 'Show passages only' still works.")
    a, _hits = answerer.answer(question, as_of=as_of, compare_to=compare_to,
                               mode="hybrid_rerank", variant="path")
    text = "".join(seg["text"] + "".join(f" **[{n}]**" for n in seg["cites"]) for seg in a.segments)
    head = ""
    if a.not_covered:
        head = "> The loaded regulations don't answer this. reg-lens says so rather than guessing.\n\n"
    if a.refused:
        head = "> Claude declined this request.\n\n"
    meta = (f"\n\n---\n*Rules in force on {a.as_of}"
            + (f", compared with {a.compare_to}" if a.compare_to else "")
            + f" · {a.seconds}s · ${a.cost_usd:.4f} · {a.model}*")
    cites = "\n\n".join(f"**[{c.n}] [{c.cite}]({c.url})** · {c.version}\n\n> {c.quote}" for c in a.citations)
    return head + text + meta, cites or "_No citations._"


EXAMPLES = [
    ["How soon must a creditor tell an applicant it was denied credit?", "", ""],
    ["Is the finance charge on a car loan treated as accurate if it is a little off?", "", ""],
    ["What is the dollar threshold for the large-loan exemption?", "2019-06-01", ""],
    ["What are the rules on overdraft credit for very large financial institutions?", "2024-06-01", ""],
    ["Can a lender ask about an applicant's marital status?", "", ""],
]

with gr.Blocks(title="reg-lens · cited answers on lending rules") as demo:
    gr.Markdown(
        "# reg-lens\nCited answers on **Regulation Z** (Truth in Lending) and **Regulation B** (Equal Credit "
        f"Opportunity), as the rules stood on any date from {FIRST}. Every sentence cites the paragraph it "
        "comes from. [Code and evaluation on GitHub](https://github.com/shobhitacharyagithub/reg-lens)."
    )
    with gr.Row():
        with gr.Column(scale=3):
            q = gr.Textbox(label="Question", lines=2,
                           placeholder="e.g. What must a lender disclose about the finance charge on a car loan?")
            with gr.Row():
                as_of = gr.Textbox(label="Rules in force on (YYYY-MM-DD, blank = today)", max_lines=1)
                compare = gr.Textbox(label="Compare with (optional)", max_lines=1)
                code = gr.Textbox(label="Access code", type="password", max_lines=1, visible=bool(ACCESS_CODE))
            with gr.Row():
                ask_btn = gr.Button("Ask", variant="primary")
                pass_btn = gr.Button("Show passages only (free)")
            gr.Examples(EXAMPLES, inputs=[q, as_of, compare])
            out = gr.Markdown()
        with gr.Column(scale=2):
            gr.Markdown("### Citations and sources")
            side = gr.Markdown("Cited paragraphs appear here, with links to the official eCFR text.")
    gr.Markdown(f"<small>Text from the official eCFR (ecfr.gov), public domain. Answers come from Claude and "
                f"can be wrong: check the cited text. Not legal advice. Demo limit: {DAILY_LIMIT} answers a day.</small>")

    ask_btn.click(ask, [q, as_of, compare, code], [out, side])
    pass_btn.click(passages, [q, as_of], [out, side])

if __name__ == "__main__":
    demo.queue(default_concurrency_limit=4).launch()
