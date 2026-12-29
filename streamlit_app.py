"""reg-lens as a public Streamlit app (Streamlit Community Cloud, or any machine).

Same engine as the FastAPI page and the Gradio app: date-aware hybrid search with
reranking, and Claude answers that cite the paragraph behind each sentence.

Keys: ANTHROPIC_API_KEY and VOYAGE_API_KEY, from Streamlit secrets (on Streamlit
Cloud: App settings > Secrets) or environment variables. Never commit them.

Spending protection, all adjustable as secrets or environment variables:
  RL_DAILY_BUDGET_USD    hard cap on Claude + Voyage spend per day (default 0.25)
  RL_ANSWERS_PER_VISITOR answers per visitor (IP address) per day (default 3)
  RL_ANSWERS_PER_SESSION answers per browser session (default 3)
  RL_SEARCHES_PER_DAY    free passage searches per day, whole app (default 150)
  RL_RESERVE_USD         amount held back before each answer (default 0.06)
The counters live in a small file and reset when the app restarts, so also set a
monthly spend limit in the Claude Console: that is the limit that can never be missed.

Data: uses data/reglens.db if it exists (local runs). Otherwise it downloads the
small hosted copy (scripts/build_lite_db.py) from RL_DB_URL and checks RL_DB_SHA256.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import shutil
import tempfile
import threading
import urllib.request
from datetime import date, datetime, timezone
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent
DEFAULT_DB_URL = ("https://github.com/shobhitacharyagithub/reg-lens/releases/download/"
                  "data-v1/reglens-lite.db.gz")
DEFAULT_DB_SHA256 = "61915b6a51550489fa2bfaaa79cea1e9c0711eadff6ce204144f8291686a66ba"

st.set_page_config(page_title="reg-lens · cited answers on lending rules", page_icon="⚖️", layout="wide")


# ---------------------------------------------------------------- settings and keys

def _secret(name: str, default: str = "") -> str:
    """Environment variable first, then Streamlit secrets, then the default."""
    if os.environ.get(name):
        return os.environ[name]
    try:
        value = st.secrets.get(name)
    except Exception:  # no secrets file: a local run with environment variables
        value = None
    return str(value) if value not in (None, "") else default


for _key in ("ANTHROPIC_API_KEY", "VOYAGE_API_KEY"):
    if not os.environ.get(_key) and _secret(_key):
        os.environ[_key] = _secret(_key)  # the Anthropic and Voyage clients read these

DAILY_BUDGET = float(_secret("RL_DAILY_BUDGET_USD", "0.25"))
PER_VISITOR = int(_secret("RL_ANSWERS_PER_VISITOR", "3"))
PER_SESSION = int(_secret("RL_ANSWERS_PER_SESSION", "3"))
SEARCHES_PER_DAY = int(_secret("RL_SEARCHES_PER_DAY", "150"))
RESERVE = float(_secret("RL_RESERVE_USD", "0.06"))
STATE_FILE = Path(_secret("RL_STATE_DIR", str(Path(tempfile.gettempdir()) / "reglens-state"))) / "spend.json"


# ---------------------------------------------------------------- data

def _prepare_db() -> Path:
    """Return a data folder that holds reglens.db, downloading the hosted copy if needed."""
    local = ROOT / "data" / "reglens.db"
    if local.exists() and not _secret("RL_FORCE_DOWNLOAD"):
        return local.parent
    folder = Path(tempfile.gettempdir()) / "reglens-data"
    db = folder / "reglens.db"
    if db.exists():
        return folder
    folder.mkdir(parents=True, exist_ok=True)
    url = _secret("RL_DB_URL", DEFAULT_DB_URL)
    want = _secret("RL_DB_SHA256", DEFAULT_DB_SHA256).lower()
    gz = folder / "download.db.gz"
    with urllib.request.urlopen(url, timeout=120) as r, open(gz, "wb") as f:
        shutil.copyfileobj(r, f)
    got = hashlib.sha256(gz.read_bytes()).hexdigest()
    if got != want:
        gz.unlink(missing_ok=True)
        raise RuntimeError("The downloaded database does not match the expected checksum.")
    tmp = folder / "reglens.db.part"
    with gzip.open(gz, "rb") as g, open(tmp, "wb") as f:
        shutil.copyfileobj(g, f)
    tmp.rename(db)
    gz.unlink(missing_ok=True)
    return folder


@st.cache_resource(show_spinner="Loading the regulations (first visit after a restart takes about a minute)…")
def engine():
    os.environ["RL_DATA_DIR"] = str(_prepare_db())
    from reglens.answer import Answerer
    from reglens.config import settings
    from reglens.search import Retriever
    from reglens.store import Store

    s = settings()
    store = Store(s.db_path)
    retriever = Retriever(s, store)
    retriever._matrix("path")  # load the vectors now, not on the first question
    return {"s": s, "store": store, "retriever": retriever, "answerer": Answerer(s, retriever),
            "lock": threading.Lock(), "cache": {}, "range": store.date_range()}


# ---------------------------------------------------------------- spending guard

_guard_lock = threading.Lock()


def _today() -> str:
    return datetime.now(timezone.utc).date().isoformat()


def _load_state() -> dict:
    try:
        state = json.loads(STATE_FILE.read_text())
    except (OSError, ValueError):
        state = {}
    if state.get("day") != _today():
        state = {"day": _today(), "usd": 0.0, "answers": 0, "searches": 0, "visitors": {}}
    return state


def _save_state(state: dict) -> None:
    STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
    tmp = STATE_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(state))
    tmp.replace(STATE_FILE)


def _visitor() -> str:
    """Best-effort visitor id: the first address in X-Forwarded-For, else the connection IP."""
    try:
        fwd = st.context.headers.get("X-Forwarded-For", "")
        ip = fwd.split(",")[0].strip() or st.context.ip_address or "local"
    except Exception:
        ip = "local"
    return hashlib.sha256(ip.encode()).hexdigest()[:16]  # store a hash, not the address


def reserve_answer() -> str | None:
    """Hold back RESERVE dollars for one answer. Returns a reason if it is not allowed."""
    if st.session_state.get("answers", 0) >= PER_SESSION:
        return f"This demo allows {PER_SESSION} answers per visit. 'Show passages only' still works."
    with _guard_lock:
        state = _load_state()
        v = _visitor()
        if state["visitors"].get(v, 0) >= PER_VISITOR:
            return f"This demo allows {PER_VISITOR} answers per visitor per day. 'Show passages only' still works."
        if state["usd"] + RESERVE > DAILY_BUDGET:
            return "Today's budget for this demo is used up. Try again tomorrow; 'Show passages only' still works."
        state["usd"] += RESERVE
        state["answers"] += 1
        state["visitors"][v] = state["visitors"].get(v, 0) + 1
        _save_state(state)
    st.session_state["answers"] = st.session_state.get("answers", 0) + 1
    return None


def reserve_search() -> str | None:
    with _guard_lock:
        state = _load_state()
        if state["searches"] >= SEARCHES_PER_DAY or state["usd"] + 0.001 > DAILY_BUDGET:
            return "Today's free searches for this demo are used up. Try again tomorrow."
        state["searches"] += 1
        _save_state(state)
    return None


def settle(reserved: float, actual: float) -> None:
    """Replace the amount held back with what the request really cost."""
    with _guard_lock:
        state = _load_state()
        state["usd"] = max(0.0, state["usd"] - reserved + actual)
        _save_state(state)


def voyage_cost(before: dict, after: dict, s) -> float:
    from reglens.config import PRICES
    emb = after["embed_tokens"] - before["embed_tokens"]
    rr = after["rerank_tokens"] - before["rerank_tokens"]
    return (emb * PRICES[s.embed_model]["in"] + rr * PRICES[s.rerank_model]["in"]) / 1e6


# ---------------------------------------------------------------- page

E = engine()
FIRST, _LAST = E["range"]
st.title("reg-lens")
st.markdown(
    "Cited answers on **Regulation Z** (Truth in Lending) and **Regulation B** (Equal Credit Opportunity), "
    f"as the rules stood on any date from {FIRST}. Every sentence cites the paragraph it comes from. "
    "[Code and evaluation on GitHub](https://github.com/shobhitacharyagithub/reg-lens)."
)

EXAMPLES = {
    "": ("", None),
    "How soon must a creditor tell an applicant it was denied credit?": ("", None),
    "Is the finance charge on a car loan treated as accurate if it is a little off?": ("", None),
    "What is the dollar threshold for the large-loan exemption? (rules on 2019-06-01)": ("2019-06-01", None),
    "Can a lender ask about an applicant's marital status?": ("", None),
}
pick = st.selectbox("Try an example, or type your own question below", list(EXAMPLES), index=0)
example_q = pick.split(" (rules on")[0]
example_date = EXAMPLES[pick][0]

with st.form("ask"):
    question = st.text_area("Question", value=example_q, max_chars=1000, height=90,
                            placeholder="e.g. What must a lender disclose about the finance charge on a car loan?")
    c1, c2 = st.columns(2)
    min_d, today = date.fromisoformat(FIRST), date.today()
    as_of = c1.date_input("Rules in force on", value=date.fromisoformat(example_date) if example_date else today,
                          min_value=min_d, max_value=today)
    compare_on = c2.checkbox("Compare with an earlier date")
    compare_to = c2.date_input("Earlier date", value=date(2019, 1, 1), min_value=min_d, max_value=today,
                               label_visibility="collapsed")
    b1, b2 = st.columns(2)
    do_ask = b1.form_submit_button("Ask", type="primary", use_container_width=True)
    do_search = b2.form_submit_button("Show passages only (free)", use_container_width=True)


def show_answer(a) -> None:
    if a.refused:
        st.warning("Claude declined this request.")
    if a.not_covered:
        st.info("The loaded regulations don't answer this. reg-lens says so rather than guessing.")
    text = "".join(seg["text"] + "".join(f" **[{n}]**" for n in seg["cites"]) for seg in a.segments)
    left, right = st.columns([3, 2])
    left.markdown(text)
    with right:
        st.subheader("Citations")
        for c in a.citations:
            st.markdown(f"**[{c.n}] [{c.cite}]({c.url})** · {c.version}")
            st.caption(c.quote)
        if not a.citations:
            st.caption("No citations.")


def show_passages(hits, as_of_s: str) -> None:
    st.caption(f"Passages only, no Claude call. Rules in force on {as_of_s}.")
    for i, h in enumerate(hits, 1):
        with st.expander(f"{i}. {h.chunk.title} · in force {h.valid_from} → {h.valid_to or 'today'}"):
            st.caption(h.chunk.heading)
            st.write(h.chunk.text[:1500] + ("…" if len(h.chunk.text) > 1500 else ""))


if do_ask or do_search:
    q = question.strip()
    as_of_s = as_of.isoformat()
    cmp_s = compare_to.isoformat() if compare_on and compare_to < as_of else None
    if not q:
        st.error("Type a question first.")
    elif do_search:
        reason = reserve_search()
        if reason:
            st.warning(reason)
        else:
            with st.spinner("Searching…"), E["lock"]:
                before = dict(E["retriever"].usage)
                hits = E["retriever"].search(q, mode="hybrid_rerank", variant="path", as_of=as_of_s)
                cost = voyage_cost(before, E["retriever"].usage, E["s"])
            settle(0.0, cost)
            show_passages(hits, as_of_s)
    else:
        key = (q.lower(), as_of_s, cmp_s)
        cached = E["cache"].get(key)
        if cached:
            show_answer(cached)
            st.caption(f"Rules in force on {cached.as_of}" + (f", compared with {cmp_s}" if cmp_s else "")
                       + " · this question was answered earlier, so it cost nothing this time.")
        else:
            reason = reserve_answer()
            if reason:
                st.warning(reason)
            else:
                cost, a = RESERVE, None
                try:
                    with st.spinner("Searching the regulations and writing a cited answer…"), E["lock"]:
                        before = dict(E["retriever"].usage)
                        a, _ = E["answerer"].answer(q, as_of=as_of_s, compare_to=cmp_s,
                                                    mode="hybrid_rerank", variant="path")
                        vcost = voyage_cost(before, E["retriever"].usage, E["s"])
                    cost = a.cost_usd + vcost
                finally:
                    settle(RESERVE, cost)  # on an error the reserve stays counted, to be safe
                if len(E["cache"]) > 300:
                    E["cache"].clear()
                E["cache"][key] = a
                show_answer(a)
                st.caption(f"Rules in force on {a.as_of}" + (f", compared with {cmp_s}" if cmp_s else "")
                           + f" · {a.seconds}s · cost of this answer ${cost:.4f} "
                           f"(Claude ${a.cost_usd:.4f} + Voyage ${vcost:.5f}) · {a.model}")

state = _load_state()
left = max(0.0, DAILY_BUDGET - state["usd"])
st.divider()
st.caption(
    f"Demo limits: {PER_VISITOR} answers per visitor per day, daily budget ${DAILY_BUDGET:.2f} "
    f"(${left:.2f} left today). Text from the official eCFR (ecfr.gov), public domain. Answers come from "
    "Claude and can be wrong: check the cited text. Not legal advice."
)
