# reg-lens

**Cited answers on US lending rules, as they stood on any date since 2017.**

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://reg-lens.streamlit.app)
[![tests](https://github.com/shobhitacharyagithub/reg-lens/actions/workflows/tests.yml/badge.svg)](https://github.com/shobhitacharyagithub/reg-lens/actions/workflows/tests.yml)

**Live demo: [reg-lens.streamlit.app](https://reg-lens.streamlit.app).** Free to try, within a $0.25 daily
budget and 3 answers per visitor per day ("Show passages only" never calls Claude). The same page is
also embedded as a tab in a Salesforce lending app, through an iframe.

reg-lens is a retrieval-augmented generation (RAG) system over two consumer-lending regulations:
**Regulation Z** (Truth in Lending, 12 CFR 1026) and **Regulation B** (Equal Credit Opportunity,
12 CFR 1002), including their official interpretations. Ask a question in plain English or by
section number, pick a date, and get a short answer where every sentence links to the exact
paragraph it relies on, in the version that was in force on that date. If the rules don't answer
the question, it says so.

The point of the project is the engineering around the model: how the text is chunked, how
search finds the right paragraph, how answers stay grounded, and how all of that is measured.

A real answer (shortened; the full answer also covers the related commentary and the APR tolerance):

```
$ reglens ask "Is the finance charge on a car loan treated as accurate if it is a little off?"

Yes, within limits. A car loan is generally "other credit" (not secured by real property or a
dwelling), so the tolerance in § 1026.18(d)(2) applies.
- If the amount financed is $1,000 or less, the disclosed finance charge is treated as accurate
  if it is not more than $5 above or below the amount required to be disclosed.[1]
- If the amount financed is more than $1,000, it is treated as accurate if it is not more than
  $10 above or below the required amount.[1]
...
Not covered by this answer: The $100 understatement tolerance in § 1026.18(d)(1) applies to
mortgage loans, not ordinary car loans.

[1] § 1026.18(d)(2) (in force 2017-01-01 to today)
    https://www.ecfr.gov/on/2026-12-13/title-12/section-1026.18#p-1026.18(d)(2)
[2] Comment 18(d)(2)-1 (in force 2023-03-20 to today)
...
5.96s · $0.0190 · claude-sonnet-5-5
```

## Why this is a good RAG problem

| Problem | Why it is hard | What reg-lens does |
|---|---|---|
| People ask both "what does § 1026.18(d) say?" and "is a small error in the loan cost OK?" | Keyword search finds section numbers and defined terms; meaning-based search finds paraphrases. Neither does both. | **Hybrid search**: BM25 + vectors + a direct citation lookup, fused with reciprocal rank fusion, then a **reranker**. |
| The rules change. The large-loan exemption threshold was $57,200 in 2019 and $73,400 in 2026. | A normal index mixes old and new text and answers with whichever it finds first. | **Version-aware index**: every chunk has a validity range built from the official point-in-time API; search only sees text in force on the chosen date. "Compare with" shows what changed. |
| Answers must be checkable. | A paraphrase with a link to a 30-page section is not checkable. | **Paragraph-level citations**: each printed paragraph is its own citable block, so a citation points to e.g. § 1026.18(d)(2) and links to that paragraph on eCFR. |
| Many questions are outside these two rules (state usury limits, credit scores, HMDA). | Models tend to answer from memory. | The model may only use the passages given and must say "The loaded regulations do not answer this question." The evaluation scores this. |
| Regulation text is short paragraphs full of cross-references. | A paragraph like "(2) Other credit. In any other transaction…" means little on its own. | **Structure-aware chunking** with the heading path on every chunk, and optional **contextual retrieval** notes written by Claude. |

## How it works

```mermaid
flowchart LR
  A[eCFR versioner API<br/>every version since 2017] --> B[Parse XML<br/>sections · paragraphs · commentary]
  B --> C[Chunk versions<br/>valid_from → valid_to]
  C --> D[(SQLite<br/>FTS5 BM25 index)]
  C --> E[Voyage voyage-4<br/>embeddings]
  C -. optional .-> F[Claude Haiku 5.5<br/>context notes]
  F -.-> D & E
  Q[Question + date] --> G{Retrieve<br/>in force on date}
  D --> G
  E --> G
  G --> H[Citation lookup + BM25 + vectors<br/>reciprocal rank fusion]
  H --> I[Voyage rerank-3]
  I --> J[Claude Sonnet 5.5<br/>search_result blocks, citations on]
  J --> K[Answer with paragraph citations<br/>+ eCFR links for that date]
```

**1. Load every version.** The eCFR *versioner* API lists the dates each part changed (84 for
Reg Z, 24 for Reg B since 2017) and serves the full text as of any date. `reglens ingest`
downloads each version once (cached, gzipped) and parses it.

**2. Chunk by the regulation's own structure** ([`parse.py`](reglens/parse.py)).
- Sections are split at their lettered paragraphs: § 1026.18(d) *Finance charge* is one chunk.
  A long paragraph is split again at its numbered sub-paragraphs.
- The official commentary is split by its headings (comment 18(d)), and by comment number when long.
- Every printed paragraph keeps its exact citation, tracked through the nesting
  (d) → (d)(1) → (d)(1)(i) → (d)(1)(i)(A). This is harder than it looks: "(i)" is a letter after
  "(h)" but a roman numeral under "(1)", and a "(5)" after "(4)(ii)(B)" is a sibling of "(4)".
  The tests cover these cases.

**3. Version ranges** ([`ingest.py`](reglens/ingest.py)). Walking the snapshots in date order, a
chunk version starts on the first date its text appears and ends when the text changes. About
2,800 chunks are in force today (2,467 in Reg Z, 367 in Reg B); across all versions since 2017
there are 5,454.
Unchanged text is never re-embedded (embeddings are cached by content).

**4. Three text variants for the index** ([`index.py`](reglens/index.py)), compared in the evaluation:
`raw` (paragraph text only), `path` (heading path + text) and `contextual` (a one or two
sentence note from Claude Haiku that situates the chunk in its section, then heading path + text,
following Anthropic's *contextual retrieval* method).

**5. Retrieval** ([`search.py`](reglens/search.py)). Only chunk versions in force on the
chosen date are eligible. Three retrievers run: BM25 (SQLite FTS5), cosine similarity over
Voyage embeddings, and a citation lookup when the question names a section or comment.
Reciprocal rank fusion merges them; Voyage `rerank-3` re-orders the top 30; the top 8 go to Claude.

**6. Grounded answers** ([`answer.py`](reglens/answer.py)). Passages are sent as Claude
`search_result` blocks with citations enabled, one text block per paragraph. Claude's
citations come back as block ranges, which map to exact paragraph citations and eCFR links
for the chosen date. Server-side refusal fallback is on.

## Evaluation

`eval/questions.jsonl` holds the test set. Every gold label is checked against the stored text
(`reglens eval check` confirms the gold paragraph exists on the question's date and contains an
evidence phrase), so the set can't silently drift from the corpus.

| Category | What it tests |
|---|---|
| plain | Plain-English questions that rarely use the regulation's own words |
| citation | Questions that name a section, e.g. "Summarize § 1002.9(a)(1)" |
| commentary | Answers that live in the official interpretations, not the rule text |
| time | Questions answered differently depending on the date |
| not_covered | Questions the two rules don't answer; the right answer is to say so |

**Retrieval metrics** (no LLM calls): hit@k, recall@k and MRR against the gold paragraphs.
**Answer metrics**: correctness against reference key points (graded by Claude Haiku 5.5),
faithfulness (share of cited sentences the cited text supports, also graded), whether the answer
cites a gold paragraph (checked in code), and whether it abstains when it should (checked in code),
plus cost and latency per question.

### Results

<!-- RESULTS:START -->
Corpus: 5,454 chunk versions from 2017-01-01 to today (2,834 in force on 2026-12-13; latest text change 2026-07-21). Test set: 65 questions.

**Retrieval (top passages vs gold paragraphs)**

| Setup | hit@1 | hit@3 | hit@5 | recall@8 | mrr |
|---|---|---|---|---|---|
| bm25 · raw | 0.12 | 0.23 | 0.26 | 0.34 | 0.19 |
| vector · raw | 0.44 | 0.67 | 0.72 | 0.78 | 0.57 |
| hybrid · raw | 0.33 | 0.47 | 0.60 | 0.60 | 0.44 |
| hybrid_rerank · raw | 0.72 | 0.86 | 0.88 | 0.90 | 0.79 |
| bm25 · path | 0.16 | 0.25 | 0.26 | 0.35 | 0.22 |
| vector · path | 0.46 | 0.70 | 0.77 | 0.81 | 0.59 |
| hybrid · path | 0.35 | 0.51 | 0.70 | 0.70 | 0.48 |
| hybrid_rerank · path | 0.74 | 0.91 | 0.93 | 0.96 | 0.83 |
| bm25 · contextual | 0.26 | 0.40 | 0.46 | 0.53 | 0.35 |
| vector · contextual | 0.47 | 0.68 | 0.82 | 0.82 | 0.61 |
| hybrid · contextual | 0.47 | 0.61 | 0.74 | 0.81 | 0.58 |
| hybrid_rerank · contextual | 0.72 | 0.91 | 0.93 | 0.96 | 0.82 |

**Answers (Claude Sonnet 5.5, graded by Claude Haiku 5.5)**

| Setup | correct | faithful | cites_gold | abstain_ok | abstained_wrongly | hit@8 | cost | seconds |
|---|---|---|---|---|---|---|---|---|
| hybrid_rerank · path | 0.98 | 0.98 | 0.96 | 1.00 | 0.00 | 0.96 | $0.0222 | 4.9s |
<!-- RESULTS:END -->

Columns: hit@k = a gold paragraph is in the top k; mrr = mean of 1/rank of the first gold paragraph;
correct = graded against reference key points (1, 0.5 or 0); faithful = share of cited sentences the
cited text supports; cites_gold = the answer cites a gold paragraph; abstain_ok = says "not covered"
when it should (8 questions); abstained_wrongly = says "not covered" when it shouldn't.
Variants: raw = paragraph text, path = heading path + text, contextual = Claude-written context note + path + text.

### What the numbers say

- **The reranker does the most work.** It takes hit@1 from 0.35–0.47 to 0.72–0.74 and hit@5 to 0.93.
  If you add one thing to a RAG pipeline, add a reranker.
- **Plain fusion can hurt.** Reciprocal rank fusion with equal weights scored *below* vector search
  alone (hit@5 0.70 vs 0.77 on `path`). Most questions are in plain English, so BM25 is weak
  (hit@5 0.26) and drags the fused list down. Fusion still earns its place: section-number lookups
  and exact terms come through it, and the reranker recovers the ordering.
- **Contextual retrieval helps the first-stage retrievers, not the final result.** Claude-written
  context notes nearly doubled BM25 (hit@5 0.26 → 0.46) and lifted vector search (0.77 → 0.82), but
  after reranking every variant lands at 0.93. Here the cheap heading path gives the same end result
  as about $5 of context notes. Without a reranker, the notes would be worth it.
- **Headings are free and help.** `path` beats `raw` at every stage.
- **Answers are grounded.** 98% correct, 98% of cited sentences supported, all 8 out-of-scope questions
  declined (including two that are only out of scope *on the chosen date*), and none declined wrongly.
- **Date-aware retrieval works.** The large-loan threshold questions return $57,200 for 2019 and
  $69,500 for 2024, and § 1026.62 (overdraft credit) is "not covered" before October 2025.

**Errors, read by hand** (`eval/results/answers-hybrid_rerank-path.json`):
- *Retrieval miss (z05).* For "fees for paying late", the rule text § 1026.18(l) was not in the top 8;
  the commentary was. The answer said the rule text was not in its results instead of inventing it.
- *Grader error (t02).* The answer gave the right threshold ($69,500 for 2024) but was scored 0.5.
  The grader is a small model; treat differences of one or two questions as noise.
- *Faithfulness flags* are mostly small extensions from neighbouring paragraphs, e.g. adding the
  mortgage-loan tolerance to an answer about irregular transactions.

The test set is small (65 questions, 57 with gold paragraphs), so one question is about 1.5–1.8 points.

**What this cost to produce:** context notes for 5,399 chunk texts $5.30 (one time, Claude Haiku 5.5);
embeddings and reranking $0 (inside Voyage's free tokens); the answer evaluation $1.48
(Claude Sonnet 5.5 answers $1.44 + Claude Haiku 5.5 grading $0.03).

## Quick start

Requires Python 3.10+.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env        # then put your own keys in .env
set -a; source .env; set +a
```

Keys: an Anthropic API key for answers, and a Voyage AI key for embeddings and reranking
(Voyage gives every account 200 million free tokens on these models, far more than this project uses).
Keyword search, the parser, the tests and `eval check` run without any key.

```bash
reglens ingest                         # download every version since 2017 (~10 min, cached)
reglens index --variant path           # BM25 + Voyage embeddings
reglens ask "How soon must a lender notify an applicant of a denial?"
reglens ask "What is the TILA exemption threshold for large loans?" --as-of 2019-06-01
reglens ask "What is the TILA exemption threshold for large loans?" --compare-to 2019-06-01
reglens history "1026.SuppI.3(b)"      # every version of a paragraph
reglens serve                          # web page on http://127.0.0.1:8000
pytest -q
```

Contextual retrieval and the full evaluation:

```bash
reglens contexts            # shows the estimated cost; add --yes to run
reglens index --variant all
reglens eval check
reglens eval retrieval --variants raw,path,contextual
reglens eval answers --yes                      # full pipeline
reglens eval answers --modes bm25 --yes         # baseline for comparison
```

## Public demo on Streamlit Community Cloud

`streamlit_app.py` runs the same engine as a public web page, protected against runaway spending:

- **Daily budget:** a hard cap on Claude + Voyage spend per day (default $0.25). Before each answer the app holds back $0.06 and then records the real cost, which it shows under every answer (about 2–3 cents).
- **Per-visitor limits:** 3 answers per visitor per day and 3 per visit. "Show passages only" never calls Claude and stays free.
- **Repeat questions are free:** an answer already given (same question and dates) is shown again without a new Claude call.
- The counters reset when the app restarts, so also set a monthly **spend limit in the Claude Console**; that limit holds no matter what.

The app needs only the "path" search variant, so `python scripts/build_lite_db.py` builds a 38 MB copy of the database (`build/reglens-lite.db.gz`). It is attached to the GitHub release `data-v1`, and the app downloads and checks it on first start.

It runs at https://reg-lens.streamlit.app. To deploy your own copy: sign in at share.streamlit.io with GitHub, choose **Create app**, pick this repository, branch `main` and main file `streamlit_app.py`, set Python 3.12 under **Advanced settings**, and paste your keys into **Secrets** in the form shown in `.streamlit/secrets.toml.example`. To embed the page in an iframe (for example in Salesforce), add `?embed=true` to the app's address.

## Cost

| Step | Model | Rough cost |
|---|---|---|
| Embeddings, all versions, one variant | Voyage voyage-4 ($0.06 per million tokens) | under $1; inside the free tier |
| Context notes, all 5,399 chunk texts (one time) | Claude Haiku 5.5 | $5.30 measured; `reglens contexts` prints an estimate first and takes `--budget` |
| One answer | Claude Sonnet 5.5 ($2 / $10 per million tokens) | 2.2 cents on average, about 5 seconds |
| One full answer evaluation (65 questions, with grading) | Sonnet 5.5 + Haiku 5.5 | $1.48 measured |

The web app has a daily question cap (`RL_DAILY_QUESTION_LIMIT`, default 200) for public demos.

## Design choices and trade-offs

- **SQLite instead of a vector database.** A few thousand chunks fit in memory; FTS5 gives BM25
  for free; the project runs with `pip install` and no server. The store is one module, so moving
  to Postgres + pgvector is contained.
- **Paragraph-sized chunks, not fixed windows.** Regulation paragraphs are the unit people cite.
  Fixed windows would cut definitions in half and break citations.
- **Citations from the API, not from the prompt.** Asking a model to write "[§ 1026.18(d)]" invites
  made-up citations. Claude's citations feature returns the exact blocks used, which map back
  to paragraphs in code.
- **Gold labels as key prefixes.** A question's gold is "1026.18(d)", and a chunk for the whole
  paragraph or a sub-paragraph both count. This keeps labels stable when chunk sizes change.

## Limitations

- Only Reg Z and Reg B; no statutes, agency guidance or state law.
- Model forms and tables in appendices are mostly images in the source and are not searchable.
- The judge is a model; spot-check graded answers in `eval/results/` before trusting small differences.
- Not legal advice.

## Data and license

Regulation text comes from the [eCFR](https://www.ecfr.gov) (Office of the Federal Register), a US
government work in the public domain. Code is MIT licensed.
