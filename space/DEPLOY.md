# Putting reg-lens on a free Hugging Face Space

The `space/` folder holds a Gradio version of reg-lens for Hugging Face Spaces. Free personal
accounts can host up to 2 Gradio Spaces on ZeroGPU hardware, once the account is at least
30 days old and its email is verified. Check https://huggingface.co/docs/hub/spaces-zerogpu
for current terms before you start.

## 1. Build the Space folder

```bash
./scripts/build_space.sh
```

This puts the app, the `reglens` package and the prebuilt database (about 145 MB) in
`build/space`. You need `data/reglens.db` first (`reglens ingest`, then `reglens index --variant path`).

## 2. Create the Space

On huggingface.co: **New Space**, name `reg-lens`, SDK **Gradio**, visibility **Public**.
In the Space's **Settings → Hardware**, choose **ZeroGPU**.

## 3. Add the keys (you, in the browser)

In **Settings → Variables and secrets**, add as **Secrets**:

- `ANTHROPIC_API_KEY`
- `VOYAGE_API_KEY`

Optional **Variables**: `RL_DAILY_QUESTION_LIMIT` (default 30) and, as a Secret,
`RL_ACCESS_CODE` (if set, "Ask" needs the code; "Show passages only" never costs anything).

## 4. Upload

Create a **write** access token under Settings → Access Tokens, then:

```bash
.venv/bin/pip install -U huggingface_hub
.venv/bin/hf auth login
.venv/bin/hf upload YOUR-HF-USERNAME/reg-lens build/space . --repo-type space
```

The Space builds for a few minutes, then runs at `https://YOUR-HF-USERNAME-reg-lens.hf.space`.

## 5. Show it in Salesforce

- Setup → **Trusted URLs**: add `https://YOUR-HF-USERNAME-reg-lens.hf.space` and tick **frame-src**.
- A Visualforce page with
  `<iframe src="https://YOUR-HF-USERNAME-reg-lens.hf.space" width="100%" height="900" frameborder="0"></iframe>`,
  added to a Lightning tab or page.

## Cost

Hosting is free. Every "Ask" spends your Claude credit (about 2 to 3 cents); the daily limit caps it.
Voyage search and reranking stay inside Voyage's free tokens.
