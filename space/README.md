---
title: reg-lens
emoji: ⚖️
colorFrom: indigo
colorTo: gray
sdk: gradio
sdk_version: 6.33.0
python_version: "3.12"
app_file: app.py
pinned: false
license: mit
short_description: Cited answers on US lending rules at any date since 2017
---

# reg-lens

Cited answers on Regulation Z (Truth in Lending) and Regulation B (Equal Credit Opportunity),
as the rules stood on any date since 2017. Hybrid search (keyword + Voyage embeddings + citation
lookup) with reranking, and Claude answers that cite the exact paragraph for every sentence.

Code, design notes and the evaluation: https://github.com/shobhitacharyagithub/reg-lens

Not legal advice. Answers can be wrong: check the cited text.
