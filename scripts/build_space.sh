#!/usr/bin/env bash
# Assemble the Hugging Face Space folder in build/space: the Gradio app, the reglens
# package and the prebuilt database. Run `reglens ingest` and `reglens index` first.
set -euo pipefail
cd "$(dirname "$0")/.."
test -f data/reglens.db || { echo "data/reglens.db is missing: run reglens ingest and reglens index first"; exit 1; }
rm -rf build/space && mkdir -p build/space/data
cp space/app.py space/README.md space/requirements.txt build/space/
rsync -a --exclude __pycache__ reglens build/space/
cp data/reglens.db build/space/data/
du -sh build/space
