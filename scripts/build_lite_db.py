"""Build a small copy of the database for hosted demos (Streamlit Community Cloud).

The full data/reglens.db holds three search variants and is about 150 MB. A hosted
demo uses only the "path" variant, so this keeps:
  - every chunk version (needed for dates and citations),
  - the path keyword index,
  - the path embeddings,
and drops the raw and contextual indexes, the other embeddings and the Claude
context notes. The result is gzipped to build/reglens-lite.db.gz, ready to attach
to a GitHub release, and its SHA-256 is printed for RL_DB_SHA256.

Usage: python scripts/build_lite_db.py
"""

from __future__ import annotations

import gzip
import hashlib
import shutil
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from reglens.config import settings  # noqa: E402
from reglens.index import variant_text  # noqa: E402
from reglens.parse import Chunk  # noqa: E402
from reglens.store import text_hash  # noqa: E402


def main() -> None:
    s = settings()
    src = s.db_path
    if not src.exists():
        sys.exit("data/reglens.db is missing: run reglens ingest and reglens index first")
    out_dir = ROOT / "build"
    out_dir.mkdir(exist_ok=True)
    lite = out_dir / "reglens-lite.db"
    lite.unlink(missing_ok=True)

    # Copy with SQLite's backup API, so the copy is consistent even if the source is open.
    with sqlite3.connect(src) as a, sqlite3.connect(lite) as b:
        a.backup(b)

    db = sqlite3.connect(lite)
    keep = set()
    for (data,) in db.execute("SELECT data FROM chunks"):
        keep.add(text_hash(variant_text(Chunk.from_json(data), "path", None)))
    with db:
        db.execute("DELETE FROM contexts")
        db.execute("DELETE FROM fts_raw")
        db.execute("DELETE FROM fts_contextual")
        db.execute("CREATE TEMP TABLE keep (h TEXT PRIMARY KEY)")
        db.executemany("INSERT INTO keep VALUES (?)", [(h,) for h in keep])
        db.execute("DELETE FROM embeddings WHERE model != ? OR text_hash NOT IN (SELECT h FROM keep)",
                   (s.embed_model,))
    n_vec = db.execute("SELECT COUNT(*) FROM embeddings").fetchone()[0]
    n_fts = db.execute("SELECT COUNT(*) FROM fts_path").fetchone()[0]
    db.execute("INSERT INTO fts_path(fts_path) VALUES ('optimize')")
    db.commit()
    db.execute("VACUUM")
    db.close()
    if n_vec < len(keep) or n_fts == 0:
        sys.exit(f"Incomplete: {n_vec} of {len(keep)} path vectors, {n_fts} keyword rows. Run reglens index first.")

    gz = out_dir / "reglens-lite.db.gz"
    with open(lite, "rb") as f, gzip.open(gz, "wb", compresslevel=9) as g:
        shutil.copyfileobj(f, g)
    sha = hashlib.sha256(gz.read_bytes()).hexdigest()
    print(f"{lite.name}: {lite.stat().st_size / 1e6:.1f} MB ({n_vec} vectors, {n_fts} keyword rows)")
    print(f"{gz.name}: {gz.stat().st_size / 1e6:.1f} MB")
    print(f"SHA-256: {sha}")


if __name__ == "__main__":
    main()
