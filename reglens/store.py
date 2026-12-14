"""SQLite storage: chunk versions, keyword index (FTS5 / BM25) and vector cache.

Why SQLite: the whole corpus is a few thousand chunks, so a single file with
SQLite's built-in BM25 full-text search plus an in-memory NumPy matrix for
vectors is fast enough, and anyone can clone the repo and run it without a
database server. The search code only talks to this module, so swapping in
Postgres + pgvector later is a contained change.

Versioning: each row in `chunks` is one *version* of a chunk, valid from
`valid_from` (inclusive) to `valid_to` (exclusive; NULL = still in force).
"""

from __future__ import annotations

import hashlib
import sqlite3
from collections.abc import Iterable
from pathlib import Path

import numpy as np

from .parse import Chunk

VARIANTS = ("raw", "path", "contextual")

SCHEMA = """
CREATE TABLE IF NOT EXISTS chunks (
    id INTEGER PRIMARY KEY,
    key TEXT NOT NULL,
    part TEXT NOT NULL,
    kind TEXT NOT NULL,
    section TEXT NOT NULL,
    hash TEXT NOT NULL,
    valid_from TEXT NOT NULL,
    valid_to TEXT,
    data TEXT NOT NULL,
    UNIQUE (key, valid_from)
);
CREATE INDEX IF NOT EXISTS chunks_key ON chunks (key);
CREATE INDEX IF NOT EXISTS chunks_hash ON chunks (hash);

-- Context notes written by Claude for contextual retrieval, cached by chunk hash.
CREATE TABLE IF NOT EXISTS contexts (
    hash TEXT PRIMARY KEY,
    model TEXT NOT NULL,
    context TEXT NOT NULL
);

-- Embedding cache keyed by the exact text embedded, so re-running is free.
CREATE TABLE IF NOT EXISTS embeddings (
    text_hash TEXT NOT NULL,
    model TEXT NOT NULL,
    vector BLOB NOT NULL,
    PRIMARY KEY (text_hash, model)
);

CREATE TABLE IF NOT EXISTS meta (k TEXT PRIMARY KEY, v TEXT);
"""


def text_hash(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:32]


class Store:
    def __init__(self, path: Path):
        self.path = path
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(SCHEMA)
        for v in VARIANTS:
            self.db.execute(
                f"CREATE VIRTUAL TABLE IF NOT EXISTS fts_{v} USING fts5("
                "body, tokenize = 'porter unicode61')")

    # ------------------------------------------------------------ versions

    def replace_chunks(self, rows: Iterable[tuple[Chunk, str, str | None]]) -> int:
        """Replace all chunk versions. rows = (chunk, valid_from, valid_to)."""
        with self.db:
            self.db.execute("DELETE FROM chunks")
            for v in VARIANTS:
                self.db.execute(f"DELETE FROM fts_{v}")
            n = 0
            for chunk, start, end in rows:
                self.db.execute(
                    "INSERT INTO chunks (key, part, kind, section, hash, valid_from, valid_to, data) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    (chunk.key, chunk.part, chunk.kind, chunk.section, chunk.content_hash(),
                     start, end, chunk.to_json()))
                n += 1
        return n

    def all_rows(self) -> list[sqlite3.Row]:
        return self.db.execute("SELECT * FROM chunks ORDER BY id").fetchall()

    def row(self, rid: int) -> sqlite3.Row:
        return self.db.execute("SELECT * FROM chunks WHERE id = ?", (rid,)).fetchone()

    def rows_by_key(self, key: str) -> list[sqlite3.Row]:
        return self.db.execute(
            "SELECT * FROM chunks WHERE key = ? ORDER BY valid_from", (key,)).fetchall()

    def find_keys(self, prefix: str) -> list[str]:
        return [r[0] for r in self.db.execute(
            "SELECT DISTINCT key FROM chunks WHERE key = ? OR key LIKE ? OR key LIKE ? ORDER BY key",
            (prefix, prefix + "(%", prefix + "#%"))]

    def ids_in_force(self, as_of: str) -> set[int]:
        return {r[0] for r in self.db.execute(
            "SELECT id FROM chunks WHERE valid_from <= ? AND (valid_to IS NULL OR valid_to > ?)",
            (as_of, as_of))}

    def date_range(self) -> tuple[str, str]:
        r = self.db.execute("SELECT MIN(valid_from), MAX(valid_from) FROM chunks").fetchone()
        return r[0], r[1]

    def set_meta(self, k: str, v: str) -> None:
        with self.db:
            self.db.execute("INSERT OR REPLACE INTO meta VALUES (?, ?)", (k, v))

    def get_meta(self, k: str, default: str = "") -> str:
        r = self.db.execute("SELECT v FROM meta WHERE k = ?", (k,)).fetchone()
        return r[0] if r else default

    # ------------------------------------------------------------ contexts

    def contexts(self) -> dict[str, str]:
        return {r[0]: r[1] for r in self.db.execute("SELECT hash, context FROM contexts")}

    def save_context(self, h: str, model: str, context: str) -> None:
        with self.db:
            self.db.execute("INSERT OR REPLACE INTO contexts VALUES (?, ?, ?)", (h, model, context))

    # ------------------------------------------------------------ keyword index

    def fill_fts(self, variant: str, texts: dict[int, str]) -> None:
        with self.db:
            self.db.execute(f"DELETE FROM fts_{variant}")
            self.db.executemany(f"INSERT INTO fts_{variant} (rowid, body) VALUES (?, ?)",
                                list(texts.items()))

    def fts_count(self, variant: str) -> int:
        return self.db.execute(f"SELECT COUNT(*) FROM fts_{variant}").fetchone()[0]

    def bm25(self, variant: str, match: str, limit: int) -> list[tuple[int, float]]:
        """Rows ranked by BM25. Lower bm25() is better in SQLite, so we negate it."""
        try:
            rows = self.db.execute(
                f"SELECT rowid, -bm25(fts_{variant}) AS s FROM fts_{variant} "
                f"WHERE fts_{variant} MATCH ? ORDER BY s DESC LIMIT ?", (match, limit)).fetchall()
        except sqlite3.OperationalError:
            return []
        return [(r[0], r[1]) for r in rows]

    # ------------------------------------------------------------ vectors

    def cached_vectors(self, model: str, hashes: Iterable[str]) -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {}
        hs = list(hashes)
        for i in range(0, len(hs), 900):
            part = hs[i:i + 900]
            q = f"SELECT text_hash, vector FROM embeddings WHERE model = ? AND text_hash IN ({','.join('?' * len(part))})"
            for h, blob in self.db.execute(q, [model, *part]):
                out[h] = np.frombuffer(blob, dtype=np.float32)
        return out

    def save_vectors(self, model: str, items: dict[str, list[float]]) -> None:
        with self.db:
            self.db.executemany(
                "INSERT OR REPLACE INTO embeddings VALUES (?, ?, ?)",
                [(h, model, np.asarray(v, dtype=np.float32).tobytes()) for h, v in items.items()])
