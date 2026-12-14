"""Load every version of the regulations into the store.

For each regulation we download the full text as it stood on each date it
changed, parse each snapshot into chunks, and turn the sequence of snapshots
into version ranges: a chunk version starts on the first date its text appears
and ends on the first date its text changes or disappears.
"""

from __future__ import annotations

from collections.abc import Callable

from . import ecfr
from .config import REGULATIONS, TITLE, Settings
from .parse import Chunk, parse_part
from .store import Store


def build_versions(snapshots: list[tuple[str, list[Chunk]]]) -> list[tuple[Chunk, str, str | None]]:
    """snapshots: [(date, chunks)] in date order -> [(chunk, valid_from, valid_to)]."""
    open_: dict[str, tuple[Chunk, str, str]] = {}  # key -> (chunk, hash, start)
    out: list[tuple[Chunk, str, str | None]] = []
    for date, chunks in snapshots:
        current = {c.key: c for c in chunks}
        for key in list(open_):
            chunk, h, start = open_[key]
            new = current.get(key)
            if new is None or new.content_hash() != h:
                out.append((chunk, start, date))
                del open_[key]
        for key, c in current.items():
            if key not in open_:
                open_[key] = (c, c.content_hash(), date)
    for chunk, _h, start in open_.values():
        out.append((chunk, start, None))
    out.sort(key=lambda r: (r[0].part, r[1], r[0].key))
    return out


def ingest(s: Settings, store: Store, log: Callable[[str], None] = print,
           parts: list[str] | None = None) -> dict:
    all_rows: list[tuple[Chunk, str, str | None]] = []
    stats: dict = {}
    for reg in REGULATIONS:
        if parts and reg.part not in parts:
            continue
        versions = ecfr.list_versions(TITLE, reg.part, s.raw_dir)
        dates = ecfr.change_dates(versions, s.since)
        log(f"{reg.short}: {len(dates)} versions from {dates[0]} to {dates[-1]}")
        snapshots = []
        for i, d in enumerate(dates, 1):
            path = ecfr.download_snapshot(TITLE, reg.part, d, s.raw_dir)
            chunks = parse_part(ecfr.read_snapshot(path), reg, s.chunk_max_tokens)
            snapshots.append((d, chunks))
            if i % 10 == 0 or i == len(dates):
                log(f"  parsed {i}/{len(dates)} ({d}: {len(chunks)} chunks)")
        rows = build_versions(snapshots)
        stats[reg.part] = {"versions": len(dates), "first": dates[0], "last": dates[-1],
                           "chunks_now": len(snapshots[-1][1]), "chunk_versions": len(rows)}
        log(f"  {len(snapshots[-1][1])} chunks in force today, {len(rows)} chunk versions overall")
        all_rows.extend(rows)
    n = store.replace_chunks(all_rows)
    store.set_meta("ingest_stats", str(stats))
    log(f"Stored {n} chunk versions. Run `reglens index` next.")
    return stats
