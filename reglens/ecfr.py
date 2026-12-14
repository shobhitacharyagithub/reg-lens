"""Download regulation text from the official eCFR API (ecfr.gov).

The eCFR "versioner" API serves every past version of a CFR part since 2017-01-01.
We list the dates on which each part changed, then download the full part as it
stood on each of those dates. Files are cached gzipped under data/raw/, so a
second run downloads only new versions.

The text is US government work and is in the public domain.
"""

from __future__ import annotations

import gzip
import json
import time
from pathlib import Path

import httpx

API = "https://www.ecfr.gov/api/versioner/v1"
HEADERS = {
    "User-Agent": "reg-lens/0.1 (open-source RAG demo)",
    "Accept-Encoding": "gzip",  # the API refuses uncompressed full-text responses
}
PAUSE_SECONDS = 0.5  # be polite to a public service


def _client() -> httpx.Client:
    return httpx.Client(headers=HEADERS, timeout=120, follow_redirects=True)


def list_versions(title: str, part: str, raw_dir: Path, refresh: bool = True) -> list[dict]:
    """Return the eCFR change list for one part (one entry per changed section)."""
    path = raw_dir / f"versions-{title}-{part}.json"
    if refresh or not path.exists():
        with _client() as c:
            r = c.get(f"{API}/versions/title-{title}.json", params={"part": part})
            r.raise_for_status()
            path.write_text(r.text)
    return json.loads(path.read_text())["content_versions"]


def change_dates(versions: list[dict], since: str) -> list[str]:
    """Distinct dates on which the part changed, on or after `since`.

    The first date returned is always `since` itself (or the first change date
    after it), so the earliest version in range is captured.
    """
    dates = sorted({v["date"] for v in versions})
    before = [d for d in dates if d <= since]
    after = [d for d in dates if d > since]
    start = [since] if before else []
    return start + after


def snapshot_path(raw_dir: Path, title: str, part: str, date: str) -> Path:
    return raw_dir / f"title-{title}-part-{part}-{date}.xml.gz"


def download_snapshot(title: str, part: str, date: str, raw_dir: Path) -> Path:
    """Download the full XML of a part as of `date`, unless already cached."""
    path = snapshot_path(raw_dir, title, part, date)
    if path.exists():
        return path
    with _client() as c:
        for attempt in range(4):
            r = c.get(f"{API}/full/{date}/title-{title}.xml", params={"part": part})
            if r.status_code in (429, 500, 502, 503, 504):
                time.sleep(2 ** attempt * 2)
                continue
            r.raise_for_status()
            break
        else:
            r.raise_for_status()
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(gzip.compress(r.content))
    tmp.rename(path)
    time.sleep(PAUSE_SECONDS)
    return path


def read_snapshot(path: Path) -> bytes:
    return gzip.decompress(path.read_bytes())


def ecfr_url(part: str, date: str | None, section: str | None = None,
             paragraph: str | None = None, appendix: str | None = None) -> str:
    """A link a reader can open to check the text on eCFR.

    date=None links to the current version; otherwise to the version on that date.
    """
    base = "https://www.ecfr.gov/current" if date is None else f"https://www.ecfr.gov/on/{date}"
    if section:
        url = f"{base}/title-12/part-{part}/section-{section}"
        if paragraph:
            url += f"#p-{section}{paragraph}"
        return url
    if appendix:
        return f"{base}/title-12/part-{part}/appendix-{appendix.replace(' ', '%20')}"
    return f"{base}/title-12/part-{part}"
