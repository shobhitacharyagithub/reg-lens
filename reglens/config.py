"""Settings for reg-lens.

Every setting can be overridden with an environment variable that starts with RL_.
API keys are never stored here: the Anthropic and Voyage clients read
ANTHROPIC_API_KEY and VOYAGE_API_KEY from the environment themselves.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


@dataclass(frozen=True)
class Regulation:
    part: str  # CFR part number, e.g. "1026"
    short: str  # "Reg Z"
    name: str  # "Truth in Lending"


# The document set: two consumer-lending rules in Title 12 of the CFR.
REGULATIONS: tuple[Regulation, ...] = (
    Regulation("1026", "Reg Z", "Truth in Lending"),
    Regulation("1002", "Reg B", "Equal Credit Opportunity"),
)
TITLE = "12"


@dataclass(frozen=True)
class Settings:
    data_dir: Path = field(default_factory=lambda: Path(_env("RL_DATA_DIR", str(ROOT / "data"))))
    # Earliest point-in-time version to load. The eCFR API starts at 2017-01-01.
    since: str = field(default_factory=lambda: _env("RL_SINCE", "2017-01-01"))

    # Models (Claude for answers, grading and context notes; Voyage for embeddings and reranking).
    answer_model: str = field(default_factory=lambda: _env("RL_ANSWER_MODEL", "claude-sonnet-5-5"))
    judge_model: str = field(default_factory=lambda: _env("RL_JUDGE_MODEL", "claude-haiku-5-5"))
    context_model: str = field(default_factory=lambda: _env("RL_CONTEXT_MODEL", "claude-haiku-5-5"))
    embed_model: str = field(default_factory=lambda: _env("RL_EMBED_MODEL", "voyage-4"))
    rerank_model: str = field(default_factory=lambda: _env("RL_RERANK_MODEL", "rerank-3"))

    # Retrieval knobs.
    candidates: int = int(_env("RL_CANDIDATES", "50"))  # per retriever, before fusion
    rerank_pool: int = int(_env("RL_RERANK_POOL", "30"))  # fused results sent to the reranker
    top_k: int = int(_env("RL_TOP_K", "8"))  # passages given to Claude
    rrf_k: int = int(_env("RL_RRF_K", "60"))

    # Chunk size targets, in estimated tokens (about 4 characters each).
    chunk_max_tokens: int = int(_env("RL_CHUNK_MAX_TOKENS", "900"))

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def db_path(self) -> Path:
        return self.data_dir / "reglens.db"


# Prices in US dollars per million tokens, used only for the cost figures in reports.
# Check https://platform.claude.com/docs/en/about-claude/pricing and
# https://docs.voyageai.com/docs/pricing before relying on them.
PRICES = {
    "claude-sonnet-5-5": {"in": 2.00, "out": 10.00, "cache_read": 0.10},
    "claude-haiku-5-5": {"in": 0.10, "out": 0.50},  # cache reads estimated at 10% of input
    "claude-opus-5-5": {"in": 4.00, "out": 20.00, "cache_read": 0.20},
    "voyage-4": {"in": 0.06},
    "rerank-3": {"in": 0.05},
}


def settings() -> Settings:
    s = Settings()
    s.raw_dir.mkdir(parents=True, exist_ok=True)
    return s
