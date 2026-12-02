"""Run mode: keeps real and synthetic data in separate databases.

demo  data/demo.duckdb, synthetic seed + MockProvider
live  data/live.duckdb, real data from RapidAPI

The UI switches mode at runtime by passing `m`; CLI tools use DATA_MODE from
.env (default demo). TRAIN_DATA_DIR moves the data folder (used by tests);
TRAIN_DB_PATH forces one specific file regardless of mode.
"""
from __future__ import annotations

import os
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ENV_FILE = ROOT / ".env"
MODES = ("demo", "live")


def mode(m: str | None = None) -> str:
    m = (m or os.environ.get("DATA_MODE") or "demo").strip().lower()
    if m not in MODES:
        raise ValueError(f"DATA_MODE must be one of {MODES}, got {m!r}")
    return m


def is_live(m: str | None = None) -> bool:
    return mode(m) == "live"


def db_path(m: str | None = None) -> str:
    if os.environ.get("TRAIN_DB_PATH"):
        return os.environ["TRAIN_DB_PATH"]
    data_dir = Path(os.environ.get("TRAIN_DATA_DIR") or ROOT / "data")
    return str(data_dir / f"{mode(m)}.duckdb")


def provider(m: str | None = None):
    """Live-status provider for the mode."""
    if is_live(m):
        from ingest.rapidapi import RapidApiIrctcProvider
        return RapidApiIrctcProvider()
    from ingest.provider import MockProvider
    return MockProvider()


def save_env(key: str, value: str, path: Path = ENV_FILE) -> None:
    """Set KEY=value in .env (gitignored) and in this process's environment."""
    if not re.fullmatch(r"[A-Z_][A-Z0-9_]*", key) or "\n" in value:
        raise ValueError("bad key or value")
    text = path.read_text() if path.exists() else ""
    line = f"{key}={value}"
    if re.search(rf"^{key}=.*$", text, flags=re.M):
        text = re.sub(rf"^{key}=.*$", lambda _: line, text, flags=re.M)
    else:
        text = text.rstrip("\n") + ("\n" if text else "") + line + "\n"
    path.write_text(text)
    os.environ[key] = value
