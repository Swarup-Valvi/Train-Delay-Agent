"""Run mode: keeps real and synthetic data in separate databases.

DATA_MODE=demo (default)  data/demo.duckdb, synthetic seed + MockProvider
DATA_MODE=live            data/live.duckdb, real data from RapidAPI

TRAIN_DB_PATH overrides the database file (used by tests).
"""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODES = ("demo", "live")


def mode() -> str:
    m = (os.environ.get("DATA_MODE") or "demo").strip().lower()
    if m not in MODES:
        raise ValueError(f"DATA_MODE must be one of {MODES}, got {m!r}")
    return m


def is_live() -> bool:
    return mode() == "live"


def db_path() -> str:
    return os.environ.get("TRAIN_DB_PATH") or str(ROOT / "data" / f"{mode()}.duckdb")


def provider():
    """Live-status provider for the current mode."""
    if is_live():
        from ingest.rapidapi import RapidApiIrctcProvider
        return RapidApiIrctcProvider()
    from ingest.provider import MockProvider
    return MockProvider()
