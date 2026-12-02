"""Live running-status providers.

LiveStatusProvider is the interface. MockProvider produces synthetic status for
development and tests; a real API adapter is added in build step 5.
"""
from __future__ import annotations

import hashlib
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta


class ProviderError(Exception):
    """Live source unavailable, timed out, or returned something unusable."""


@dataclass
class StationStatus:
    station_code: str
    seq: int
    sched_arr: datetime
    actual_arr: datetime | None  # None = not reached yet
    delay_min: int | None


@dataclass
class LiveStatus:
    train_no: str
    run_date: str                       # ISO date of departure from origin
    last_station_code: str | None       # last station reached
    delay_min: int | None               # current delay at last station reached
    fetched_at: datetime
    source: str
    synthetic: bool
    stations: list[StationStatus] = field(default_factory=list)
    message: str | None = None          # provider's note, e.g. "Train hasn't started yet"

    def to_dict(self) -> dict:
        return asdict(self)


class LiveStatusProvider(ABC):
    name: str = "provider"

    @abstractmethod
    def get_status(self, train_no: str, run_date: str | None = None) -> LiveStatus:
        """Return the current status. Raise ProviderError on any failure."""


class MockProvider(LiveStatusProvider):
    """Deterministic fake live status. Always labelled synthetic."""

    name = "mock"

    def __init__(self, routes: dict[str, list[str]] | None = None, fail: bool = False,
                 now: datetime | None = None, leg_minutes: int = 150):
        if routes is None:
            from db.seed import ROUTES
            routes = {no: r for no, _n, r in ROUTES}
        self.routes = routes
        self.fail = fail
        self._now = now
        self.leg_minutes = leg_minutes

    def get_status(self, train_no: str, run_date: str | None = None) -> LiveStatus:
        if self.fail:
            raise ProviderError("mock provider configured to fail")
        route = self.routes.get(train_no)
        if route is None:
            raise ProviderError(f"unknown train {train_no}")
        now = self._now or datetime.now().replace(microsecond=0)
        dep = now - timedelta(minutes=self.leg_minutes * (len(route) - 1) // 2)
        # Deterministic per train+day so repeated calls agree.
        h = int(hashlib.sha256(f"{train_no}{dep.date()}".encode()).hexdigest(), 16)
        per_leg = h % 12
        stations, last, cur = [], None, None
        for seq, code in enumerate(route, start=1):
            sched = dep + timedelta(minutes=self.leg_minutes * (seq - 1))
            delay = per_leg * (seq - 1)
            actual = sched + timedelta(minutes=delay)
            reached = actual <= now
            stations.append(StationStatus(code, seq, sched, actual if reached else None,
                                          delay if reached else None))
            if reached:
                last, cur = code, delay
        return LiveStatus(train_no, dep.date().isoformat(), last, cur, now,
                          source=self.name, synthetic=True, stations=stations)
