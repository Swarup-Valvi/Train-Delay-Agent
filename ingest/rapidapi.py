"""Live status adapter for the "IRCTC" API on RapidAPI (host irctc1.p.rapidapi.com).

Endpoint: GET /api/v1/liveTrainStatus?trainNo=<no>&startDay=<days ago, 0 = today>
Auth:     X-RapidAPI-Key / X-RapidAPI-Host headers, key from RAPIDAPI_KEY in .env.

NOTE: the response parsing follows this API's published example and has not
been checked against a live response from this project. parse_response() is
deliberately tolerant and raises ProviderError rather than guessing when a
field it needs is missing. Check it with a real key before relying on it.
"""
from __future__ import annotations

import json
import os
import urllib.error
import urllib.parse
import urllib.request
from datetime import date, datetime, timedelta
from typing import Any

from ingest.provider import LiveStatus, LiveStatusProvider, ProviderError, StationStatus

DEFAULT_HOST = "irctc1.p.rapidapi.com"


def _first(d: dict, *keys, default=None):
    for k in keys:
        if d.get(k) not in (None, "", "-", "--"):
            return d[k]
    return default


def _to_int(v) -> int | None:
    try:
        return int(float(v))
    except (TypeError, ValueError):
        return None


def _hhmm(v) -> tuple[int, int] | None:
    if not isinstance(v, str) or ":" not in v:
        return None
    try:
        h, m = v.strip()[:5].split(":")
        return int(h), int(m)
    except ValueError:
        return None


class _Clock:
    """Turns successive HH:MM strings into datetimes, rolling over midnight."""

    def __init__(self, start: date):
        self.prev: datetime | None = None
        self.start = start

    def at(self, hm: tuple[int, int], day_offset: int | None = None) -> datetime:
        base = datetime.combine(self.start, datetime.min.time())
        if day_offset is not None:
            t = base + timedelta(days=day_offset, hours=hm[0], minutes=hm[1])
        else:
            t = base + timedelta(hours=hm[0], minutes=hm[1])
            while self.prev and t < self.prev - timedelta(hours=1):
                t += timedelta(days=1)
        self.prev = max(self.prev, t) if self.prev else t
        return t


def parse_response(body: dict[str, Any], train_no: str, fetched_at: datetime, source: str) -> LiveStatus:
    if not isinstance(body, dict) or body.get("status") is False:
        raise ProviderError(f"API returned an error: {body.get('message') if isinstance(body, dict) else body!r}")
    data = body.get("data")
    if not isinstance(data, dict):
        raise ProviderError("response has no 'data' object")

    start_s = _first(data, "train_start_date", "start_date")
    try:
        start = date.fromisoformat(str(start_s)[:10])
    except ValueError:
        raise ProviderError(f"unrecognised train_start_date {start_s!r}") from None

    prev = data.get("previous_stations") or []
    upcoming = data.get("upcoming_stations") or []
    sched_clock, act_clock = _Clock(start), _Clock(start)
    stations: list[StationStatus] = []
    for reached, rows in ((True, prev), (False, upcoming)):
        for row in rows:
            code = _first(row, "station_code", "stationCode")
            sta = _hhmm(_first(row, "sta", "std"))
            if not code or sta is None:
                continue  # non-stopping points / malformed rows
            day = _to_int(_first(row, "a_day", "day"))
            sched = sched_clock.at(sta, None if day is None else day - 1 if day >= 1 else day)
            delay = _to_int(_first(row, "arrival_delay", "delay")) if reached else None
            actual = None
            if reached:
                eta = _hhmm(_first(row, "eta", "ata"))
                if eta is not None:
                    actual = act_clock.at(eta)
                elif delay is not None:
                    actual = sched + timedelta(minutes=delay)
                if delay is None and actual is not None:
                    delay = int((actual - sched).total_seconds() // 60)
            stations.append(StationStatus(code, len(stations) + 1, sched, actual, delay))

    if not stations:
        raise ProviderError("response contained no stations")
    reached = [s for s in stations if s.actual_arr is not None]
    last = reached[-1] if reached else None
    current_delay = _to_int(_first(data, "delay")) if last is None else last.delay_min
    return LiveStatus(
        train_no=str(_first(data, "train_number", default=train_no)),
        run_date=start.isoformat(),
        last_station_code=_first(data, "current_station_code") or (last.station_code if last else None),
        delay_min=current_delay,
        fetched_at=fetched_at,
        source=source,
        synthetic=False,
        stations=stations,
    )


class RapidApiIrctcProvider(LiveStatusProvider):
    name = "rapidapi-irctc"

    def __init__(self, api_key: str | None = None, host: str | None = None, timeout: float = 10.0):
        self.api_key = api_key if api_key is not None else os.environ.get("RAPIDAPI_KEY", "")
        self.host = host or os.environ.get("RAPIDAPI_HOST", DEFAULT_HOST)
        self.timeout = timeout
        self.last_meta: dict[str, Any] = {}  # train name etc. from the last response

    def _fetch(self, train_no: str, start_day: int) -> dict:
        if not self.api_key:
            raise ProviderError("RAPIDAPI_KEY is not set")
        qs = urllib.parse.urlencode({"trainNo": train_no, "startDay": start_day})
        req = urllib.request.Request(
            f"https://{self.host}/api/v1/liveTrainStatus?{qs}",
            headers={"X-RapidAPI-Key": self.api_key, "X-RapidAPI-Host": self.host},
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                return json.loads(r.read().decode())
        except urllib.error.HTTPError as e:
            raise ProviderError(f"HTTP {e.code} from {self.host}") from None
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            raise ProviderError(f"could not reach {self.host}: {e}") from None
        except json.JSONDecodeError:
            raise ProviderError("response was not JSON") from None

    def get_status(self, train_no: str, run_date: str | None = None) -> LiveStatus:
        start_day = 0
        if run_date:
            start_day = max(0, (date.today() - date.fromisoformat(run_date)).days)
        body = self._fetch(train_no, start_day)
        data = body.get("data") if isinstance(body, dict) else None
        self.last_meta = {"train_name": _first(data, "train_name")} if isinstance(data, dict) else {}
        return parse_response(body, train_no, datetime.now().replace(microsecond=0), self.name)


def get_provider() -> LiveStatusProvider:
    """LIVE_PROVIDER=mock|rapidapi. Default: rapidapi when RAPIDAPI_KEY is set, else mock."""
    from ingest.provider import MockProvider

    choice = os.environ.get("LIVE_PROVIDER") or ("rapidapi" if os.environ.get("RAPIDAPI_KEY") else "mock")
    return RapidApiIrctcProvider() if choice == "rapidapi" else MockProvider()
