"""Live status adapter for the "IRCTC" API on RapidAPI (host irctc1.p.rapidapi.com).

Endpoint: GET /api/v1/liveTrainStatus?trainNo=<no>&startDay=<days ago, 0 = today>
Auth:     X-RapidAPI-Key / X-RapidAPI-Host headers, key from RAPIDAPI_KEY in .env.

Parsing was checked against real responses (trimmed copies are in
tests/fixtures/). parse_response() raises ProviderError rather than guessing
when a field it needs is missing.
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

    message = _first(data, "new_message", "title")
    prev = data.get("previous_stations") or []
    upcoming = data.get("upcoming_stations") or []
    base = datetime.combine(start, datetime.min.time())
    act_clock = _Clock(start)
    stations: list[StationStatus] = []
    for reached, rows in ((True, prev), (False, upcoming)):
        for row in rows:
            code = _first(row, "station_code", "stationCode")
            sta = _hhmm(_first(row, "sta", "std"))
            if not code or sta is None:
                continue  # placeholder / malformed rows
            # a_day = days after the start date (0 = start day)
            day = _to_int(row.get("a_day")) or 0
            sched = base + timedelta(days=day, hours=sta[0], minutes=sta[1])
            delay = actual = None
            if reached:
                delay = _to_int(row.get("arrival_delay"))
                if delay is not None:
                    actual = sched + timedelta(minutes=delay)
                elif (eta := _hhmm(_first(row, "eta", "ata"))) is not None:
                    actual = act_clock.at(eta)
                    delay = int((actual - sched).total_seconds() // 60)
            stations.append(StationStatus(code, len(stations) + 1, sched, actual, delay))

    fetched_source = dict(fetched_at=fetched_at, source=source, synthetic=False)
    if not stations:
        if message or data.get("at_src"):
            # Run exists but hasn't started: not an error, just nothing to report yet.
            return LiveStatus(train_no=str(_first(data, "train_number", default=train_no)),
                              run_date=start.isoformat(), last_station_code=None, delay_min=None,
                              stations=[], message=message or "Train hasn't started yet.", **fetched_source)
        raise ProviderError("response contained no stations")

    reached = [s for s in stations if s.actual_arr is not None]
    last = reached[-1] if reached else None
    # The train may be between stops; the API's own current position and delay are fresher.
    current_code = _first(data, "current_station_code") or (last.station_code if last else None)
    current_delay = _to_int(_first(data, "delay"))
    if current_delay is None and last is not None:
        current_delay = last.delay_min
    return LiveStatus(
        train_no=str(_first(data, "train_number", default=train_no)),
        run_date=start.isoformat(),
        last_station_code=current_code,
        delay_min=current_delay,
        stations=stations,
        message=message,
        **fetched_source,
    )


class RapidApiIrctcProvider(LiveStatusProvider):
    name = "rapidapi-irctc"

    def __init__(self, api_key: str | None = None, host: str | None = None, timeout: float = 10.0):
        self._api_key = api_key
        self.host = host or os.environ.get("RAPIDAPI_HOST", DEFAULT_HOST)
        self.timeout = timeout
        self.last_meta: dict[str, Any] = {}  # train name etc. from the last response

    @property
    def api_key(self) -> str:
        # Read at call time so a key saved from the UI takes effect without a restart.
        return self._api_key if self._api_key is not None else os.environ.get("RAPIDAPI_KEY", "")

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
            hint = {429: "request limit reached on your RapidAPI plan, try again later",
                    403: "not subscribed to this API, or the key is wrong",
                    401: "the RapidAPI key is wrong"}.get(e.code, "")
            raise ProviderError(f"HTTP {e.code} from {self.host}" + (f" ({hint})" if hint else "")) from None
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            raise ProviderError(f"could not reach {self.host}: {e}") from None
        except json.JSONDecodeError:
            raise ProviderError("response was not JSON") from None

    def _status_for(self, train_no: str, start_day: int) -> tuple[LiveStatus, dict]:
        body = self._fetch(train_no, start_day)
        data = body.get("data") if isinstance(body, dict) else None
        data = data if isinstance(data, dict) else {}
        self.last_meta = {"train_name": _first(data, "train_name"),
                          "origin": _first(data, "source"), "destination": _first(data, "destination")}
        return parse_response(body, train_no, datetime.now().replace(microsecond=0), self.name), data

    def get_status(self, train_no: str, run_date: str | None = None) -> LiveStatus:
        if run_date:
            return self._status_for(train_no, max(0, (date.today() - date.fromisoformat(run_date)).days))[0]
        today, _ = self._status_for(train_no, 0)
        if today.stations:
            return today
        # Today's run hasn't started; yesterday's may still be on the way.
        try:
            prev, data = self._status_for(train_no, 1)
        except ProviderError:
            return today
        if prev.stations and not data.get("at_dstn"):
            return prev
        return today
