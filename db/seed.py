"""Seeded synthetic data generator: 20 trains x 60 days.

All rows carry source='synthetic'. Patterns are deliberately injected so the
analytics have something to find:
  * each train has its own baseline lateness
  * weekends (Fri-Sun) run later
  * a few "hotspot" stations add extra delay
  * ~10% of runs are unobserved (gaps), like a real poller
"""
from __future__ import annotations

import argparse
import random
from datetime import date, datetime, timedelta

from db import check_kind, connect, one, upsert_observations

SOURCE = "synthetic"

STATIONS = {
    "NDLS": "New Delhi", "MMCT": "Mumbai Central", "CSMT": "Mumbai CSMT",
    "HWH": "Howrah Jn", "MAS": "Chennai Central", "SBC": "KSR Bengaluru",
    "SC": "Secunderabad Jn", "ADI": "Ahmedabad Jn", "BRC": "Vadodara Jn",
    "ST": "Surat", "RTM": "Ratlam Jn", "KOTA": "Kota Jn", "BPL": "Bhopal Jn",
    "NGP": "Nagpur Jn", "JHS": "VGL Jhansi Jn", "AGC": "Agra Cantt",
    "CNB": "Kanpur Central", "PRYJ": "Prayagraj Jn", "DDU": "Pt DD Upadhyaya Jn",
    "PNBE": "Patna Jn", "GAYA": "Gaya Jn", "DHN": "Dhanbad Jn", "LKO": "Lucknow NR",
    "JP": "Jaipur Jn", "PUNE": "Pune Jn", "BZA": "Vijayawada Jn", "VSKP": "Visakhapatnam",
    "BBS": "Bhubaneswar", "GHY": "Guwahati", "NJP": "New Jalpaiguri",
}

# Stations that add extra delay (congested junctions) in the synthetic world.
HOTSPOTS = {"DDU": 25, "CNB": 15, "PNBE": 20, "NGP": 10, "BZA": 12}

ROUTES = [
    ("12951", "Mumbai Rajdhani", ["MMCT", "BRC", "RTM", "KOTA", "NDLS"]),
    ("12952", "New Delhi Rajdhani", ["NDLS", "KOTA", "RTM", "BRC", "MMCT"]),
    ("12301", "Howrah Rajdhani", ["HWH", "DHN", "GAYA", "DDU", "PRYJ", "CNB", "NDLS"]),
    ("12302", "New Delhi Rajdhani (HWH)", ["NDLS", "CNB", "PRYJ", "DDU", "GAYA", "DHN", "HWH"]),
    ("12259", "Sealdah Duronto", ["HWH", "DHN", "DDU", "CNB", "NDLS"]),
    ("12002", "Bhopal Shatabdi", ["NDLS", "AGC", "JHS", "BPL"]),
    ("12001", "New Delhi Shatabdi", ["BPL", "JHS", "AGC", "NDLS"]),
    ("12621", "Tamil Nadu Express", ["NDLS", "AGC", "JHS", "BPL", "NGP", "BZA", "MAS"]),
    ("12622", "Tamil Nadu Express (NDLS)", ["MAS", "BZA", "NGP", "BPL", "JHS", "AGC", "NDLS"]),
    ("12627", "Karnataka Express", ["SBC", "SC", "NGP", "BPL", "JHS", "NDLS"]),
    ("12009", "Ahmedabad Shatabdi", ["MMCT", "ST", "BRC", "ADI"]),
    ("12010", "Mumbai Shatabdi", ["ADI", "BRC", "ST", "MMCT"]),
    ("12309", "Patna Rajdhani", ["PNBE", "DDU", "PRYJ", "CNB", "NDLS"]),
    ("12310", "Patna Rajdhani (NDLS)", ["NDLS", "CNB", "PRYJ", "DDU", "PNBE"]),
    ("12423", "Dibrugarh Rajdhani", ["GHY", "NJP", "PNBE", "DDU", "CNB", "NDLS"]),
    ("12841", "Coromandel Express", ["HWH", "BBS", "VSKP", "BZA", "MAS"]),
    ("12842", "Coromandel Express (MAS)", ["MAS", "BZA", "VSKP", "BBS", "HWH"]),
    ("12123", "Deccan Queen", ["CSMT", "PUNE"]),
    ("12229", "Lucknow Mail", ["NDLS", "LKO"]),
    ("12955", "Jaipur Superfast", ["MMCT", "BRC", "RTM", "KOTA", "JP"]),
]

DAYS = 60
LEG_MINUTES = 150  # scheduled time between consecutive stops


def generate(con, seed: int = 42, days: int = DAYS, end: date | None = None) -> None:
    check_kind(con, synthetic=True)
    rng = random.Random(seed)
    end = end or date.today() - timedelta(days=1)
    start = end - timedelta(days=days - 1)

    con.executemany("INSERT OR REPLACE INTO stations VALUES (?, ?)", list(STATIONS.items()))
    con.executemany(
        "INSERT OR REPLACE INTO trains VALUES (?, ?, ?, ?, ?)",
        [(no, name, r[0], r[-1], SOURCE) for no, name, r in ROUTES],
    )

    rows = []
    for no, _name, route in ROUTES:
        baseline = rng.uniform(0, 25)        # train-specific lateness
        dep_hour = rng.choice([6, 8, 16, 17, 20, 22])
        for d in range(days):
            run_date = start + timedelta(days=d)
            if rng.random() < 0.10:          # unobserved run
                continue
            weekend = 12 if run_date.weekday() >= 4 else 0
            delay = max(0.0, rng.gauss(baseline * 0.2, 5))
            dep = datetime.combine(run_date, datetime.min.time()) + timedelta(hours=dep_hour)
            for seq, code in enumerate(route, start=1):
                if seq > 1:
                    delay += rng.gauss(baseline / len(route), 6) + HOTSPOTS.get(code, 0) * rng.random()
                    delay += weekend / (len(route) - 1)
                    delay = max(-10.0, delay)
                d_min = int(round(delay))
                sched = dep + timedelta(minutes=LEG_MINUTES * (seq - 1))
                actual = sched + timedelta(minutes=d_min)
                rows.append((no, run_date, code, seq, sched, actual, d_min, actual + timedelta(minutes=2), SOURCE))
    upsert_observations(con, rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--db", default=None)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    import config
    if args.db is None and config.is_live():
        raise SystemExit("Refusing to seed synthetic data in live mode. Unset DATA_MODE or set it to demo.")
    con = connect(args.db)
    generate(con, seed=args.seed)
    n = one(con, "SELECT count(*) FROM observations WHERE source='synthetic'")[0]
    print(f"Seeded {n} synthetic observations")


if __name__ == "__main__":
    main()
