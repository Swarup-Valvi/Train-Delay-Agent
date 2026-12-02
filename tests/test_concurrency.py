"""The UI and poller are separate processes sharing one DuckDB file."""
import json
import subprocess
import sys
import time
from datetime import date

from agent.tools import Tools
from db import connect, session
from db.seed import generate
from ingest.provider import MockProvider

HOLD = """
import sys, time, duckdb
con = duckdb.connect(sys.argv[1]); print("locked", flush=True); time.sleep(float(sys.argv[2])); con.close()
"""


def test_connect_waits_for_lock_held_by_other_process(tmp_path):
    db = str(tmp_path / "x.duckdb")
    connect(db).close()
    p = subprocess.Popen([sys.executable, "-c", HOLD, db, "1.5"], stdout=subprocess.PIPE, text=True)
    assert p.stdout.readline().strip() == "locked"
    t = time.monotonic()
    with session(db) as con:
        assert con.execute("SELECT 1").fetchall() == [(1,)]
    assert time.monotonic() - t > 0.5  # it had to wait
    p.wait()


def test_tools_release_db_between_calls(tmp_path):
    db = str(tmp_path / "y.duckdb")
    with session(db) as con:
        generate(con, seed=1, end=date(2026, 1, 31))
    tools = Tools(lambda: session(db), MockProvider())
    assert json.loads(tools.run("get_delay_summary", {"train_no": "12951", "last_n": 10}))["runs"] == 10
    # Another process can now open the file immediately.
    out = subprocess.run([sys.executable, "-c", HOLD, db, "0"], capture_output=True, text=True, timeout=20)
    assert out.returncode == 0, out.stderr
