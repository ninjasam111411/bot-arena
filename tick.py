"""Decides what is due right now. Uses only the standard library + pandas calendar.

GitHub's timer runs hours late and skips turns, so instead of trusting one exact time we ask for a
check every hour and do whatever is due at the moment the check really happens.
Prints any of: plans watch daily
"""
import json
import sys
from pathlib import Path

from arena.market import is_market_day, now_et

ROOT = Path(__file__).resolve().parent
TICKS = ROOT / "state" / "ticks.json"


def due(now, state: dict, ticks: dict) -> list[str]:
    day, t, market = now.strftime("%Y-%m-%d"), now.hour * 100 + now.minute, is_market_day(now.date())
    last = state.get("last_run") if state.get("et_days") else None
    jobs = []
    if t >= 1430 and (last != day or state.get("needs_rerun")):
        jobs.append("daily")
    elif market and 935 <= t < 1600:
        jobs.append("watch")
    elif not market and any(p["symbol"].endswith("-USD") for b in state.get("bots", []) if b["alive"]
                            for p in b.get("positions", [])):
        jobs.append("watch")
    if market and 700 <= t < 1430 and ticks.get("plans") != day:
        jobs.insert(0, "plans")
    return jobs


if __name__ == "__main__":
    ticks = json.loads(TICKS.read_text()) if TICKS.exists() else {}
    if len(sys.argv) > 2 and sys.argv[1] == "done":
        ticks[sys.argv[2]] = now_et().strftime("%Y-%m-%d")
        TICKS.write_text(json.dumps(ticks))
    else:
        print(" ".join(due(now_et(), json.loads((ROOT / "state" / "arena.json").read_text()), ticks)))
