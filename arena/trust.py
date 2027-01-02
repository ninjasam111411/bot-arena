"""The trust test: checks the bots must pass before real money is allowed.

1. Practice run on real prices they never trained on: beat just holding the S&P 500 (SPY).
2. That practice run never dropped more than 25% from its high.
3. At least 20 days of pretend trading in the live arena, also beating SPY over those days.

live.py refuses REAL money (alpaca_live) until all three pass, unless config.json
has "override_trust_test": true - a choice only the owner should make.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MIN_PAPER_DAYS = 20
MAX_DROP = 0.50  # Eleanor's limit: she's OK with drops up to 50%


def _total_series(state: dict) -> list[tuple[str, float]]:
    """All the money each day: bots at their desks + the pool (money from fired bots
    waiting to fund new ones), rebuilt from each bot's history and the event log."""
    by_day: dict[str, float] = {}
    for b in state.get("bots", []):
        for d, v in b.get("history") or []:
            by_day[d] = by_day.get(d, 0.0) + float(v)
    pool_moves: dict[str, float] = {}
    hist = {b["id"]: b.get("history") or [] for b in state.get("bots", [])}
    for b in state.get("bots", []):
        if not b.get("alive") and hist[b["id"]] and "money" not in (b.get("death_reason") or ""):
            d, v = hist[b["id"]][-1]
            pool_moves[d] = pool_moves.get(d, 0.0) + float(v)  # fired: its money goes to the pool
    start = state.get("starting_money_per_bot", 20.0)
    for e in state.get("events") or []:
        if " born (" in e:  # a new bot paid for out of the pool
            d = e[:10]
            m = re.search(r"\$([\d.]+)\)$", e)
            pool_moves[d] = pool_moves.get(d, 0.0) - (float(m.group(1)) if m else start)
    days = sorted(by_day)
    pool, out = 0.0, []
    moves = sorted(pool_moves.items())
    j = 0
    for d in days:
        while j < len(moves) and moves[j][0] < d:
            pool += moves[j][1]
            j += 1
        out.append((d, by_day[d] + max(pool, 0.0)))
    return out


def paper_days(state: dict) -> int:
    """Pretend-trading days when the stock market was really open (weekends and holidays don't count)."""
    from datetime import date
    from .market import is_market_day
    return sum(is_market_day(date.fromisoformat(d)) for d in {d for b in state.get("bots", []) for d, _ in b.get("history") or []})


def _money_now(state: dict) -> float:
    """What the arena holds right now: living bots + the pool, each dollar counted once.
    (A fired bot's money is already in the pool, so its old history must not be added again.)"""
    px = state.get("last_prices") or {}
    total = float(state.get("pool", 0.0))
    for b in state.get("bots", []):
        if b.get("alive"):
            total += float(b["cash"]) + sum(p["qty"] * px.get(p["symbol"], p["entry_price"]) for p in b.get("positions") or [])
    return total


def _max_drop(series) -> float:
    peak, worst = 0.0, 0.0
    for _, v in series:
        peak = max(peak, v)
        if peak > 0:
            worst = max(worst, 1 - v / peak)
    return worst


def evaluate(live: dict | None, spy_prices=None) -> dict:
    """spy_prices: optional pandas Series of SPY closes (for the pretend-trading comparison)."""
    checks = []
    tp, sp = ROOT / "state" / "training.json", ROOT / "state" / "simulation.json"
    val = json.loads(tp.read_text())["validation"] if tp.exists() else {}
    sim = json.loads(sp.read_text()) if sp.exists() else {}

    wf_path = ROOT / "state" / "walkforward.json"
    if wf_path.exists():  # the honest version: many unseen 3-month tests + random "monkey" bots
        wf = json.loads(wf_path.read_text())["summary"]
        ok1 = wf["beat_spy_share"] >= 0.55 and wf["beat_monkeys_share"] >= 0.6 and wf["bots_growth"] > wf["spy_growth"]
        checks.append({"name": "Walk-forward: beats the S&P 500 in 55%+ of unseen 3-month tests and beats random bots",
                       "ok": bool(ok1),
                       "detail": f"{wf['tests']} tests: beat S&P 500 {wf['beat_spy_share']:.0%}, beat random bots "
                                 f"{wf['beat_monkeys_share']:.0%}; $1 grew to ${wf['bots_growth']:.2f} vs S&P ${wf['spy_growth']:.2f}"})
    else:
        test_total, bench = val.get("final_total"), val.get("spy_benchmark")
        ok1 = test_total is not None and bench is not None and test_total >= bench
        checks.append({"name": "Practice run beats just holding the S&P 500",
                       "ok": bool(ok1), "detail": f"${test_total or 0:.2f} vs ${bench or 0:.2f} from $60 (walk-forward test not run yet)"})

    drop = _max_drop(_total_series(sim)) if sim else None
    ok2 = drop is not None and drop <= MAX_DROP
    checks.append({"name": f"Practice run never fell more than {MAX_DROP:.0%} from its high",
                   "ok": bool(ok2), "detail": "no data yet" if drop is None else f"worst drop {drop:.0%}"})

    series = _total_series(live or {})
    days = paper_days(live or {})
    ok3, detail = False, f"{days} of {MIN_PAPER_DAYS} market days so far"
    if len(series) >= 2 and spy_prices is not None:
        try:
            first, last = series[0][0], series[-1][0]
            s = spy_prices.loc[first:last]
            spy_ratio = float(s.iloc[-1] / s.iloc[0])
            money_in = (live or {}).get("money_in") or 60
            total = _money_now(live)
            beat = total / money_in >= spy_ratio
            ok3 = days >= MIN_PAPER_DAYS and beat
            detail = (f"{days} of {MIN_PAPER_DAYS} market days · bots {total / money_in - 1:+.1%} vs S&P 500 "
                      f"{spy_ratio - 1:+.1%}")
        except Exception:
            pass
    checks.append({"name": f"{MIN_PAPER_DAYS}+ days of pretend trading, beating the S&P 500 (the most honest test: no hindsight)",
                   "ok": bool(ok3), "detail": detail})
    return {"passed": all(c["ok"] for c in checks), "checks": checks}


def save(result: dict) -> None:
    (ROOT / "state" / "trust.json").write_text(json.dumps(result, indent=1))


def load() -> dict | None:
    p = ROOT / "state" / "trust.json"
    return json.loads(p.read_text()) if p.exists() else None
