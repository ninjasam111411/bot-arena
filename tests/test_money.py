import json
import random
from pathlib import Path

import pandas as pd

from arena import audit, market, trust
from arena.engine import Bot, apply_fill, monthly_cycle
from tick import due

ROOT = Path(__file__).resolve().parent.parent
CFG = json.loads((ROOT / "config.json").read_text())
G = json.loads((ROOT / "state" / "arena.json").read_text())["bots"][0]["genome"]
PX = {"AAA": 100.0, "BBB": 50.0}


def bot(i, cash=20.0, buy=None, start=20.0):
    b = Bot(id=f"bot-{i}", genome=dict(G), cash=cash, born="2026-12-01")
    b.month_start = start
    if buy:
        apply_fill(b, ("buy", buy, cash), PX[buy], "2026-12-08", CFG)
    return b


def et(s):
    return pd.Timestamp(s, tz="America/New_York")


def test_firing_and_cloning_keeps_every_dollar():
    for left in (4.0, 12.0, 19.4, 20.0, 45.0):
        bots = [bot(1, 21), bot(2, 25, "AAA"), bot(3, left, "BBB", start=left * 2)]
        before = audit.total(bots, 0.0, PX)
        pool, ev = monthly_cycle(bots, 0.0, PX, "2027-02-01", random.Random(1), CFG, ["AAA", "BBB"])
        assert audit.check(before, bots, pool, PX) == []
        born = [b for b in bots if b.parent]
        assert len(born) == (0 if left < 5 else 1 if left < 40 else 2)
        assert all(b.cash <= 20 for b in born)


def test_audit_catches_made_up_and_lost_money():
    bots = [bot(1), bot(2)]
    before = audit.total(bots, 0, PX)
    bots[0].cash += 1
    assert audit.check(before, bots, 0, PX)
    bots[0].cash -= 3
    assert audit.check(before, bots, 0, PX)


def test_split_and_dividend_counted_once(monkeypatch):
    monkeypatch.setattr(market, "now_et", lambda: et("2027-01-05 15:00"))
    b = bot(1, 20, "AAA")
    shares = b.positions[0]["qty"]
    acts = lambda s: [("2026-11-01", 3.0, 9.0), ("2027-01-04", 2.0, 0.0), ("2027-01-05", 0.0, 0.5)]
    for _ in range(3):
        market.corporate_actions([b], lambda m: None, lookup=acts)
    p = b.positions[0]
    assert abs(p["qty"] - 2 * shares) < 1e-9 and p["entry_price"] == 50.0
    assert abs(b.cash - 2 * shares * 0.5) < 1e-5


def test_trust_counts_a_fired_bot_once():
    a, d = bot(1), bot(2)
    a.history = d.history = [["2026-12-30", 20.0], ["2026-12-31", 20.0]]
    d.alive, d.cash, d.death_reason = False, 0.0, "deleted (worst this month)"
    st = {"bots": [a.to_dict(), d.to_dict()], "pool": 20.0, "money_in": 40.0, "last_prices": PX}
    assert trust._money_now(st) == 40.0


def test_trust_ignores_weekends_and_holidays():
    a = bot(1)
    a.history = [[d, 20.0] for d in ("2026-12-24", "2026-12-25", "2026-12-26", "2026-12-28", "2027-01-01")]
    assert trust.paper_days({"bots": [a.to_dict()]}) == 2


def test_what_is_due():
    done = {"et_days": True, "last_run": "2027-01-04", "bots": []}
    todo = {"et_days": True, "last_run": "2027-01-03", "bots": []}
    assert due(et("2027-01-04 03:00"), todo, {}) == []
    assert due(et("2027-01-04 07:30"), todo, {}) == ["plans"]
    assert due(et("2027-01-04 10:00"), todo, {}) == ["plans", "watch"]
    assert due(et("2027-01-04 12:00"), todo, {"plans": "2027-01-04"}) == ["watch"]
    assert due(et("2027-01-04 14:40"), todo, {}) == ["daily"]
    assert due(et("2027-01-04 20:00"), todo, {}) == ["daily"]
    assert due(et("2027-01-04 15:30"), done, {}) == ["watch"]
    assert due(et("2027-01-04 20:00"), done, {}) == []
    assert due(et("2027-01-04 20:00"), dict(done, needs_rerun=True), {}) == ["daily"]
    assert due(et("2027-01-18 11:00"), todo, {}) == []  # Martin Luther King Jr. Day
