"""Builds docs/office.html: the bot office you can click around in."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TEMPLATE = Path(__file__).resolve().parent / "office_template.html"


def _slim(state: dict | None) -> dict | None:
    if not state:
        return None
    keep = ("mode", "updated", "started", "money_in", "pool", "last_prices", "events", "plan")
    out = {k: state.get(k) for k in keep}
    out["events"] = (state.get("events") or [])[-300:]
    out["bots"] = [{**b, "history": (b.get("history") or [])[-400:]} for b in state.get("bots", [])]
    return out


def make_replay(state: dict | None, max_days: int = 900) -> dict | None:
    """Day-by-day frames for the animated replay: every bot's money each day,
    its trades, when it was born, when it left, and the news of each day."""
    if not state or not state.get("bots"):
        return None
    dates = sorted({d for b in state["bots"] for d, _ in (b.get("history") or [])})
    if len(dates) < 2:
        return None
    dates = dates[-max_days:]
    idx = {d: i for i, d in enumerate(dates)}
    bots = []
    for b in state["bots"]:
        eq = [None] * len(dates)
        for d, v in b.get("history") or []:
            if d in idx:
                eq[idx[d]] = round(float(v), 2)
        seen = [i for i, v in enumerate(eq) if v is not None]
        if not seen:
            continue
        died = None if b.get("alive") else min(seen[-1] + 1, len(dates) - 1)
        trades = [[idx[t[0]], t[1], t[2]] for t in (b.get("trades") or []) if t and t[0] in idx]
        bots.append({"id": b["id"], "s": b["genome"]["strategy"], "p": b.get("parent"), "g": b.get("generation", 0),
                     "eq": eq, "t": trades, "d": died, "r": b.get("death_reason")})
    ev = []
    for e in state.get("events") or []:
        d = e[:10]
        if d in idx:
            ev.append([idx[d], e[12:]])
    return {"dates": dates, "bots": bots, "ev": ev[-1500:]}


def _slim_marathon(m: dict | None) -> dict | None:
    if not m:
        return None
    keep = ("started", "updated", "hours_done", "total_hours", "worlds", "real_rounds", "generations",
            "events_seen", "finished", "released", "result", "progress", "top")
    out = {k: m.get(k) for k in keep}
    out["log"] = (m.get("log") or [])[-60:]
    rep = m.get("replay")
    if rep:
        out["world"] = _slim(rep)
        out["world"]["label"] = rep.get("label", "Training world")
        out["world_replay"] = make_replay(rep)
    return out


def _load_trust():
    p = ROOT / "state" / "trust.json"
    return json.loads(p.read_text()) if p.exists() else None


def build(live: dict | None, sim: dict | None = None, path: Path | None = None,
          marathon: dict | None = None) -> Path:
    path = path or ROOT / "docs" / "office.html"
    if sim is None:
        sp = ROOT / "state" / "simulation.json"
        sim = json.loads(sp.read_text()) if sp.exists() else None
    if marathon is None:
        mp = ROOT / "state" / "marathon.json"
        marathon = json.loads(mp.read_text()) if mp.exists() else None
    data = json.dumps({"live": _slim(live), "sim": _slim(sim), "train": _slim_marathon(marathon),
                       "replays": {"live": make_replay(live), "sim": make_replay(sim)},
                       "trust": _load_trust()},
                      separators=(",", ":"))
    data = data.replace("</", "<\\/")
    html = TEMPLATE.read_text().replace("/*__DATA__*/null", data, 1)
    path.parent.mkdir(exist_ok=True)
    path.write_text(html)
    return path
