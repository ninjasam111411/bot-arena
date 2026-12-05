"""Builds docs/office.html: the bot office you can click around in."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TEMPLATE = Path(__file__).resolve().parent / "office_template.html"


def _slim(state: dict | None) -> dict | None:
    if not state:
        return None
    keep = ("mode", "updated", "started", "money_in", "pool", "last_prices", "events")
    out = {k: state.get(k) for k in keep}
    out["events"] = (state.get("events") or [])[-300:]
    out["bots"] = [{**b, "history": (b.get("history") or [])[-400:]} for b in state.get("bots", [])]
    return out


def _slim_marathon(m: dict | None) -> dict | None:
    if not m:
        return None
    keep = ("started", "updated", "hours_done", "total_hours", "worlds", "real_rounds", "generations",
            "events_seen", "finished", "released", "result", "progress", "top")
    out = {k: m.get(k) for k in keep}
    out["log"] = (m.get("log") or [])[-60:]
    return out


def build(live: dict | None, sim: dict | None = None, path: Path | None = None,
          marathon: dict | None = None) -> Path:
    path = path or ROOT / "docs" / "office.html"
    if sim is None:
        sp = ROOT / "state" / "simulation.json"
        sim = json.loads(sp.read_text()) if sp.exists() else None
    if marathon is None:
        mp = ROOT / "state" / "marathon.json"
        marathon = json.loads(mp.read_text()) if mp.exists() else None
    data = json.dumps({"live": _slim(live), "sim": _slim(sim), "train": _slim_marathon(marathon)},
                      separators=(",", ":"))
    data = data.replace("</", "<\\/")
    html = TEMPLATE.read_text().replace("/*__DATA__*/null", data, 1)
    path.parent.mkdir(exist_ok=True)
    path.write_text(html)
    return path
