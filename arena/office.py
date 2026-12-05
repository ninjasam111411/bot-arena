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


def build(live: dict | None, sim: dict | None = None, path: Path | None = None) -> Path:
    path = path or ROOT / "docs" / "office.html"
    if sim is None:
        sp = ROOT / "state" / "simulation.json"
        sim = json.loads(sp.read_text()) if sp.exists() else None
    data = json.dumps({"live": _slim(live), "sim": _slim(sim)}, separators=(",", ":"))
    data = data.replace("</", "<\\/")
    html = TEMPLATE.read_text().replace("/*__DATA__*/null", data, 1)
    path.parent.mkdir(exist_ok=True)
    path.write_text(html)
    return path
