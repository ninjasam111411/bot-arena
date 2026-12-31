"""Phone notifications through ntfy (free app: ntfy.sh). Subscribe to the topic in config.json."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def send(title: str, body: str, tags: str = "robot", priority: str = "default") -> bool:
    import os
    cfg = json.loads((ROOT / "config.json").read_text())
    topic = os.environ.get("NTFY_TOPIC") or cfg.get("ntfy_topic")  # kept as a GitHub secret so it stays private
    if not topic:
        return False
    try:
        import requests
        r = requests.post(f"https://ntfy.sh/{topic}", data=body.encode("utf-8"), timeout=20, headers={
            "Title": title.encode("utf-8"), "Tags": tags, "Priority": priority,
            "Click": cfg.get("site_url", "")})
        return r.ok
    except Exception as e:
        print(f"notification skipped: {e}")
        return False


def daily_summary(state: dict, events_today: list[str], latest: dict, trust: dict | None) -> tuple[str, str]:
    def eq(b):
        v = b["cash"]
        for p in b.get("positions") or ([b["position"]] if b.get("position") else []):
            v += p["qty"] * latest.get(p["symbol"], p["entry_price"])
        return v

    alive = sorted([b for b in state["bots"] if b["alive"]], key=eq, reverse=True)
    total = sum(eq(b) for b in alive) + state.get("pool", 0)
    money_in = state.get("money_in", 0)
    prev = 0.0
    for b in alive:
        h = b.get("history") or []
        prev += h[-2][1] if len(h) >= 2 else 20.0
    today_chg = sum(eq(b) for b in alive) - prev
    title = f"Bot Arena: ${total:.2f} ({total - money_in:+.2f})"
    lines = [f"Today {today_chg:+.2f} · {len(alive)} bots working"]
    from arena import plan
    if plan.line(state):
        lines.append(plan.line(state))
    for b in alive[:8]:
        h = b.get("history") or []
        d = eq(b) - (h[-2][1] if len(h) >= 2 else 20.0)
        held = [p["symbol"] for p in (b.get("positions") or [])]
        lines.append(f"{b['id'].replace('bot-', '')}: ${eq(b):.2f} ({d:+.2f}) · {', '.join(held) if held else 'cash'}")
    news = [e.split(": ", 1)[-1] for e in events_today if "bought" in e or "sold" in e or "born" in e
            or "built" in e or "deleted" in e or "died" in e]
    if news:
        lines.append("")
        lines += news[:6]
    if trust:
        passed = sum(c["ok"] for c in trust["checks"])
        lines.append("")
        lines.append(f"Trust test: {passed}/{len(trust['checks'])} checks passed")
    return title, "\n".join(lines)
