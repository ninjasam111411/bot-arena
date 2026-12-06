"""Builds docs/index.html — the arena leaderboard (works with GitHub Pages)."""
from __future__ import annotations

import html
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
COLORS = ["#4f9cf9", "#f5a524", "#17c964", "#f31260", "#9353d3", "#06b6d4",
          "#e879f9", "#a3e635", "#fb923c", "#94a3b8"]


def _chart(bots: list[dict], money_in: float) -> str:
    series = [(b, b.get("history") or []) for b in bots if b.get("history")]
    if not series:
        return "<p class='muted'>No history yet — check back after the first trading day.</p>"
    dates = sorted({d for _, h in series for d, _ in h})
    if len(dates) < 2:
        return "<p class='muted'>Chart appears after two trading days.</p>"
    idx = {d: i for i, d in enumerate(dates)}
    vals = [v for _, h in series for _, v in h]
    hi = max(vals + [money_in / max(1, len(bots))]) * 1.05
    W, H, P = 900, 320, 40
    x = lambda i: P + i * (W - 2 * P) / (len(dates) - 1)
    y = lambda v: H - P - v * (H - 2 * P) / hi
    out = [f"<svg viewBox='0 0 {W} {H}' class='chart'>"]
    for k in range(5):
        v = hi * k / 4
        out.append(f"<line x1='{P}' x2='{W - P}' y1='{y(v):.1f}' y2='{y(v):.1f}' class='grid'/>"
                   f"<text x='4' y='{y(v) + 4:.1f}' class='axis'>${v:.0f}</text>")
    start = 20
    out.append(f"<line x1='{P}' x2='{W - P}' y1='{y(start):.1f}' y2='{y(start):.1f}' class='start'/>")
    for n, (b, h) in enumerate(series):
        pts = " ".join(f"{x(idx[d]):.1f},{y(v):.1f}" for d, v in h)
        c = COLORS[n % len(COLORS)]
        dash = "" if b["alive"] else " stroke-dasharray='4 4' opacity='0.5'"
        out.append(f"<polyline points='{pts}' fill='none' stroke='{c}' stroke-width='2'{dash}>"
                   f"<title>{html.escape(b['id'])}</title></polyline>")
    out.append(f"<text x='{P}' y='{H - 10}' class='axis'>{dates[0]}</text>"
               f"<text x='{W - P}' y='{H - 10}' class='axis' text-anchor='end'>{dates[-1]}</text></svg>")
    legend = "".join(
        f"<span class='chip'><i style='background:{COLORS[n % len(COLORS)]}'></i>{html.escape(b['id'])}</span>"
        for n, (b, _) in enumerate(series))
    return "".join(out) + f"<div class='legend'>{legend}</div>"


def build(state: dict, training: dict | None, path: Path | None = None) -> Path:
    path = path or ROOT / "docs" / "index.html"
    bots = state.get("bots", [])
    last_prices = state.get("last_prices", {})

    def eq(b):
        cash = b["cash"]
        for pos in b.get("positions") or ([b["position"]] if b.get("position") else []):
            cash += pos["qty"] * last_prices.get(pos["symbol"], pos["entry_price"])
        return cash

    alive = sorted([b for b in bots if b["alive"]], key=eq, reverse=True)
    dead = [b for b in bots if not b["alive"]]
    total = sum(eq(b) for b in alive) + state.get("pool", 0)
    money_in = state.get("money_in", 0)
    change = total - money_in
    rows = []
    for rank, b in enumerate(alive, 1):
        g = b["genome"]
        held = b.get("positions") or []
        holding = ", ".join(f"{p['symbol']} ({p['days']}d)" for p in held) if held else "cash"
        rows.append(
            f"<tr><td>{rank}</td><td><b>{html.escape(b['id'])}</b><div class='muted'>gen {b['generation']}"
            f"{' · child of ' + html.escape(b['parent']) if b.get('parent') else ''}</div></td>"
            f"<td>${eq(b):.2f}</td><td>{holding}</td><td>{g['strategy'].replace('_', ' ')}"
            f"<div class='muted'>{len(g['assets'])} assets · stop {g['stop_loss']:.0%} · target {g['take_profit']:.0%}</div></td>"
            f"<td>${b.get('donated', 0):.0f}</td></tr>")
    dead_rows = "".join(
        f"<tr><td>{html.escape(b['id'])}</td><td>{html.escape(b.get('death_reason') or '')}</td>"
        f"<td>{b.get('died') or ''}</td><td>{b['genome']['strategy'].replace('_', ' ')}</td></tr>" for b in dead)
    events = "".join(f"<li>{html.escape(e)}</li>" for e in reversed(state.get("events", [])[-60:]))

    train_html = ""
    if training:
        v = training.get("validation", {})
        train_html = (
            "<section><h2>Training (simulation on real past prices)</h2>"
            f"<p>Trained on {training['train_period']}. Tested on unseen data {training['test_period']}.</p>"
            f"<div class='cards'><div class='card'><span>Arena result on unseen data</span><b>${v.get('final_total', 0):.2f}</b>"
            f"<em>from ${v.get('money_in', 0):.0f}</em></div>"
            f"<div class='card'><span>Just holding SPY instead</span><b>${v.get('spy_benchmark', 0):.2f}</b></div>"
            f"<div class='card'><span>Bots born / died</span><b>{v.get('born', 0)} / {v.get('died', 0)}</b></div></div>"
            "</section>")

    css = """
    body{font-family:system-ui,-apple-system,sans-serif;background:#0d0f14;color:#e6e8ee;margin:0;padding:20px;max-width:960px;margin:auto}
    h1{margin:0 0 4px;font-size:26px} h2{font-size:18px;margin:28px 0 10px}
    .muted{color:#8a90a2;font-size:12px} .mode{display:inline-block;padding:2px 10px;border-radius:99px;background:#1f2633;font-size:12px}
    .cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:10px}
    .card{background:#161a22;border:1px solid #232937;border-radius:12px;padding:14px}
    .card span{display:block;color:#8a90a2;font-size:12px}.card b{font-size:24px}.card em{display:block;font-style:normal;font-size:12px;color:#8a90a2}
    .up{color:#17c964}.down{color:#f31260}
    table{width:100%;border-collapse:collapse;font-size:14px} td,th{padding:8px;border-bottom:1px solid #232937;text-align:left;vertical-align:top}
    th{color:#8a90a2;font-weight:500;font-size:12px}
    .chart{width:100%;height:auto;background:#161a22;border-radius:12px}.grid{stroke:#232937}.start{stroke:#8a90a2;stroke-dasharray:2 4}
    .axis{fill:#8a90a2;font-size:11px}.legend{margin-top:6px}.chip{display:inline-flex;align-items:center;gap:6px;margin:0 12px 4px 0;font-size:12px}
    .chip i{width:10px;height:10px;border-radius:2px;display:inline-block}
    ul{padding-left:18px;font-size:13px;line-height:1.6;max-height:320px;overflow:auto}
    """
    doc = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Bot Arena</title><style>{css}</style></head><body>
<h1>Bot Arena</h1><div class="muted">Updated {html.escape(state.get('updated', '—'))} · <span class="mode">{html.escape(state.get('mode', ''))}</span></div>
<section><div class="cards" style="margin-top:16px">
<div class="card"><span>Total value</span><b>${total:.2f}</b><em class="{'up' if change >= 0 else 'down'}">{'+' if change >= 0 else ''}{change:.2f} vs ${money_in:.0f} put in</em></div>
<div class="card"><span>Bots alive</span><b>{len(alive)}</b><em>{len(dead)} gone</em></div>
<div class="card"><span>Pool (for new bots)</span><b>${state.get('pool', 0):.2f}</b><em>$20 makes a new bot</em></div>
</div></section>
<section><h2>Balances</h2>{_chart(bots, money_in)}</section>
<section><h2>Leaderboard</h2><table><tr><th>#</th><th>Bot</th><th>Value</th><th>Holding</th><th>Strategy</th><th>Donated</th></tr>{''.join(rows) or '<tr><td colspan=6>No bots alive.</td></tr>'}</table></section>
<section><h2>Graveyard</h2><table><tr><th>Bot</th><th>Why</th><th>When</th><th>Strategy</th></tr>{dead_rows or '<tr><td colspan=4 class=muted>Nobody yet.</td></tr>'}</table></section>
{train_html}
<section><h2>Event log</h2><ul>{events or '<li class=muted>Nothing yet.</li>'}</ul></section>
</body></html>"""
    path.parent.mkdir(exist_ok=True)
    path.write_text(doc)
    if path.name == "index.html":  # the live leaderboard also refreshes the office
        from . import office
        office.build(state)
    return path


if __name__ == "__main__":
    st = json.loads((ROOT / "state" / "arena.json").read_text())
    tp = ROOT / "state" / "training.json"
    print(build(st, json.loads(tp.read_text()) if tp.exists() else None))
