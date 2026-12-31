"""The "S&P core + bots" plan, tracked with pretend money.

$100: 80% is put into the S&P 500 (SPY) and left alone; 20% follows the bot arena's own result
up or down. Compared every day with putting the whole $100 into SPY. It never places orders and
does not touch the bots or the trust test.
"""
from __future__ import annotations

MONEY, CORE = 100.0, 0.80


def update(state: dict, day: str, spy_price: float, bots_total: float, dividends: float | None, cost: float) -> dict:
    """dividends: SPY dollars per share paid since the plan started (None = lookup failed, keep the last known)."""
    p = state.get("plan")
    if not p:
        p = state["plan"] = {"start": day, "money": MONEY, "core_share": CORE, "spy_start": spy_price,
                             "bots_start": bots_total, "money_in_start": state.get("money_in", 0.0),
                             "dividends": 0.0, "history": []}
    if dividends is not None:
        p["dividends"] = dividends
    spy = (spy_price + p["dividends"]) / p["spy_start"] * (1 - cost)  # one buying cost, dividends kept as cash
    base = p["bots_start"] + state.get("money_in", 0.0) - p["money_in_start"]  # money added later isn't profit
    bots = bots_total / base if base > 0 else 0.0
    row = [day, round(p["money"] * (p["core_share"] * spy + (1 - p["core_share"]) * bots), 4),
           round(p["money"] * spy, 4), round(bots, 5)]
    p["history"] = [h for h in p["history"] if h[0] != day][-800:] + [row]
    return p


def line(state: dict) -> str | None:
    p = state.get("plan")
    if not p or not p["history"]:
        return None
    _, plan, spy, _ = p["history"][-1]
    return f"80/20 plan: ${plan:.2f} vs ${spy:.2f} all S&P (from ${p['money']:.0f}, pretend)"
