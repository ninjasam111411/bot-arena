"""The bookkeeper: money can move between bots and the pool, but never appear or vanish."""
from __future__ import annotations


def total(bots, pool: float, prices: dict) -> float:
    return pool + sum(b.cash + sum(p["qty"] * prices.get(p["symbol"], p["entry_price"]) for p in b.positions)
                      for b in bots if b.alive)


def check(before: float, bots, pool: float, prices: dict, real_fills: bool = False) -> list[str]:
    """before: the total at today's prices, before anyone traded. Trading at those same prices can only
    lose the trading costs. Returns the problems found (empty = books balance)."""
    after = total(bots, pool, prices)
    up, down = (0.03 * before, 0.05 * before) if real_fills else (0.01, 0.012 * before + 0.01)
    bad = []
    if after > before + up:
        bad.append(f"money appeared from nowhere: ${before:.2f} became ${after:.2f}")
    if after < before - down:
        bad.append(f"money vanished: ${before:.2f} became ${after:.2f}")
    if pool < -1e-6:
        bad.append(f"the pool is negative (${pool:.2f})")
    for b in bots:
        if b.cash < -0.005:
            bad.append(f"{b.id} has negative cash (${b.cash:.2f})")
        if any(not p["qty"] > 0 for p in b.positions):
            bad.append(f"{b.id} holds a bad number of shares")
    if len({b.id for b in bots}) != len(bots):
        bad.append("two bots share a name")
    return bad
