"""Which assets the bots may trade.

Pretend trading and training use config.json "universe" (33 assets).
Once REAL money is on (mode alpaca_live, trust test passed), and config.json
"live_universe" is "big", bots get the big market instead: every S&P 500 and
Nasdaq-100 company + the funds and crypto in "universe". The list is refreshed
every 30 days from Wikipedia and saved in data/universe_big.json.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "data" / "universe_big.json"


def _fetch_index_tickers() -> list[str]:
    import pandas as pd
    out = []
    for url, col in (("https://en.wikipedia.org/wiki/List_of_S%26P_500_companies", "Symbol"),
                     ("https://en.wikipedia.org/wiki/Nasdaq-100", "Ticker")):
        for t in pd.read_html(url):
            if col in t.columns:
                out += [str(s).replace(".", "-").strip() for s in t[col].tolist()]
                break
    return out


def big_universe(cfg: dict) -> list[str]:
    if CACHE.exists():
        c = json.loads(CACHE.read_text())
        if time.time() - c.get("saved", 0) < 30 * 86400 and c.get("tickers"):
            return c["tickers"]
    try:
        names = _fetch_index_tickers()
    except Exception as e:
        print(f"Big market list unavailable ({e}); using the normal universe.")
        return cfg["universe"]
    tickers = list(dict.fromkeys(names + cfg["universe"]))  # keep order, no duplicates
    CACHE.parent.mkdir(exist_ok=True)
    CACHE.write_text(json.dumps({"saved": time.time(), "tickers": tickers}))
    return tickers


def for_today(cfg: dict, real_money: bool) -> tuple[list[str], bool]:
    """Returns (tickers, scan_all). scan_all = bots may pick from every ticker, not just their own list."""
    if real_money and cfg.get("live_universe") == "big":
        return big_universe(cfg), True
    return cfg["universe"], False
