"""Which assets the bots may trade.

config.json "universe" is the core list (funds, gold, bonds, crypto, a few stocks).
With "market": "big", bots train, pretend-trade and later real-trade on the big
market: every S&P 500 and Nasdaq-100 company + that core list (~550 assets).
The company list is refreshed every 30 days from Wikipedia (data/universe_big.json).
"""
from __future__ import annotations

import json
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "data" / "universe_big.json"


def _fetch_index_tickers() -> list[str]:
    from io import StringIO
    import pandas as pd
    import requests
    out = []
    headers = {"User-Agent": "bot-arena/1.0 (personal research project)"}
    for url, col in (("https://en.wikipedia.org/wiki/List_of_S%26P_500_companies", "Symbol"),
                     ("https://en.wikipedia.org/wiki/Nasdaq-100", "Ticker")):
        html = requests.get(url, headers=headers, timeout=30).text
        for t in pd.read_html(StringIO(html)):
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
    if len(names) < 400:
        print(f"Big market list looked wrong ({len(names)} names); using the normal universe.")
        return cfg["universe"]
    tickers = list(dict.fromkeys(cfg["universe"] + names))  # core list first, no duplicates
    CACHE.parent.mkdir(exist_ok=True)
    CACHE.write_text(json.dumps({"saved": time.time(), "tickers": tickers}))
    return tickers


def resolve(cfg: dict) -> dict:
    """config.json "market": "big" -> trade and train on the big market everywhere."""
    if cfg.get("market") == "big":
        cfg = dict(cfg, base_universe=cfg["universe"], universe=big_universe(cfg))
    return cfg
