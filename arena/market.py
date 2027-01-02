"""When is the US stock market open? (NYSE full-day holidays; half days count as open.)"""
import datetime as dt
from functools import lru_cache

import pandas as pd
from pandas.tseries.holiday import (AbstractHolidayCalendar, GoodFriday, Holiday, USLaborDay, USMartinLutherKingJr,
                                    USMemorialDay, USPresidentsDay, USThanksgivingDay, nearest_workday,
                                    sunday_to_monday)


class _NYSE(AbstractHolidayCalendar):
    rules = [Holiday("New Year", month=1, day=1, observance=sunday_to_monday), USMartinLutherKingJr, USPresidentsDay,
             GoodFriday, USMemorialDay, Holiday("Juneteenth", month=6, day=19, observance=nearest_workday),
             Holiday("Independence Day", month=7, day=4, observance=nearest_workday), USLaborDay, USThanksgivingDay,
             Holiday("Christmas", month=12, day=25, observance=nearest_workday)]


@lru_cache(maxsize=None)
def _holidays(year: int) -> frozenset:
    return frozenset(d.date() for d in _NYSE(name=f"nyse{year}").holidays(f"{year}-01-01", f"{year}-12-31"))


def now_et() -> pd.Timestamp:
    return pd.Timestamp.now(tz="America/New_York")


def is_market_day(day: dt.date | None = None) -> bool:
    day = day or now_et().date()
    return day.weekday() < 5 and day not in _holidays(day.year)


def today_et() -> str:
    return now_et().strftime("%Y-%m-%d")


def stock_actions(symbol: str) -> list[tuple[str, float, float]]:
    """[(day, split factor or 0, dividend per share or 0)] from Yahoo."""
    import yfinance as yf
    df = yf.Ticker(symbol).actions
    if df is None or not len(df):
        return []
    return [(t.strftime("%Y-%m-%d"), float(r.get("Stock Splits", 0) or 0), float(r.get("Dividends", 0) or 0))
            for t, r in df.iterrows()]


def corporate_actions(bots, log, pay_dividends: bool = True, lookup=stock_actions) -> None:
    """Keep holdings right when a company splits its stock or pays a dividend.

    Without this a 2-for-1 split looks like a 50% crash and the safety stop sells at a fake loss.
    Each event is applied once per holding (remembered in pos["ca_done"]), so running often is safe."""
    today, cache = today_et(), {}
    for b in bots:
        if not b.alive:
            continue
        for pos in b.positions:
            sym = pos["symbol"]
            if sym.endswith("-USD"):
                continue
            # older holdings were labelled in UTC, one day ahead of the evening they were bought
            bought = pos.setdefault("bought", str((pd.Timestamp(pos["entry_date"]) - pd.Timedelta(days=1)).date()))
            if sym not in cache:
                try:
                    cache[sym] = lookup(sym)
                except Exception as e:
                    print(f"Split/dividend lookup failed for {sym}: {e}")
                    cache[sym] = []
            done = pos.setdefault("ca_done", [])
            new = [a for a in cache[sym] if bought < a[0] <= today]
            for day, split, _ in new:
                if split and split != 1 and f"{day}:split" not in done:
                    pos["qty"] *= split
                    pos["entry_price"] /= split
                    if "peak" in pos:
                        pos["peak"] /= split
                    done.append(f"{day}:split")
                    log(f"{b.id}: {sym} split {split:g}-for-1, shares adjusted")
            for day, _, div in new:
                if div and pay_dividends and f"{day}:div" not in done:
                    b.cash = round(b.cash + pos["qty"] * div, 6)
                    done.append(f"{day}:div")
                    log(f"{b.id} got a ${pos['qty'] * div:.3f} dividend from {sym}")
