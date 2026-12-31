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
