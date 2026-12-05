"""Daily news mood from the New York Times Article Search API (official, free key).

Only headlines + short summaries are read, turned into ONE number per day
(average sentiment), and saved. No article text is stored.
"""
from __future__ import annotations

import os
import time
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
NEWS = ROOT / "data" / "news.csv"
URL = "https://api.nytimes.com/svc/search/v2/articlesearch.json"
FILTER = 'section.name:("Business Day" "Business" "Your Money" "Economy") OR news_desk:("Business" "Business Day" "Financial")'


def _analyzer():
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
    return SentimentIntensityAnalyzer()


def load_news() -> pd.DataFrame:
    if NEWS.exists():
        return pd.read_csv(NEWS, index_col=0, parse_dates=True)
    return pd.DataFrame(columns=["articles", "tone"])


def fetch_day(day: date, key: str, sia) -> tuple[int, float] | None:
    import requests
    d = day.strftime("%Y%m%d")
    r = requests.get(URL, params={"api-key": key, "begin_date": d, "end_date": d,
                                  "fq": FILTER, "sort": "relevance"}, timeout=30)
    if r.status_code == 429:
        return None
    r.raise_for_status()
    docs = (r.json().get("response") or {}).get("docs") or []
    scores = []
    for doc in docs:
        text = " ".join(filter(None, [(doc.get("headline") or {}).get("main"), doc.get("abstract")]))
        if text:
            scores.append(sia.polarity_scores(text)["compound"])
    return len(scores), (sum(scores) / len(scores) if scores else float("nan"))


def collect(start: str, end: str | None = None, max_calls: int = 1500, pause: float = 6.5,
            newest_first: bool = False, log=print) -> pd.DataFrame:
    """Fill in missing weekdays between start and end. Safe to re-run: picks up where it left off."""
    key = os.environ.get("NYT_API_KEY")
    if not key:
        log("No NYT_API_KEY set - skipping news.")
        return load_news()
    sia = _analyzer()
    df = load_news()
    have = {d.date() for d in df.index}
    end_d = date.fromisoformat(end) if end else date.today() - timedelta(days=1)
    days = [d.date() for d in pd.bdate_range(start, end_d) if d.date() not in have]
    if newest_first:
        days.reverse()
    log(f"News: {len(days)} days missing, fetching up to {max_calls}")
    rows, calls = [], 0
    for day in days:
        if calls >= max_calls:
            break
        res = fetch_day(day, key, sia)
        calls += 1
        if res is None:  # rate limited - wait a minute and try once more
            time.sleep(60)
            res = fetch_day(day, key, sia)
            calls += 1
            if res is None:
                log("NYT daily limit reached - will continue next run.")
                break
        rows.append({"date": pd.Timestamp(day), "articles": res[0], "tone": res[1]})
        if len(rows) % 50 == 0:
            log(f"  ...{len(rows)} days done (latest {day})")
            _save(df, rows)
        time.sleep(pause)
    return _save(df, rows)


def _save(df, rows):
    if rows:
        add = pd.DataFrame(rows).set_index("date")
        df = pd.concat([df[~df.index.isin(add.index)], add]).sort_index()
        NEWS.parent.mkdir(exist_ok=True)
        df.to_csv(NEWS)
        rows.clear()
    return df


def news_signal(index: pd.DatetimeIndex) -> pd.Series:
    """News mood z-score per trading day: today's tone vs the last ~3 months.
    Positive = news is more upbeat than usual. NaN when there's no data."""
    df = load_news()
    if df.empty:
        return pd.Series(float("nan"), index=index)
    tone = df["tone"].astype(float).reindex(index).ffill(limit=3)
    smooth = tone.rolling(3, min_periods=1).mean()
    z = (smooth - tone.rolling(63, min_periods=20).mean()) / tone.rolling(63, min_periods=20).std()
    return z
