"""Judge Experiment 4 by the rule written in LAB_NOTEBOOK.md before it ran."""
import json
import statistics as st
from math import prod
from pathlib import Path

D = Path(__file__).resolve().parent / "state" / "experiments"
SEEDS = [10000, 20000, 30000, 40000, 50000]


def stats(name):
    w = json.loads((D / f"{name}.json").read_text())["windows"]
    b = [x["bots"] / 60 for x in w]
    s = [x["spy"] / 60 for x in w]
    i = b.index(max(b))  # drop this run's single luckiest stretch
    return {"growth": prod(b), "spy": prod(s), "growth_x": prod(b[:i] + b[i + 1:]), "spy_x": prod(s[:i] + s[i + 1:]),
            "beat_spy": sum(x > y for x, y in zip(b, s)) / len(w), "n": len(w)}


R = {a: [stats(f"e4_{a}_{s}") for s in SEEDS] for a in ("base", "robust_trend")}
for a, rows in R.items():
    print(a)
    for sd, r in zip(SEEDS, rows):
        print("  ", sd, {k: round(v, 3) for k, v in r.items()})
m = {a: {k: st.median(r[k] for r in rows) for k in rows[0]} for a, rows in R.items()}
v, b = m["robust_trend"], m["base"]
checks = {
    "1 median growth beats baseline and S&P": v["growth"] > b["growth"] and v["growth"] > v["spy"],
    "2 still true without each run's luckiest stretch": v["growth_x"] > b["growth_x"] and v["growth_x"] > v["spy_x"],
    "3 beats S&P in more stretches than baseline": v["beat_spy"] > b["beat_spy"],
    "4 beats same-seed baseline in 4+ of 5 seeds": sum(x["growth"] > y["growth"] for x, y in zip(R["robust_trend"], R["base"])) >= 4,
}
print("medians", {a: {k: round(x, 3) for k, x in d.items()} for a, d in m.items()})
for k, ok in checks.items():
    print("PASS" if ok else "FAIL", k)
print("VERDICT:", "PASS" if all(checks.values()) else "FAIL")
