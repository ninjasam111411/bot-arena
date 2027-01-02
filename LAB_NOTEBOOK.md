# Bot Arena — Lab Notebook

Every experiment goes here: what we tried, why, the rule for "it worked" (written BEFORE the result),
and what happened — wins and failures. Nothing is deleted or rewritten after the fact.

## House rules (pre-registration)

1. Write the hypothesis and the pass rule before running the test.
2. The test is the walk-forward: 31 unseen 3-month stretches since 2019, same seeds as the baseline,
   real trading costs, point-in-time S&P 500 membership, plus random "monkey" teams.
3. A change is switched on only if it beats the baseline on BOTH total growth and the share of
   stretches that beat the S&P 500, AND is better than baseline in most stretches (not one lucky one).
4. Every result is logged, including failures. Many tries means some will look good by luck,
   so a single small win is not trusted.

## Baseline (Dec 7 / Dec 14, 2026)

| Test | $1 becomes | Beat S&P 500 | Beat monkeys |
|---|---|---|---|
| Today's rules (evolved team) | $2.77 | 39% | 65% |
| Just holding the S&P 500 | $2.94 | — | — |

## Experiment 1 — safety rules (Dec 14)
Hypothesis: selling losers faster / spreading bets helps. Pass rule: house rule 3.

| Variant | $1 becomes | Beat S&P | Verdict |
|---|---|---|---|
| Trailing stop 15% | $3.12 | 35% | FAIL: gain came mostly from one stretch (2021); worse in 2025–26 |
| Tighter stop 12% | $2.54 | 39% | FAIL |
| No crowding | $2.22 | 39% | FAIL |
| Trailing stop 10% | $1.58 | 26% | FAIL |
| No crowding + trail 15% | $1.45 | 26% | FAIL |

Lesson: quick exits mostly sell right before the bounce.

## Experiment 2 — research bots with fixed published settings (Dec 14)
Hypothesis: well-studied rules (Antonacci dual momentum; AQR-style multi-horizon trend) added to the
team help, and can't be overfit by our search. Pass rule: house rule 3.

| Variant | $1 becomes | Beat S&P | Verdict |
|---|---|---|---|
| + trend ensemble | $2.29 | 32% | FAIL |
| + both research bots | $2.32 | 35% | FAIL |
| + dual momentum (GEM) | $1.97 | 32% | FAIL |
| + both + trail 15% | $1.55 | 23% | FAIL |

Lesson: in this short-window, monthly-firing arena, even published strategies trail the index.

## Experiment 3 — robust training score (Dec 19) — PRE-REGISTERED, results pending
Hypothesis: evolution picks lucky bots because it scores them on their *average* round. Research on
robust genetic programming (scoring on random segments, rewarding consistency) suggests judging each
bot partly by a bad-but-typical round (10th or 25th percentile) finds bots that generalize better.
Pass rule: house rule 3, compared against the Dec 14 baseline.

Variants: robust_q25, robust_q10, robust_q25 + trend ensemble.

Results (run finished Dec 19-20; written up late, Dec 30):

| Variant | $1 becomes | Beat S&P | Better than baseline | Verdict |
|---|---|---|---|---|
| robust_q25 | $2.03 | 26% | 15 of 31 | FAIL |
| robust_q10 | $2.09 | 29% | 14 of 31 | FAIL |
| robust_q25 + trend ensemble | $8.49 | 42% | 19 of 31 | UNCONFIRMED: meets the numbers, not switched on |

Why unconfirmed: one stretch (Oct-Dec 2023) went $60 -> $159. Without that stretch it is $3.20, against
$2.65 for the baseline and $2.63 for the S&P 500. The cause of the jump was not traced (SOL rose about
6x in that period, so a crypto holding is the likely reason). It is also the best of 12 variants tried, so
luck is a real possibility, and it still trailed the S&P 500 in 18 of 31 stretches.
Next step: repeat with different random seeds before trusting it.

## Experiment 4 — is the promising version real or lucky? (Dec 30) — PRE-REGISTERED, result: FAIL
Hypothesis: robust_q25 + trend ensemble really is better than today's rules, not just a lucky run.
Test: repeat the full walk-forward with 5 new random seeds for BOTH today's rules and the new version
(10 runs). The history is the same, so this checks luck in the training, not luck in the market.

Pass rule (all four needed, medians across the 5 seeds, computed by compare_seeds.py):
1. Growth beats both the baseline and the S&P 500.
2. Still true after removing each run's single luckiest stretch.
3. Beats the S&P 500 in a larger share of stretches than the baseline does.
4. Beats the same-seed baseline in at least 4 of 5 seeds.

If it passes it joins PAPER trading only. The real-money trust test is unchanged.

Results (all 10 runs finished Dec 30). Medians across 5 seeds, S&P 500 = $2.94:

| | $1 becomes | Without luckiest stretch | S&P without that stretch | Beat S&P |
|---|---|---|---|---|
| Today's rules | $2.56 | $1.97 | $2.78 | 35.5% |
| New version | $3.44 | $2.49 | $2.78 | 38.7% |

Range by seed: today's rules $1.84-$3.35, new version $1.64-$6.03.

1. Growth beats baseline and S&P: PASS
2. Still true without the luckiest stretch: FAIL (beats baseline, loses to the S&P 500)
3. Beats S&P in more stretches than baseline: PASS
4. Beats same-seed baseline in 4+ of 5 seeds: PASS (4 of 5)

Verdict: FAIL (all four were needed). Nothing switched on. The original $8.49 was not reproduced by any
seed. The new version looks better than today's rules, but its edge over the S&P 500 depends on one
lucky stretch per run.

## Experiment 5 — S&P core + bots, live with pretend money (Dec 31) — PRE-REGISTERED, running
Why: 12 variants tried, none reliably beat holding the S&P 500. So most money should just hold it.
Plan: pretend $100, 80% in SPY left alone, 20% follows the live bot arena. Starts at the first run with
same-day stock prices. The bots, their rules and the trust test are unchanged.

What history suggests (blending the 5 baseline runs of Experiment 4, reset to 80/20 each quarter; medians):

| | $1 becomes since 2019 | Worst 3 months |
|---|---|---|
| All bots | $2.56 | -12% |
| 80/20 | $2.94 (range $2.73-$3.08) | -17% |
| All S&P 500 | $2.94 | -21% |

So the honest expectation is: about the S&P 500's return with somewhat smaller dips, not more profit.

Judged at the first market-day run on or after March 31, 2027: is the plan ahead of the same $100 all in
SPY, after costs and dividends? If not, the bots have not earned a slice and the recommendation for any
real money is SPY alone. If yes, it is encouraging but one quarter is not proof; real money still needs
the trust test.

## Bug fixed Dec 31 — stale prices
Yahoo sometimes had no same-day stock prices when the run started, and the bots silently used the previous
day's. Confirmed against published SPY closes for the evening runs of Dec 16, 21 and 29. No wrong trade
prices were found on those runs and current values match real closes, but the bots could not react on those
days. Now the run waits, tries a second source, and if prices are still missing it does not trade stocks.
Also: pretend stock trades no longer happen on market holidays.

## Bug fixed Jan 1, 2027 — trust test counted a fired bot's money twice
After the first monthly firing, trust check 3 showed "bots +18.6% vs S&P 500 +0.6%" and passed. The fired
bot's $19.40 was counted both in its old history and in the pool. The true figure was -0.9%, a fail. Real money was
never at risk: the other two checks were failing and live mode was off. The check now adds up living bots
plus the pool, once each. The pass rules themselves did not change.

## Reliability overhaul (Jan 1, 2027)
No trading strategy was changed. Found and fixed:
- **Late timer.** GitHub started scheduled runs 5-7 hours late and skipped many, so the crash watch really ran about
  once a day, after the market had closed. Now one hourly check (tick.py) does whatever is due when it really starts.
  Still not guaranteed on time; the Cloudflare timer would fix that properly.
- **Stock splits** looked like crashes and would have triggered fake safety sales. Now handled, once per holding.
- **Dividends** were never paid to the bots, while the S&P 500 comparison included them. Now paid (pretend mode).
- **Missing or strange prices:** the last known price is kept and that stock is not traded.
- **Sell then re-buy the same day** after a crash-watch sale is blocked (it only paid fees twice).
- **Dates** are now US Eastern; they were a day ahead for evening runs.
- **Trust test** counts only days the market was open (stricter than before).
- **Books are checked every run:** if money appears or vanishes, nothing is saved and an alert is sent.
- **Clone rule (owner let Claude choose):** the first clone each month may start with what the fired bot left, $5-$20.
  This also applies in the simulator, so new walk-forward results are not exactly comparable with older ones.
- Tests: money rules, plus five pretend months with outages, splits, bad prices and a crash. They run on every code change.

Still to do before any real money: handle partly-filled sell orders at the broker, and get runs on time.

## PC timer (Jan 1, 2027)
Owner's idea: a tiny Windows task on their PC asks GitHub to run the check every 5 minutes (pc-timer/). Weekdays
7:00am-4:15pm ET, plus hourly catch-up in the evening and on weekend afternoons. GitHub's own hourly timer stays as
the backup for when the PC is off. Failure alerts are now sent only for the first failure in a row.
