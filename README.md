# Bot Arena

Trading bots that compete to survive. Each bot starts with **$20** and can never get more. If it runs out, it dies. Every month:

1. The bot with the **worst profit that month** is deleted, and whatever money it had left goes into the **pool**. Resting in cash is allowed, as long as it is not the worst.
2. **Rich bots build their own bots:** when a bot has made enough money, it spends $20 of its **own profit** on a child that copies it with small changes (as many as its profit can pay for). Each bot's DNA decides how rich it must be first (`reproduce_at`, $40 or more), so evolution figures out whether making kids pays off.
3. Every $20 in the pool (money left by deleted bots) creates a new bot. The first new bot is a **clone of the best bot** with small random changes, so it can improve.

Your total money in stays at **$60** (3 bots × $20). Nothing else is ever added.

> This is an experiment, not financial advice. Small bots with simple rules often lose money to fees and randomness. Test on paper first.

## How the bots "think"

Each bot has DNA that says:
- **Strategy:** momentum (buy what's rising), mean reversion (buy dips), trend (fast average above slow average), or breakout (new highs), or hold (buy the strongest asset and sit on it for months)
- **Settings:** how far back it looks, when it buys, stop-loss %, take-profit %, how much of its cash it uses per trade, and the longest it will hold
- **Assets it's allowed to trade:** any mix of stocks, ETFs, and crypto from `config.json`

- **News mood (optional gene):** ignore the news, only buy when business news is more upbeat than usual ("follow"), or only buy when it's gloomier than usual ("contrarian", buying the fear)

A bot can hold **several things at once**. Its `slots` gene (1–5) decides how many, and it splits its cash between them. Spreading out means smaller swings. Evolution decides how many slots pay off.

**Their toolbox (and its limits):** bots can buy anything in the `universe` list: big US stocks, sector funds, gold, silver, bonds, international and emerging markets, crypto, and "inverse" funds (SH, PSQ) that rise when the market falls. Once real money is on (and the trust test has passed), `live_universe: "big"` opens up the big market: every S&P 500 and Nasdaq-100 company plus those funds and crypto, about 650 choices, and bots may hunt across all of it. They can **never** borrow, use margin or leverage, short-sell or trade options, because those can lose more than the bot's $20.

## How training works (made hard on purpose)

1. **Learn (2016–2021):** each bot is tested on many random 6-month stretches, including the 2018 drop and the 2020 crash. It scores well only if it makes money in **most** stretches, not one lucky one.
2. **Pick (2022–2023):** the finalists are re-scored on data they never learned from. The 3 best bots that are **different from each other** win.
3. **Test (2024–today):** the full arena rules run on unseen data and get compared with just holding SPY.

## AI forecasters (ready-made models)

Workflow **7 - AI forecasts** runs two free, pre-trained models every weekday at 2:43pm ET, just before trading:

- **Chronos-Bolt** (Amazon): a fast general forecaster, used for the likely price in 5 days.
- **Kronos-mini** (open source, trained on candlesticks from 45+ exchanges): reads the full open/high/low/close/volume picture.

Their forecasts are saved in `data/forecasts.csv`, with a one-time weekly backfill to 2022 so bots can train on them. Two new species use outside knowledge:

- **forecaster:** buys what the AI models expect to rise. When the two models disagree on direction, it doesn't count.
- **quality momentum:** a classic quant-research factor (like Qlib's Alpha158): buys the smoothest, steadiest climbers, not jumpy ones.

They compete under the same rules and the same trust test as every other bot.

## Marathon training (random worlds)

Workflow **3 - Marathon training** trains for many hours (default 24) in made-up market histories. Each world is built from shuffled chunks of real price moves, then hit with random events: crashes, rallies, single-stock shocks, wild-swing periods, flash crashes, slow bear markets, and news shocks (where the market might react, ignore the news, or do the opposite).

- A quarter of the rounds use real 2016–2021 history so the bots stay grounded.
- Progress is saved every 10 minutes. GitHub limits a run to 6 hours, so the workflow restarts itself until the total is reached.
- At the end the bots are tested on real 2024–today data. They're released **only if they beat the bots running now**.
- Cost: a private repo gets 2,000 free GitHub Actions minutes a month, and 24 hours uses about 1,440 of them. If you run out, GitHub just pauses runs until next month. It doesn't charge you unless you've added a payment method and a spending limit.

## News mood (NYT)

The workflow **0 - Collect news mood** uses the New York Times' official Article Search API. It reads business headlines and summaries for each day, scores how positive or negative they are, and saves **one number per day** in `data/news.csv`. No article text is stored.

- Get a free key at developer.nytimes.com: create an app and enable the Article Search API.
- Add it as the repo secret `NYT_API_KEY`.
- The full history (about 2,700 days) takes 2–3 nightly runs to collect because of NYT's daily limits. After that it just adds each new day.
- Then re-run training with **release** and **force** checked, so the bots can learn from the news.

## Setup (one time, about 10 minutes)

1. **Create a GitHub repo** (private is fine) and upload these files.
2. **Turn on Actions:** open the repo's **Actions** tab and enable workflows if GitHub asks.
3. **Train:** go to Actions → **1 - Train and release bots** → **Run workflow**. Leave "release" unchecked the first time, then read the results on the run page.
   - The bots train on real prices from 2016–2023, then get tested on 2024–today, which they've never seen. You'll see how they did compared with just holding SPY.
4. **Release:** run the same workflow again with **release** checked. The top 3 bots go into the arena.
5. **Paper trading (fake money) with Alpaca, optional but recommended:**
   - Make a free account at alpaca.markets and open the **Paper** dashboard.
   - Generate API keys.
   - In the repo: Settings → Secrets and variables → Actions → add `ALPACA_API_KEY` and `ALPACA_SECRET_KEY`.
   - Without keys, the arena runs in **dryrun** mode: pretend trades at real prices.
6. **Daily runs** happen automatically every day (weekends: crypto only, since the stock market is closed; weekend messages only when something happens) on weekdays at about 3:07pm ET (message around 3:10pm). You can also run **2 - Daily trading run** by hand.
7. **Leaderboard:** Settings → Pages → deploy from branch `main`, folder `/docs`. Your arena page goes live at `https://<you>.github.io/<repo>/`.

## Smarter trading

- **Risk-based bet size** (`sizing` gene): "risk" puts less money into wild assets and more into steady ones. "equal" splits evenly.
- **Bot council:** every release adds a council bot that buys what most of the top 5 bots agree on, spread over 3 holdings.
- **Real-world costs:** each buy or sell pays the price gap plus slippage (0.15% for stocks and funds, 0.4% for crypto). Orders fill at the next day's price, so there's no peeking.
- **Fear gauge** (`fear_gate` gene): bots can sit out when the VIX fear index is above their limit. Interest rates and the dollar index are saved too (`data/indicators.csv`).

## Phone notifications (ntfy)

After every trading day, the bots send a summary to the free **ntfy** app: total money, each bot's change, trades, firings, kids and the trust test. They also send one when a marathon finishes. Install ntfy, tap **+**, and subscribe to your private topic, which is stored as the repo secret `NTFY_TOPIC` so it stays hidden even though the code is public. Every weekday at about **7:30am ET** a second message (workflow **5 - Morning plans**) lists what each bot plans to do that day: buy, sell, keep holding (with its stop and target prices), or wait. Workflow **4 - Send a test notification** checks that it works.

## Crash protection

- **Hard loss cap:** no bot can hold a position that's lost more than 25%. Its own stop can be tighter, never looser.
- **Crash watch** (workflow **6 - Crash watch**): checks every hour while the market is open, and every 4 hours on weekends for crypto.
  - S&P 500 down **2%** today → alert on your phone.
  - S&P 500 down **4%** today → bots sell their stocks (crash brake).
  - Any holding down **8%** today, or past its safety stop → that bot sells right away.
  - Buying the dip stays in the daily run, where dip-buying bots can grab bargains.

## Honest testing

- **Point-in-time stock lists:** in every replay of the past, a company only counts if it was *actually* in the S&P 500 that day. Data comes from `data/sp500_membership.csv`. One limit remains: companies that later went bankrupt have no price data, so replays can still be slightly too kind.
- **Walk-forward test** (workflow **8**, monthly): train only on data before a date, trade the next 3 months, slide forward 3 months, and repeat from 2019 to now. That's about 30 truly unseen tests.
- **Monkey test:** in each of those stretches, bots with random DNA play by the same rules. If the evolved bots can't beat random ones, their skill is luck.

## Trust test (must pass before real money)

The daily run refuses real money until all 3 checks pass. The office's Live tab shows them:

1. Walk-forward: beats the S&P 500 in 55%+ of unseen 3-month tests, beats random bots, and grows more overall.
2. The practice run never fell more than 50% from its high (your limit).
3. 20+ days of pretend trading in the arena, also beating the S&P 500.

You get a special phone alert the day the trust test passes (or stops passing), plus readiness check-ins after 20, 40 and 60 trading days.

## Going real money (only when you decide)

All three are required:
1. In `config.json`, set `"mode": "alpaca_live"`.
2. Use your **live** Alpaca API keys in the secrets.
3. Add a secret `ALLOW_LIVE` with the value `yes`.

Fund the live Alpaca account with $60. Turn it off at any time by setting the mode back to `alpaca_paper`.

## The office

`docs/office.html` shows every bot at a desk. Click one to see its money, chart, what it's holding, its settings and the bots it made. Former staff (deleted or broke bots) hang on the wall. **Practice run** replays the released bots on real 2024–today prices with pretend money. It refreshes after every daily run.

## Files

| File | What it does |
|---|---|
| `config.json` | Money rules, which assets can be traded, training size, mode |
| `train.py` | Simulation: trains on real past data, tests on unseen data, releases the top bots |
| `live.py` | Daily run: trades, deaths, monthly judging |
| `arena/engine.py` | The rules: DNA, mutation, buy/sell logic, monthly cycle |
| `arena/sim.py` | Historical simulator and genetic training |
| `arena/report.py` | Builds the leaderboard page in `docs/` |
| `state/arena.json` | Every bot's wallet, DNA, and history (saved after each run) |
