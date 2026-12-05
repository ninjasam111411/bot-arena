# Bot Arena

Trading bots that compete to survive. Each bot starts with **$20** and can never get more. If it runs out, it dies. Every month:

1. The **worst** bot is deleted, and whatever money it had left goes into the **pool**.
2. Any bot worth **$40 or more** donates **$20** to the pool.
3. Every $20 in the pool creates a new bot. The first new bot is a **clone of the best bot** with small random changes, so it can improve.

Your total money in stays at **$60** (3 bots × $20). Nothing else is ever added.

> This is an experiment, not financial advice. Small bots with simple rules often lose money to fees and randomness. Test on paper first.

## How the bots "think"

Each bot has DNA that says:
- **Strategy:** momentum (buy what's rising), mean reversion (buy dips), trend (fast average above slow average), or breakout (new highs)
- **Settings:** how far back it looks, when it buys, stop-loss %, take-profit %, how much of its cash it uses per trade, and the longest it will hold
- **Assets it's allowed to trade:** any mix of stocks, ETFs, and crypto from `config.json`

A bot holds one thing at a time, or cash.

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
6. **Daily runs** happen automatically on weekdays at 2:30pm ET. You can also run **2 - Daily trading run** by hand.
7. **Leaderboard:** Settings → Pages → deploy from branch `main`, folder `/docs`. Your arena page goes live at `https://<you>.github.io/<repo>/`.

## Going real money (only when you decide)

All three are required:
1. In `config.json`, set `"mode": "alpaca_live"`.
2. Use your **live** Alpaca API keys in the secrets.
3. Add a secret `ALLOW_LIVE` with the value `yes`.

Fund the live Alpaca account with $60. Turn it off at any time by setting the mode back to `alpaca_paper`.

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
