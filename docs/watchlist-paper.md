# Paper trading the trend rule on a watchlist

`scripts/watchlist_paper.py` runs the unchanged `swing_trend` rule (EMA20/50 cross, close above EMA200, news off) on a
fixed list of names with **paper money only**. Code: `src/riskaware/research/watchlist.py`. Tests:
`tests/test_watchlist.py`.

## Why not `riskaware run`

The go/stop rules for real money ask that every paper decision match the backtest. `riskaware run` decides at 15:40
New York, before the close, through the risk manager (cash floor, caps, limit orders). The backtest decides after the
close and fills at the next open with plain execution. So the ledger runs the backtester itself each evening, from
the paper start date, and records each day's decisions the first time it sees them (`journal.jsonl`, never
changed). Every later run replays all days and compares: that is the decision-match check. A day first recorded after
the next open is marked *late*.

## Settings and why

| Setting | Value | Why |
|---|---|---|
| Slots | 10, each new position 10% of the account | the paper's setting; the go/stop cap is 10% per stock. With 9 names the slots never fill, so no signal is ever refused (the slot problem of the baseline cannot occur) and at least 10% stays in cash |
| Costs | `realistic` (5 bps + part of the overnight gap + size impact) | same as the baseline runs |
| News | off | no licensed headline feed; the reproducible baseline is news off |
| Prices | Yahoo daily bars from 2015-01-02, total return | an EMA depends on its first bar, so the first day never moves |
| Short histories | a name trades only from its 200th bar | the package computes EMA200 only from bar 200; a shorter stand-in would be a different, untested rule and break the decision match. The report shows each name's bar count and when it becomes tradable |

Changing any setting needs `init --new`, which starts a new ledger and keeps the old one.

## What the ledger is not

The fills are the backtester's modelled fills at the real next open. No order goes to a broker, so it does not test
order handling, partial fills or a broker's own prices. Sending the same orders to a broker's paper account (Alpaca
or Interactive Brokers, both have adapters in `riskaware/brokers`) is a later step.

## Commands

```bash
pip install yfinance
python scripts/watchlist_paper.py init --cash 100000      # after the close: freeze settings, start at the last close
python scripts/watchlist_paper.py run                     # every weekday evening after 23:00 Belgian time
python scripts/watchlist_paper.py schedule                # optional launchd job, weekdays 23:15
python scripts/watchlist_paper.py backtest --from 2019-01-02   # the past: description only, with hindsight
```

Files: `~/.riskaware/watchlist-paper/` holds `settings.json`, `journal.jsonl`, `fills.csv`, `reports/<day>.md` and
the bars each run used (`data/`). `run` exits with code 2 when a recorded decision no longer matches.
