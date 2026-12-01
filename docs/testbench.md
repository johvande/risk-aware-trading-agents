# The test bench for the trend rule

The bench answers one question before any change to the trend rule is tried: **can a result be told from luck?**
It is fix 5 of the proposal *"five fixes to look for real alpha in the trend rule"* and follows its rules. It adds no
return by itself. Code: `src/riskaware/research/testbench/`. Tests: `tests/test_testbench.py`.

## What it adds to the research harness

| Need | Harness before | Bench |
|---|---|---|
| History | three frozen single years (2020, 2022, 2026) | a long market built on your machine, 2003 to 2025 (`scripts/build_long_market.py`) |
| Stock list | 56 of today's megacaps, every year | re-formed each January from the S&P 500 members known then (top 100 by traded value) |
| Delisted stocks | none | kept, sold at their last traded price |
| Yardstick for skill | return minus SPY, no t-statistic | alpha against the equal-weight basket of the same list, Newey-West t-statistic; SPY second |
| Luck control | none across rules | Holm across the 4 primary rules, random-stock and random-date twins, deflated Sharpe (reported only) |
| Slots | one count per run | 5, 8, 10, 12, 15 and 20, always shown together |
| Test discipline | none | design years 2005-2012, frozen settings, test years 2013-2025, a budget of 8 rules |
| Belgian costs | none | "worth trading" check: 0.35% stock exchange tax and 10% capital gains tax, haircut 50% (25%/75% shown) |

## Rules written down before the first run

- **Design years** 2005 to 2012: explore freely; every run is logged in `ledger.jsonl`.
- **Test years** 2013 to 2025, run once without interruption. Every day of **2020 and 2022 is left out** of every
  statistic and pass mark. The same figures over all 13 years stand next to them, labelled **contaminated**, with no
  pass mark.
- **Freezing.** `freeze` writes a rule's strategy and parameters with a hash. A test run of a rule that is not frozen
  is refused.
- **Budget.** At most 8 distinct rules on the test years (1 reference, 4 primary, up to 3 secondary). The ninth is
  refused. Re-running the same frozen rule spends nothing. Twin runs do not count.
- **Stock list.** On the last trading day of year Y-1: S&P 500 members on that day, listed, with at least 126 bars,
  ranked by median daily traded value (close x volume) over 63 days; the top 100 may be bought during Y. A rule keeps
  holdings that drop off the list until its own exit. Traded value stands in for market value (no shares-outstanding
  history in the price data).
- **Equal-weight basket.** Buys the year's list in equal amounts at the previous year's last close (the first year:
  its first close), holds without rebalancing, re-forms each January. A delisted stock is held at its last price.
- **Main figures** are at 10 slots (the paper's setting).
- **Costs.** Skill is judged after the repo's "realistic" trading costs only (layer A). The Belgian taxes (B and C)
  belong only in the "worth trading" check.
- **No look-ahead.** Decisions after a day's close, fills at the next open. The repo's leak check (random prices after
  three cut days) runs on every bench run at 10 slots. The stock list uses only data before the year starts; a test
  poisons everything after 31 December and gets the same list.

## Verdicts

| Verdict | Takes, on the 11 clean test years |
|---|---|
| shown | alpha vs basket > 0 and clears the Holm bar (best of 4: one-sided p ≤ 0.0125, t ≈ 2.24) and the 3 core checks hold |
| promising, not shown | alpha > 0 with t ≥ 0.84 (one-sided p < 0.20) and the 3 core checks hold |
| not shown | anything else. Never "no alpha" |

Core checks: alpha positive at 5 of the 6 slot counts; the rule beats 90% of the runs of the twin named in its fix
(record it as `fix_twin.share_beaten` in the run's results); alpha against SPY positive. A check that was not run does
not hold. Fix 3 is judged on the change in Sharpe ratio instead (`skill.sharpe_change`, bootstrap 95% range above 0).

`python -m riskaware.research.testbench power --years 11` prints the power table: a typical good edge ratio of 0.3
reaches "shown" about 26% of the time alone and about 11% after Holm.

**Data without delisted stocks gives no verdict.** If the long market has no membership history, or its manifest says
`survivorship_complete: false` (the free Yahoo build), every result is labelled *description only* and `verdicts`
returns no pass mark.

## Building the data (on your machine)

```bash
pip install yfinance
python scripts/build_long_market.py          # ~/.riskaware/research/long
```

Membership comes from the public S&P 500 lists (old tickers of renamed companies are moved to their current
ticker) by Farrell Aultman (github.com/fja05680/sp500, MIT licence); prices
from Yahoo Finance; cash is BIL, with a stand-in from the 13-week T-bill yield before BIL existed (May 2007). The
manifest records, per year, how many members had prices. Yahoo keeps few delisted stocks, so this build is
`survivorship_complete: false`. A vendor with delisted stocks can fill the same folder format (see
`testbench/market.py`); its manifest then says `survivorship_complete: true`.

## Running

```bash
python -m riskaware.research.testbench run --name baseline --role reference                 # design years
python -m riskaware.research.testbench freeze --name baseline --role reference
python -m riskaware.research.testbench run --name baseline --role reference --phase test    # spends 1 of 8
python -m riskaware.research.testbench verdicts
python -m riskaware.research.testbench worth --run ~/.riskaware/research/testbench/runs/test-baseline-<hash>
```

Each run folder holds `results.json`, `report.md`, `equity.csv` (rule, basket, SPY, cash rate) and `trades.csv`.

## Regression check

Through the bench, with the bundled data and today's 56 megacaps, the unchanged `swing_trend` (news off, realistic
costs, 10 slots) gives the reproduced baseline: +20.46% in 2026, -7.06% in 2022, +35.68% in 2020, and the basket gives
the paper's equal weight: +11.42%, -12.35%, +40.07% (`test_bench_reproduces_the_paper_baseline`).

## Known limits

- The cash-out price of a delisted stock is its last traded price. Only CRSP records what holders received.
- A ticker reused by another company can point at the wrong prices; such spells show up as members without prices.
- The "worth trading" defaults for the tracker's tax rate and cap and the carry-forward of the capital gains
  exemption are from memory and must be checked against the legal text. Currency, dividend tax and the rules for
  speculative transactions are left out. Not tax advice.
- Twins replay round trips at their entry weight without costs; they compare like with like, not the backtest's
  exact numbers.
- The random-date twin draws both the date and the stock at random (a random trader with the rule's turnover). Keeping
  the rule's own stocks, as first proposed, leaks the future: on pure random walks that twin earned about +12% a year.
- Renamed companies (FISV -> FI, ABC -> COR, ...) are moved to their current ticker (`build.RENAMES`). A ticker reused
  by an unrelated company that still has prices (old Chubb `CB` is now ACE's history) is not caught.
