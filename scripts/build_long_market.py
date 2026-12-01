"""Build the test bench's long market on your machine: S&P 500 members since 2004 and their daily bars, 2003-2025.

    pip install yfinance
    python scripts/build_long_market.py                      # writes ~/.riskaware/research/long
    python scripts/build_long_market.py --out ./long --start 2003-01-01 --end 2025-12-31

What it does (see riskaware/research/testbench/build.py):

1. reads the S&P 500 membership history (github.com/fja05680/sp500, MIT licence; or ``--membership-csv`` for a copy
   you downloaded) and turns it into spells per ticker;
2. moves renamed companies (FISV -> FI, ABC -> COR, ...) to their current ticker, and downloads from Yahoo Finance the daily bars of every ticker that was a member at some point from a year before
   ``--first-year`` to ``--end``, plus SPY, BIL and the 13-week T-bill yield (for cash before BIL existed);
3. writes market_long.csv.gz, membership.csv and manifest_long.json, with the SHA-256 of each file and, for every
   year, how many members had prices. Yahoo keeps few delisted stocks, so that count is well below 100% in early
   years: the bench then labels every result "description only".

The data stays on your machine; Yahoo's terms allow personal use only. The run takes about 10 to 20 minutes.
"""

from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path

import pandas as pd

from riskaware.config import RISKAWARE_HOME
from riskaware.research.testbench import build as B


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", default=str(RISKAWARE_HOME / "research" / "long"))
    ap.add_argument("--membership-csv", help="a local copy of the fja05680 'date,tickers' file (default: download)")
    ap.add_argument("--start", default="2003-01-01", help="first day of prices (a year of warm-up before 2005)")
    ap.add_argument("--end", default="2025-12-31")
    ap.add_argument("--first-year", type=int, default=2005)
    args = ap.parse_args()
    start, end = date.fromisoformat(args.start), date.fromisoformat(args.end)
    snaps = pd.read_csv(args.membership_csv or B.FJA05680_URL)
    spells = B.membership_spells(snaps)
    tickers = B.members_between(spells, date(args.first_year - 1, 1, 1), end)
    print(f"{len(tickers)} tickers were S&P 500 members between {args.first_year - 1} and {end.year}")
    targets = sorted({B.RENAMES[t] for t in tickers if t in B.RENAMES} - set(tickers))
    raw = B.download_yahoo([*tickers, *targets, "SPY", "BIL", "^IRX"], start, end)
    frames = {}
    for s, df in raw.items():
        t = B.tidy(s, df)
        t = t[(t["date"] >= start.isoformat()) & (t["date"] <= end.isoformat())]
        if len(t):
            frames[s] = B.frames_from_rows(t)[s]
    if "SPY" not in frames or "^IRX" not in frames:
        raise SystemExit("SPY or ^IRX did not download; try again later (Yahoo limits how often it answers)")
    frames["BIL"] = B.cash_standin(frames.pop("^IRX"), frames.get("BIL"))
    spells, renamed = B.apply_renames(spells, frames)
    print(f"{len(renamed['applied'])} renamed tickers moved to their current ticker; refused: {renamed['refused']}")
    years = list(range(args.first_year, end.year + 1))
    man = B.write_folder(Path(args.out).expanduser(), frames, spells, {
        "source": "Yahoo Finance daily bars via yfinance (auto_adjust=False, actions=True)",
        "membership": "S&P 500 membership since 1996, github.com/fja05680/sp500 (MIT licence)",
        "cash": "BIL from 2007-05-30; before that the 13-week T-bill yield (^IRX) / 252 per day",
        "renames": renamed, "survivorship_complete": False}, years)
    print(f"wrote {args.out}: {man['symbols']} symbols, {man['first']} to {man['last']}")
    for y, c in man["coverage"]["by_year"].items():
        print(f"  {y}: {c['with_prices']} of {c['members']} members on the last day of {int(y) - 1} have prices")


if __name__ == "__main__":
    main()
