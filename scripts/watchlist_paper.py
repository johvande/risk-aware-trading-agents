"""Paper trading the trend rule on a watchlist: one command each evening, a ledger nobody can rewrite.

    pip install yfinance
    python scripts/watchlist_paper.py init --cash 100000          # once: freeze the settings (start = last close)
    python scripts/watchlist_paper.py run                         # every evening after 23:00 Belgian time
    python scripts/watchlist_paper.py backtest --from 2019-01-02  # the past, description only (hindsight)
    python scripts/watchlist_paper.py schedule                    # optional: run it at 23:15 on weekdays (launchd)

Paper money only. Nothing here talks to a broker or needs an API key. Prices come from Yahoo, on your machine.
Files go to ~/.riskaware/watchlist-paper: settings.json, journal.jsonl (the frozen decisions), one report per
day in reports/, and the bars each run used in data/. See src/riskaware/research/watchlist.py for the logic.
"""

from __future__ import annotations

import argparse
import json
import plistlib
import shutil
import sys
from datetime import date, datetime, timezone
from pathlib import Path

import pandas as pd

from riskaware.research import watchlist as W
from riskaware.research.testbench.build import download_yahoo, frames_from_rows, tidy


def load_bars(symbols: list[str], first: str, keep: Path | None = None) -> dict[str, pd.DataFrame]:
    raw = download_yahoo(list(dict.fromkeys([*symbols, *W.EXTRA])), date.fromisoformat(first), date.today())
    if "SPY" not in raw:
        sys.exit("Yahoo sent no SPY bars; try again in a few minutes")
    rows = pd.concat([tidy(s, df) for s, df in raw.items()], ignore_index=True)
    frames = W.complete_bars(frames_from_rows(rows), datetime.now(timezone.utc))
    if keep is not None:
        keep.mkdir(parents=True, exist_ok=True)
        last = frames["SPY"].index[-1].date()
        rows[pd.to_datetime(rows["date"]) <= pd.Timestamp(last)].to_csv(keep / f"bars-{last}.csv.gz", index=False)
    return frames


def settings_path(home: Path) -> Path:
    return home / "settings.json"


def cmd_init(a: argparse.Namespace) -> None:
    home = Path(a.home).expanduser()
    sp = settings_path(home)
    if sp.exists() and not a.new:
        sys.exit(f"{sp} exists: the ledger has started. To start over with other settings, add --new (the old ledger "
                 "is kept in a dated folder).")
    if sp.exists():
        old = home.parent / f"{home.name}-until-{date.today()}"
        shutil.move(str(home), str(old))
        print(f"old ledger moved to {old}")
    start = a.start
    if start is None:
        frames = load_bars(["SPY"], "2026-01-02")
        start = str(frames["SPY"].index[-1].date())
    st = W.Settings(tuple(s.upper() for s in a.symbols), start, cash=float(a.cash), slots=int(a.slots), costs=a.costs)
    home.mkdir(parents=True, exist_ok=True)
    sp.write_text(json.dumps(st.to_json(), indent=2), encoding="utf-8")
    print(f"ledger started: decides from the close of {start}, {st.cash:,.0f} paper money, {st.slots} slots, "
          f"{len(st.symbols)} names. Settings {st.digest()} written to {sp}")


def cmd_run(a: argparse.Namespace) -> None:
    home = Path(a.home).expanduser()
    sp = settings_path(home)
    if not sp.exists():
        sys.exit("no ledger yet: run `python scripts/watchlist_paper.py init --cash 100000` first")
    st = W.Settings.from_json(json.loads(sp.read_text(encoding="utf-8")))
    frames = load_bars(list(st.symbols), st.data_start, home / "data")
    rep = W.replay(frames, st)
    if rep is None:
        print(f"the first close to decide on is {st.start}; nothing to do yet")
        return
    match = W.sync_journal(home / "journal.jsonl", rep, st, datetime.now(timezone.utc))
    go = W.go_progress(st, W.read_journal(home / "journal.jsonl"), rep.trades, rep.last_day)
    text = W.render(st, rep, frames, match, go)
    out = home / "reports" / f"{rep.last_day}.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    rep.trades.to_csv(home / "fills.csv", index=False)
    print(text)
    print(f"report saved to {out}")
    if match["mismatches"]:
        sys.exit(2)


def cmd_backtest(a: argparse.Namespace) -> None:
    syms = [s.upper() for s in a.symbols]
    frames = load_bars(syms, W.DATA_START)
    d = W.describe(frames, syms, a.start, slots=int(a.slots), costs=a.costs)
    text = W.render_describe(d)
    out = Path(a.home).expanduser() / f"backtest-{d['end']}.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    print(text)
    print(f"saved to {out}")


def cmd_schedule(a: argparse.Namespace) -> None:
    label = "com.riskaware.watchlist-paper"
    plist = Path.home() / "Library" / "LaunchAgents" / f"{label}.plist"
    home = Path(a.home).expanduser()
    home.mkdir(parents=True, exist_ok=True)
    spec = {"Label": label,
            "ProgramArguments": [sys.executable, str(Path(__file__).resolve()), "run"],
            "StartCalendarInterval": [{"Weekday": d, "Hour": 23, "Minute": 15} for d in range(1, 6)],
            "StandardOutPath": str(home / "last-run.log"), "StandardErrorPath": str(home / "last-run.log")}
    plist.parent.mkdir(parents=True, exist_ok=True)
    plist.write_bytes(plistlib.dumps(spec))
    print(f"wrote {plist}\nturn it on:  launchctl load {plist}\nturn it off: launchctl unload {plist}\n"
          "It runs Monday to Friday at 23:15 Mac time while the Mac is awake; a missed evening is caught up next "
          "time and marked late in the journal.")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--home", default=str(W.HOME), help="ledger folder (default ~/.riskaware/watchlist-paper)")
    sub = p.add_subparsers(dest="cmd", required=True)
    i = sub.add_parser("init", help="freeze the settings and start the ledger")
    i.add_argument("--cash", type=float, default=100_000.0)
    i.add_argument("--start", default=None, help="first close to decide on (default: the last close)")
    i.add_argument("--slots", type=int, default=10)
    i.add_argument("--costs", default="realistic", choices=["fixed", "realistic"])
    i.add_argument("--symbols", nargs="+", default=W.WATCHLIST)
    i.add_argument("--new", action="store_true", help="start over; the old ledger is kept")
    i.set_defaults(fn=cmd_init)
    sub.add_parser("run", help="the evening run").set_defaults(fn=cmd_run)
    b = sub.add_parser("backtest", help="the past, description only")
    b.add_argument("--from", dest="start", default="2019-01-02")
    b.add_argument("--slots", type=int, default=10)
    b.add_argument("--costs", default="realistic", choices=["fixed", "realistic"])
    b.add_argument("--symbols", nargs="+", default=W.WATCHLIST)
    b.set_defaults(fn=cmd_backtest)
    sub.add_parser("schedule", help="write a launchd job for 23:15 on weekdays").set_defaults(fn=cmd_schedule)
    a = p.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
