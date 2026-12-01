"""Command line for the test bench: ``python -m riskaware.research.testbench <command>``.

    build first:  python scripts/build_long_market.py
    design run:   python -m riskaware.research.testbench run --name baseline --role reference
    freeze:       python -m riskaware.research.testbench freeze --name baseline --role reference
    test run:     python -m riskaware.research.testbench run --name baseline --role reference --phase test
    verdicts:     python -m riskaware.research.testbench verdicts
    worth:        python -m riskaware.research.testbench worth --run <run folder>
    power table:  python -m riskaware.research.testbench power --years 11

``--strategy`` and ``--params`` (JSON) say what a rule is; the default is the unchanged swing_trend.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from ...config import RISKAWARE_HOME
from . import skill as K
from .market import LongMarket
from .runner import SLOTS, Bench, RuleSpec, run_rule, verdicts
from .worth import BelgianTax, worth_trading

DATA = RISKAWARE_HOME / "research" / "long"
BENCH = RISKAWARE_HOME / "research" / "testbench"


def _spec(a: argparse.Namespace) -> RuleSpec:
    return RuleSpec(a.name, a.strategy, json.loads(a.params) if a.params else {}, role=a.role, about=a.about or "")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m riskaware.research.testbench", description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    def rule_args(p: argparse.ArgumentParser) -> None:
        p.add_argument("--name", required=True)
        p.add_argument("--strategy", default="swing_trend")
        p.add_argument("--params", help="strategy parameters as JSON")
        p.add_argument("--role", default="primary", choices=["reference", "primary", "secondary"])
        p.add_argument("--about")
        p.add_argument("--bench", default=str(BENCH))

    p = sub.add_parser("freeze", help="freeze a rule's settings before it may touch the test years")
    rule_args(p)
    p = sub.add_parser("run", help="run a rule on the design or test years at every slot count")
    rule_args(p)
    p.add_argument("--data", default=str(DATA))
    p.add_argument("--phase", default="design", choices=["design", "test"])
    p.add_argument("--slots", default=",".join(map(str, SLOTS)))
    p.add_argument("--twins", type=int, default=500)
    p.add_argument("--no-leak-check", action="store_true")
    p = sub.add_parser("verdicts", help="the verdict of every rule run on the test years")
    p.add_argument("--bench", default=str(BENCH))
    p = sub.add_parser("worth", help="the 'worth trading' check for one run (Belgian taxes)")
    p.add_argument("--run", required=True, help="a run folder (runs/<phase>-<name>-<hash>)")
    p.add_argument("--tracker-rate", type=float, default=BelgianTax.tob_tracker)
    p.add_argument("--tracker-cap", type=float, default=BelgianTax.tob_tracker_cap)
    p = sub.add_parser("power", help="the power table for a number of clean years")
    p.add_argument("--years", type=float, default=11)
    a = ap.parse_args(argv)

    if a.cmd == "freeze":
        print(Bench(a.bench).freeze(_spec(a)))
    elif a.cmd == "run":
        market = LongMarket.from_folder(a.data)
        r = run_rule(Bench(a.bench), market, _spec(a), a.phase, tuple(int(x) for x in a.slots.split(",")), a.twins,
                     leak=not a.no_leak_check)
        print(Path(r["folder"]) / "report.md")
        print((Path(r["folder"]) / "report.md").read_text(encoding="utf-8"))
    elif a.cmd == "verdicts":
        print(json.dumps(verdicts(Bench(a.bench)), indent=2, default=str))
    elif a.cmd == "worth":
        folder = Path(a.run)
        eq = pd.read_csv(folder / "equity.csv", index_col=0, parse_dates=True)
        trades = pd.read_csv(folder / "trades.csv", parse_dates=["date"])
        tax = BelgianTax(tob_tracker=a.tracker_rate, tob_tracker_cap=a.tracker_cap)
        w = worth_trading(eq["equity"], trades, eq["spy"], eq["rf"], tax)
        print(json.dumps(w, indent=2, default=str))
    elif a.cmd == "power":
        print(K.power_table(a.years).round(3).to_string())


if __name__ == "__main__":
    main()
