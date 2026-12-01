"""Does the trend rule work on AI stocks? An exploratory run of the unchanged swing_trend on a tech/AI stock list.

    pip install yfinance
    python scripts/ai_trend_check.py                         # design years 2005-2012, the "ai-tech" list
    python scripts/ai_trend_check.py --universe core         # semiconductors and infrastructure software only

**The stock list, without hindsight (as far as free data allows).** "AI stocks" as a label only exists from about
2016, and any list of today's AI winners already knows who won. So the list is formed by a fixed rule, written down
before the first run, from what was knowable at each date:

1. each year Y, the S&P 500 members on the last trading day of Y-1 that were listed and had 126 bars by then (the
   test bench's own point-in-time membership, ``testbench.universe.yearly_lists``, with no top-100 cut);
2. of those, the ones whose industry is in a fixed set (``UNIVERSES`` below), using Yahoo's industry label.

``ai-tech`` = Yahoo sector "Technology" (semiconductors, chip equipment, software, computer hardware, communication
equipment, electronic components, IT services, instruments), without "Solar", plus "Internet Content & Information"
(Alphabet, Meta and the like). ``core`` = semiconductors, chip equipment and infrastructure software only.

**Bias that remains (documented, not removed).**

* The industry label is today's, not the one at the time. For chip and software makers it rarely changes, but a
  company that moved into tech later is counted as tech in earlier years too.
* Yahoo has no label and no prices for most stocks that left the index and were delisted. Those were mostly losers,
  so both the rule and the basket lean towards survivors. Every result is therefore *description only*.
* Amazon (Yahoo: Internet Retail) and Tesla (Auto Manufacturers) are not in the list. Adding them by hand would be
  hindsight.

Judged as on the bench: alpha against the equal-weight basket of the same list (Newey-West t), then against SPY, QQQ,
XLK and SOXX; slot counts 5 to 20; profit concentration. The test years (2013-2025) are only run with
``--phase test --spend-test-run``, which logs the run in the bench ledger as one of the 8 rules of the test budget.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from riskaware.config import RISKAWARE_HOME
from riskaware.research.testbench import skill as K
from riskaware.research.testbench.market import LongMarket
from riskaware.research.testbench.runner import (BASELINE, BUDGET, DESIGN_YEARS, EXCLUDED_YEARS, MAIN_SLOTS, SLOTS,
                                                 TEST_YEARS, Bench, _json, evaluate, render, run_slots)
from riskaware.research.testbench.universe import missing_members, yearly_lists

DATA = RISKAWARE_HOME / "research" / "long"
OUT = RISKAWARE_HOME / "research" / "ai-trend"
BENCH = RISKAWARE_HOME / "research" / "testbench"
YARDSTICKS = ("QQQ", "XLK", "SOXX")

CORE = {"semiconductors", "semiconductor equipment & materials", "software-infrastructure"}
UNIVERSES = {
    "ai-tech": "Yahoo sector Technology (not Solar) + Internet Content & Information",
    "core": "Semiconductors, Semiconductor Equipment & Materials, Software-Infrastructure",
}


def norm(s: object) -> str:
    s = "" if s is None or (isinstance(s, float) and math.isnan(s)) else str(s)
    return " ".join(s.lower().replace("—", "-").replace(" - ", "-").split())


def picks(universe: str, sector: str, industry: str) -> bool:
    sec, ind = norm(sector), norm(industry)
    if universe == "core":
        return ind in CORE
    return (sec == "technology" and ind != "solar") or ind == "internet content & information"


# ----------------------------------------------------------------------------------- industry labels
def classify(symbols: list[str], cache: Path) -> pd.DataFrame:
    """Yahoo sector and industry per symbol, cached in ``cache`` (symbols Yahoo cannot label are kept, empty)."""
    have = pd.read_csv(cache, dtype=str).fillna("") if cache.is_file() else pd.DataFrame(
        columns=["symbol", "sector", "industry"])
    todo = [s for s in symbols if s not in set(have["symbol"])]
    if todo:
        import yfinance as yf

        rows = []
        print(f"asking Yahoo for the industry of {len(todo)} stocks (about {len(todo) // 3} seconds)")
        for i, s in enumerate(todo):
            info: dict = {}
            for attempt in range(3):
                try:
                    info = yf.Ticker(s.replace(".", "-")).get_info() or {}
                    break
                except Exception:  # Yahoo answers 404 for most delisted symbols, 429 when asked too fast
                    time.sleep(1.5 * (attempt + 1))
            rows.append({"symbol": s, "sector": info.get("sector", ""), "industry": info.get("industry", "")})
            if (i + 1) % 50 == 0:
                print(f"  {i + 1} of {len(todo)}")
            time.sleep(0.25)
        have = pd.concat([have, pd.DataFrame(rows)], ignore_index=True)
        cache.parent.mkdir(parents=True, exist_ok=True)
        have.to_csv(cache, index=False)
    return have.set_index("symbol")


def yardsticks(start: str, end: str) -> dict[str, pd.Series]:
    """Total-return closes of QQQ, XLK and SOXX from Yahoo (empty if Yahoo does not answer)."""
    try:
        import yfinance as yf

        df = yf.download(list(YARDSTICKS), start=start, end=end, auto_adjust=True, progress=False)["Close"]
        return {s: df[s].dropna() for s in YARDSTICKS if s in df and df[s].notna().any()}
    except Exception as e:  # pragma: no cover - network
        print(f"yardsticks QQQ/XLK/SOXX not downloaded: {type(e).__name__}")
        return {}


# ----------------------------------------------------------------------------------- extra report sections
def _p(v, nd=1):
    return "n/a" if v is None or (isinstance(v, float) and not math.isfinite(v)) else f"{v * 100:+.{nd}f}%"


def _n(v, nd=2):
    return "n/a" if v is None or (isinstance(v, float) and not math.isfinite(v)) else f"{v:.{nd}f}"


def concentration(trades: pd.DataFrame) -> dict:
    sells = trades[(trades["side"] == "SELL") & trades["pnl"].notna()] if len(trades) else trades
    if len(sells) == 0:
        return {}
    total = float(sells["pnl"].sum())
    by_stock = sells.groupby("symbol")["pnl"].sum().sort_values(ascending=False)
    gains = float(sells.loc[sells["pnl"] > 0, "pnl"].sum())
    return {"round_trips": int(len(sells)), "win_rate": float((sells["pnl"] > 0).mean()), "total_pnl": total,
            "gross_gains": gains,
            "top5_trades_share_of_total": float(sells["pnl"].nlargest(5).sum()) / total if total > 0 else math.nan,
            "top5_trades_share_of_gains": float(sells["pnl"].nlargest(5).sum()) / gains if gains > 0 else math.nan,
            "pnl_without_best5": total - float(sells["pnl"].nlargest(5).sum()),
            "top_stocks": [(s, float(v)) for s, v in by_stock.head(5).items()],
            "worst_stocks": [(s, float(v)) for s, v in by_stock.tail(3).items()]}


def extra_sections(rec: dict) -> str:
    L = ["", "## Stock list per year", "", "| Year | Members | In the list | Members without prices |",
         "|---|---|---|---|"]
    for y, v in rec["universe"]["per_year"].items():
        L.append(f"| {y} | {v['members']} | {v['in_list']} | {v['without_prices']} |")
    L += ["", f"Members with no Yahoo industry label (left out): {rec['universe']['unlabelled_members']}", ""]
    L += ["## Other yardsticks", "", "| Yardstick | Its CAGR | Rule's alpha vs it (a year) | t | Beta |",
          "|---|---|---|---|---|"]
    for name, v in rec["yardsticks"].items():
        L.append(f"| {name} | {_p(v['cagr'])} | {_p(v['alpha_annual'])} | {_n(v['t_stat'])} | {_n(v['beta'])} |")
    c = rec["concentration_detail"]
    if c:
        L += ["", "## Where the profit came from (10 slots)", "",
              f"- {c['round_trips']} round trips, {c['win_rate']:.0%} winners, profit ${c['total_pnl']:,.0f}",
              f"- best 5 trades = {c['top5_trades_share_of_gains']:.0%} of all gains; "
              f"profit without them ${c['pnl_without_best5']:,.0f}",
              "- best stocks: " + ", ".join(f"{s} ${v:,.0f}" for s, v in c["top_stocks"]),
              "- worst stocks: " + ", ".join(f"{s} ${v:,.0f}" for s, v in c["worst_stocks"])]
    return "\n".join(L) + "\n"


# ----------------------------------------------------------------------------------- main
def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", default=str(DATA))
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--universe", default="ai-tech", choices=sorted(UNIVERSES))
    ap.add_argument("--phase", default="design", choices=["design", "test"])
    ap.add_argument("--spend-test-run", action="store_true", help="required for --phase test (1 of the 8 test rules)")
    ap.add_argument("--bench", default=str(BENCH), help="the bench folder whose ledger holds the test budget")
    ap.add_argument("--classification", help="a CSV symbol,sector,industry to use instead of asking Yahoo")
    ap.add_argument("--slots", default=",".join(map(str, SLOTS)))
    ap.add_argument("--twins", type=int, default=300)
    ap.add_argument("--no-yardsticks", action="store_true")
    a = ap.parse_args(argv)

    years = DESIGN_YEARS if a.phase == "design" else TEST_YEARS
    rule_key = {**BASELINE.key(), "universe": a.universe, "universe_rule": UNIVERSES[a.universe]}
    digest = hashlib.sha256(json.dumps(rule_key, sort_keys=True).encode()).hexdigest()[:16]
    name = f"baseline-{a.universe}"
    bench = Bench(a.bench)
    if a.phase == "test":
        if not a.spend_test_run:
            raise SystemExit("the test years spend 1 of the 8 test rules: add --spend-test-run once Johan agreed")
        used = bench.test_rules_used()
        if digest not in used and len(used) >= BUDGET:
            raise SystemExit(f"{len(used)} rules already ran on the test years (budget {BUDGET}); refused")

    market = LongMarket.from_folder(a.data)
    out = Path(a.out).expanduser()
    labels = (pd.read_csv(a.classification, dtype=str).fillna("").set_index("symbol") if a.classification
              else classify(market.stocks(), out / "industries.csv"))

    every = yearly_lists(market, list(years), size=100_000)
    gap = missing_members(market, list(years))
    lists, per_year, unlabelled = {}, {}, set()
    for y, syms in every.items():
        keep = []
        for s in syms:
            sec = labels["sector"].get(s, "") if s in labels.index else ""
            ind = labels["industry"].get(s, "") if s in labels.index else ""
            if not norm(sec) and not norm(ind):
                unlabelled.add(s)
            elif picks(a.universe, sec, ind):
                keep.append(s)
        lists[y] = sorted(keep)
        per_year[str(y)] = {"members": gap.get(y, {}).get("members"), "in_list": len(keep),
                            "without_prices": gap.get(y, {}).get("without_prices")}
    if min(len(v) for v in lists.values()) < 10:
        raise SystemExit(f"a year has fewer than 10 stocks in the list: {per_year}")

    cal = market.calendar
    days = cal[(cal.year >= years[0]) & (cal.year <= years[-1])]
    start, end = days[0].date(), days[-1].date()
    slots = tuple(int(x) for x in a.slots.split(","))
    print(f"running swing_trend on '{a.universe}' {years[0]}-{years[-1]} at {len(slots)} slot counts ...")
    runs = run_slots(market, BASELINE, start, end, lists, slots, leak=True)
    ev = evaluate(market, BASELINE, a.phase, lists, runs, a.twins)
    series = ev.pop("series")
    excl = EXCLUDED_YEARS if a.phase == "test" else ()
    eq, rf = series["equity"], series["rf"]

    ys = {} if a.no_yardsticks else yardsticks(str(start - pd.Timedelta(days=10)), str(end + pd.Timedelta(days=3)))
    yrec = {}
    for nm, s in [("SPY", series["spy"]), ("equal-weight basket", series["basket"])] + list(ys.items()):
        s = s.reindex(eq.index).ffill()
        al = K.alpha(eq, s, rf, nm, excl)
        yrs = len(eq) / 252
        yrec[nm] = {"cagr": float((s.iloc[-1] / s.iloc[0]) ** (1 / yrs) - 1) if s.notna().all() else math.nan,
                    "alpha_annual": al.alpha_annual, "t_stat": al.t_stat, "beta": al.beta}

    label = ("description only (exploratory): today's industry labels and a price source without most delisted "
             f"stocks ({sum(v['without_prices'] or 0 for v in per_year.values())} member-years without prices); "
             "no pass mark applies")
    rec = {"rule": {"name": name, "strategy": BASELINE.strategy, "params": BASELINE.params, "digest": digest,
                    "universe": a.universe, "universe_rule": UNIVERSES[a.universe]},
           "phase": a.phase, "years": [years[0], years[-1]], "excluded_years": list(excl), "label": label,
           "start": str(start), "end": str(end), "data": {"sha256": market.fingerprint()},
           "universe": {"per_year": per_year, "unlabelled_members": len(unlabelled),
                        "by_year": {str(y): v for y, v in lists.items()}},
           "yardsticks": yrec, "concentration_detail": concentration(series["trades"]),
           "run_at": datetime.now(timezone.utc).isoformat(), **ev}

    folder = out / f"{a.phase}-{a.universe}"
    folder.mkdir(parents=True, exist_ok=True)
    report = render(rec) + extra_sections(rec)
    (folder / "report.md").write_text(report, encoding="utf-8")
    (folder / "results.json").write_text(json.dumps(rec, indent=2, default=_json), encoding="utf-8")
    pd.DataFrame({k: v for k, v in series.items() if k != "trades"}).to_csv(folder / "equity.csv")
    series["trades"].to_csv(folder / "trades.csv", index=False)
    if a.phase == "test":
        bench.log({"digest": digest, "name": name, "role": "secondary", "phase": "test",
                   "data_sha256": market.fingerprint(), "years": rec["years"], "clean_list": False,
                   "run_at": rec["run_at"], "alpha_basket": ev["alpha_basket"]["alpha_annual"],
                   "t_stat": ev["alpha_basket"]["t_stat"], "p_one_sided": ev["alpha_basket"]["p_one_sided"],
                   "note": "AI-stock universe, exploratory, run from scripts/ai_trend_check.py"})
    print(folder / "report.md")
    print(report)


if __name__ == "__main__":
    main()
