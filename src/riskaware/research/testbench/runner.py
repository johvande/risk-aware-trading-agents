"""Running a rule on the bench: the periods, the slot counts, the frozen hand-over and the budget of test runs.

**Periods.** Design years 2005 to 2012 (explore freely; every run is logged). Test years 2013 to 2025, run once
without interruption; the days of 2020 and 2022 are left out of every statistic and pass mark (the fixes came from
studying them), and the same figures over all 13 years are shown beside them, labelled *contaminated*.

**Slot counts.** Every run is one rule at 5, 8, 10, 12, 15 and 20 slots; the main figures are at 10, the paper's
setting, and the range over all six is shown with them.

**Hand-over.** A rule's settings are frozen (``freeze``) before it may touch the test years; the frozen file holds
the strategy, its parameters and a hash. A test run of a rule that was not frozen is refused.

**Budget.** At most 8 distinct rules may run on the test years (1 reference, 4 primary, up to 3 secondary). The
ledger (``ledger.jsonl`` in the bench folder) records every run; a ninth rule is refused. Re-running the same frozen
rule on the same data repeats the same numbers and does not spend budget. Twin runs do not count.

Without a membership history the stock list is today's, with hindsight: every result is then labelled
*description only* and no verdict is given.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from ... import __version__
from ...strategy import Strategy, load_strategy
from ..experiment import Experiment, _config, _run, leak_check
from . import skill as K
from .market import LongMarket
from .twins import twin_test
from .universe import LIST_SIZE, UniverseGate, basket_curve, fixed_lists, missing_members, yearly_lists

DESIGN_YEARS = tuple(range(2005, 2013))
TEST_YEARS = tuple(range(2013, 2026))
EXCLUDED_YEARS = (2020, 2022)
SLOTS = (5, 8, 10, 12, 15, 20)
MAIN_SLOTS = 10
BUDGET = 8
ROLES = ("reference", "primary", "secondary")
PRIMARY_RULES = 4


class BudgetExceeded(RuntimeError):
    pass


class NotFrozen(RuntimeError):
    pass


@dataclass
class RuleSpec:
    """A rule as it goes on the bench: a strategy name (or file) and its parameters."""

    name: str
    strategy: str
    params: dict[str, Any] = field(default_factory=dict)
    role: str = "primary"  # reference, primary or secondary
    about: str = ""

    def key(self) -> dict[str, Any]:
        return {"strategy": self.strategy, "params": self.params}

    def digest(self) -> str:
        return hashlib.sha256(json.dumps(self.key(), sort_keys=True, default=str).encode()).hexdigest()[:16]

    def make(self) -> Strategy:
        from ..strategies import RESEARCH_STRATEGIES

        params = dict(self.params)
        cls = RESEARCH_STRATEGIES.get(self.strategy)
        if cls is not None:
            params.setdefault("news", False)  # the headline files are licensed and cover 3 years only
            return cls(**params)
        return load_strategy(self.strategy, params)


BASELINE = RuleSpec("baseline", "swing_trend", {}, role="reference",
                    about="the paper's trend rule, unchanged, news off")


# ----------------------------------------------------------------------------------- ledger and freezing
class Bench:
    """A bench folder: frozen rules, the ledger of runs, and one folder of results per run."""

    def __init__(self, folder: str | Path):
        self.folder = Path(folder).expanduser()
        self.folder.mkdir(parents=True, exist_ok=True)
        (self.folder / "frozen").mkdir(exist_ok=True)
        (self.folder / "runs").mkdir(exist_ok=True)

    @property
    def ledger_path(self) -> Path:
        return self.folder / "ledger.jsonl"

    def ledger(self) -> list[dict]:
        if not self.ledger_path.is_file():
            return []
        return [json.loads(x) for x in self.ledger_path.read_text(encoding="utf-8").splitlines() if x.strip()]

    def log(self, entry: dict) -> None:
        with self.ledger_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry, sort_keys=True, default=str) + "\n")

    def freeze(self, spec: RuleSpec) -> Path:
        if spec.role not in ROLES:
            raise ValueError(f"role must be one of {', '.join(ROLES)}")
        path = self.folder / "frozen" / f"{spec.name}-{spec.digest()}.json"
        if not path.exists():
            path.write_text(json.dumps({**asdict(spec), "digest": spec.digest(),
                                        "frozen_at": datetime.now(timezone.utc).isoformat()}, indent=2,
                                       default=str), encoding="utf-8")
        return path

    def is_frozen(self, spec: RuleSpec) -> bool:
        return (self.folder / "frozen" / f"{spec.name}-{spec.digest()}.json").is_file()

    def test_rules_used(self, data_sha: str | None = None) -> list[str]:
        return sorted({e["digest"] for e in self.ledger() if e.get("phase") == "test"
                       and (data_sha is None or e.get("data_sha256") == data_sha)})

    def check_budget(self, spec: RuleSpec) -> None:
        used = self.test_rules_used()
        if spec.digest() in used:
            return
        if len(used) >= BUDGET:
            raise BudgetExceeded(f"{len(used)} rules have already run on the test years (budget {BUDGET}); a new "
                                 "rule would turn the test years into design years")
        roles = [e["role"] for e in self.ledger() if e.get("phase") == "test"]
        if spec.role == "reference" and spec.digest() not in used and roles.count("reference") >= 1:
            raise BudgetExceeded("the budget has one reference run")


# ----------------------------------------------------------------------------------- one run
def _years_between(start: date, end: date) -> list[int]:
    return list(range(start.year, end.year + 1))


def run_slots(market: LongMarket, spec: RuleSpec, start: date, end: date, lists: dict[int, list[str]],
              slots: tuple[int, ...] = SLOTS, costs: str = "realistic", cash: float = 100_000.0,
              leak: bool = True) -> dict[int, dict[str, Any]]:
    """Backtest ``spec`` once per slot count over [start, end], inside the yearly lists. The leak check runs on the
    main slot count only (the decisions do not depend on the slot count before the first full day)."""
    symbols = sorted({s for v in lists.values() for s in v if market.has(s)})
    out: dict[int, dict[str, Any]] = {}
    for k in slots:
        exp = Experiment(strategy=spec.strategy, params=spec.params, news=False, costs=costs, max_positions=k,
                         cash=cash, leak_check=leak and k == MAIN_SLOTS, symbols=symbols)
        cfg = _config(exp, symbols)
        gates: list[UniverseGate] = []

        def factory(_gates: list[UniverseGate] = gates) -> Strategy:
            g = UniverseGate(spec.make(), lists, market.delisted)
            _gates.append(g)
            return g

        res, rec, plan, _bt = _run(market, cfg, exp, factory, symbols, start, end, None)
        lk = leak_check(market, cfg, exp, factory, symbols, start, end, (rec, plan), None) if exp.leak_check else None
        out[k] = {"result": res, "gate_dropped": dict(gates[0].dropped), "leak": lk}
    return out


def _rf(market: LongMarket, index: pd.DatetimeIndex) -> pd.Series:
    bil = market.history(["BIL"]).get("BIL")
    if bil is None:
        return pd.Series(0.0, index=index)
    return bil["close"].pct_change().reindex(index).fillna(0.0).clip(-0.01, 0.01)


def evaluate(market: LongMarket, spec: RuleSpec, phase: str, lists: dict[int, list[str]],
             runs: dict[int, dict[str, Any]], twins: int = 500, seed: int = 0) -> dict[str, Any]:
    """Statistics of one rule's runs: alphas (clean and contaminated), yearly table, twins and the core checks."""
    main = runs.get(MAIN_SLOTS) or runs[sorted(runs)[0]]
    res = main["result"]
    idx = res.equity.index
    rf = _rf(market, idx)
    basket = basket_curve(market, lists, idx, float(res.equity.iloc[0]))
    spy = res.benchmark
    excl = EXCLUDED_YEARS if phase == "test" else ()
    out: dict[str, Any] = {"main_slots": MAIN_SLOTS if MAIN_SLOTS in runs else sorted(runs)[0]}
    out["alpha_basket"] = K.alpha(res.equity, basket, rf, "basket", excl).to_dict()
    out["alpha_spy"] = K.alpha(res.equity, spy, rf, "SPY", excl).to_dict()
    if phase == "test":
        out["contaminated"] = {"alpha_basket": K.alpha(res.equity, basket, rf, "basket").to_dict(),
                               "alpha_spy": K.alpha(res.equity, spy, rf, "SPY").to_dict(),
                               "years": "all of 2013 to 2025, 2020 and 2022 included"}
    out["slots"] = {}
    for k, r in sorted(runs.items()):
        e = r["result"].equity
        b = basket_curve(market, lists, e.index, float(e.iloc[0]))
        a = K.alpha(e, b, rf.reindex(e.index), "basket", excl)
        m = r["result"].metrics
        out["slots"][k] = {"alpha_basket": a.alpha_annual, "t_stat": a.t_stat, "total_return": m.get("total_return"),
                           "cagr": m.get("cagr"), "sharpe": m.get("sharpe"), "max_drawdown": m.get("max_drawdown"),
                           "round_trips": m.get("round_trips"), "avg_exposure": m.get("avg_exposure"),
                           "refused": dict(r["result"].rejections), "gate_dropped": r["gate_dropped"],
                           "costs_paid_avg_bps": r["result"].costs.get("avg_bps")}
    out["yearly"] = K.yearly_table(res.equity, basket, spy, rf).reset_index().to_dict(orient="records")
    out["metrics"] = {k: res.metrics.get(k) for k in ("total_return", "cagr", "volatility", "sharpe", "max_drawdown",
                                                      "round_trips", "avg_holding_days", "avg_exposure", "turnover")}
    out["basket_metrics"] = {"total_return": float(basket.iloc[-1] / basket.iloc[0] - 1)}
    out["spy_metrics"] = {k: res.benchmark_metrics.get(k) for k in ("total_return", "cagr", "sharpe", "max_drawdown")}
    out["concentration"] = concentration(res.trades)
    out["leak_check"] = main["leak"]["verdict"] if main.get("leak") else "not run"
    if twins:
        out["twins"] = {kind: twin_test(market, res.equity, res.trades, basket, rf, lists, kind, twins, seed, excl)
                        for kind in ("stock", "date")}
    out["series"] = {"equity": res.equity, "basket": basket, "spy": spy, "rf": rf, "trades": res.trades}
    return out


def concentration(trades: pd.DataFrame) -> dict[str, Any]:
    """Share of profit from the top 5 trades and the top 3 stocks, and the profit without the 3 best trades."""
    sells = trades[(trades["side"] == "SELL") & trades["pnl"].notna()] if len(trades) else trades
    if len(sells) == 0:
        return {}
    total = float(sells["pnl"].sum())
    top5 = float(sells["pnl"].nlargest(5).sum())
    top3s = float(sells.groupby("symbol")["pnl"].sum().nlargest(3).sum())
    return {"total_pnl": total, "top5_trades_share": top5 / total if total > 0 else math.nan,
            "top3_stocks_share": top3s / total if total > 0 else math.nan,
            "pnl_without_best3": total - float(sells["pnl"].nlargest(3).sum())}


def run_rule(bench: Bench, market: LongMarket, spec: RuleSpec, phase: str = "design",
             slots: tuple[int, ...] = SLOTS, twins: int = 500, list_size: int = LIST_SIZE,
             years: tuple[int, ...] | None = None, costs: str = "realistic", leak: bool = True,
             save: bool = True) -> dict[str, Any]:
    """Run one rule in one phase (design or test), log it, and save its record. See the module docstring."""
    if phase not in ("design", "test"):
        raise ValueError("phase must be 'design' or 'test'")
    years = tuple(years or (DESIGN_YEARS if phase == "design" else TEST_YEARS))
    data_sha = market.fingerprint()
    if phase == "test":
        if not bench.is_frozen(spec):
            raise NotFrozen(f"freeze {spec.name} before it runs on the test years (Bench.freeze)")
        bench.check_budget(spec)
    cal = market.calendar
    days = cal[(cal.year >= years[0]) & (cal.year <= years[-1])]
    if len(days) < 30:
        raise ValueError(f"the market has no data for {years[0]} to {years[-1]}")
    start, end = days[0].date(), days[-1].date()
    has_members = market.membership.clean
    lists = yearly_lists(market, list(years), list_size) if has_members else fixed_lists(market.stocks(), list(years))
    gap = missing_members(market, list(years))
    complete = bool(market.source.get("survivorship_complete", True))
    clean = has_members and complete
    if not has_members:
        label = "description only: the stock list is today's for every year (hindsight), no pass mark applies"
    elif not complete:
        n = sum(v["without_prices"] for v in gap.values())
        label = (f"description only: the price source lacks most delisted stocks ({n} member-years without prices "
                 "over these years), so the list leans to survivors and no pass mark applies")
    else:
        label = None
    runs = run_slots(market, spec, start, end, lists, slots, costs, leak=leak)
    ev = evaluate(market, spec, phase, lists, runs, twins)
    series = ev.pop("series")
    record = {"rule": {**asdict(spec), "digest": spec.digest()}, "phase": phase, "years": [years[0], years[-1]],
              "excluded_years": list(EXCLUDED_YEARS) if phase == "test" else [], "start": str(start), "end": str(end),
              "stock_list": {"clean": clean, "membership_history": has_members,
                             "survivorship_complete": complete if has_members else False,
                             "size": list_size if has_members else len(market.stocks()),
                             "rule": "yearly list by traded value among index members" if has_members else
                             "today's list for every year (hindsight)",
                             "members_without_prices": {str(y): v for y, v in gap.items()},
                             "by_year": {str(y): v for y, v in lists.items()}},
              "label": label,
              "data": {"sha256": data_sha, "source": market.source.get("source")}, "costs": costs,
              "version": __version__, "run_at": datetime.now(timezone.utc).isoformat(), **ev}
    entry = {"digest": spec.digest(), "name": spec.name, "role": spec.role, "phase": phase,
             "data_sha256": data_sha, "years": record["years"], "clean_list": clean, "run_at": record["run_at"],
             "alpha_basket": ev["alpha_basket"]["alpha_annual"], "t_stat": ev["alpha_basket"]["t_stat"],
             "p_one_sided": ev["alpha_basket"]["p_one_sided"]}
    bench.log(entry)
    if save:
        folder = bench.folder / "runs" / f"{phase}-{spec.name}-{spec.digest()}"
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "results.json").write_text(json.dumps(record, indent=2, default=_json), encoding="utf-8")
        pd.DataFrame({k: v for k, v in series.items() if k != "trades"}).to_csv(folder / "equity.csv")
        series["trades"].to_csv(folder / "trades.csv", index=False)
        (folder / "report.md").write_text(render(record), encoding="utf-8")
        record["folder"] = str(folder)
    record["series"] = series
    return record


def _json(v: Any) -> Any:
    if isinstance(v, float) and not math.isfinite(v):
        return None
    if hasattr(v, "item"):
        return v.item()
    return str(v)


# ----------------------------------------------------------------------------------- verdicts across rules
def verdicts(bench: Bench) -> dict[str, dict]:
    """The verdict of every rule run on the test years: Holm across the planned 4 primary rules (rules not yet run
    count as not passing), then the core checks of each. The twin named in a fix's own design must be recorded in
    its results under ``fix_twin`` (``share_beaten``); without it the twin check does not hold."""
    recs = []
    for p in sorted((bench.folder / "runs").glob("test-*/results.json")):
        recs.append(json.loads(p.read_text(encoding="utf-8")))
    prim = {r["rule"]["name"]: r["alpha_basket"]["p_one_sided"] for r in recs if r["rule"]["role"] == "primary"}
    pv = {**prim, **{f"(not run {i})": math.inf for i in range(max(PRIMARY_RULES - len(prim), 0))}}
    h = K.holm({k: (v if v is not None else math.inf) for k, v in pv.items()})
    out = {}
    for r in recs:
        name = r["rule"]["name"]
        main = K.Alpha(**{k: (math.nan if v is None else v) for k, v in r["alpha_basket"].items()})
        slot_alphas = {int(k): (math.nan if v["alpha_basket"] is None else v["alpha_basket"])
                       for k, v in r["slots"].items()}
        twin = (r.get("fix_twin") or {}).get("share_beaten")
        spy_a = r["alpha_spy"]["alpha_annual"]
        checks = K.core_checks(slot_alphas, twin, math.nan if spy_a is None else spy_a)
        if not r["stock_list"]["clean"]:
            out[name] = {"verdict": "description only", "why": r["label"]}
            continue
        hp = h[name]["passes"] if name in h else None
        v = K.verdict(main, hp, checks).to_dict()
        v["role"] = r["rule"]["role"]
        c = r.get("contaminated", {}).get("alpha_basket", {}).get("alpha_annual")
        v["contaminated_alpha"] = c
        if c is not None and main.alpha_annual is not None and math.isfinite(main.alpha_annual):
            if (c > 0) != (main.alpha_annual > 0):
                v["notes"].append("the clean and the contaminated alpha point in different directions: the verdict "
                                  "leans on 2020 and 2022")
        out[name] = v
    return out


# ----------------------------------------------------------------------------------- report
def _p(v: Any, nd: int = 1) -> str:
    return "n/a" if v is None or (isinstance(v, float) and not math.isfinite(v)) else f"{v * 100:+.{nd}f}%"


def _n(v: Any, nd: int = 2) -> str:
    return "n/a" if v is None or (isinstance(v, float) and not math.isfinite(v)) else f"{v:.{nd}f}"


def render(r: dict) -> str:
    a, s = r["alpha_basket"], r["alpha_spy"]
    lines = [f"# {r['rule']['name']} on the {r['phase']} years {r['years'][0]} to {r['years'][1]}", ""]
    if r.get("label"):
        lines += [f"**{r['label']}**", ""]
    if r["excluded_years"]:
        lines += [f"Clean figures leave out every day of {', '.join(map(str, r['excluded_years']))}.", ""]
    lines += ["| Measure | Value |", "|---|---|",
              f"| Alpha vs equal-weight basket (a year) | {_p(a['alpha_annual'])} |",
              f"| t-statistic (Newey-West) | {_n(a['t_stat'])} |",
              f"| Beta to the basket | {_n(a['beta'])} |",
              f"| Edge ratio | {_n(a['edge_ratio'])} |",
              f"| Alpha vs SPY (a year) | {_p(s['alpha_annual'])} (t {_n(s['t_stat'])}) |",
              f"| CAGR / Sharpe / worst loss | {_p(r['metrics']['cagr'])} / {_n(r['metrics']['sharpe'])} / "
              f"{_p(r['metrics']['max_drawdown'])} |",
              f"| Leak check | {r['leak_check']} |"]
    if "contaminated" in r:
        c = r["contaminated"]["alpha_basket"]
        lines += [f"| Contaminated alpha, all 13 years | {_p(c['alpha_annual'])} (t {_n(c['t_stat'])}) |"]
    lines += ["", "## Slot counts", "", "| Slots | Alpha vs basket | t | Return | Sharpe | Worst loss | Refused buys |",
              "|---|---|---|---|---|---|---|"]
    for k, v in r["slots"].items():
        lines.append(f"| {k} | {_p(v['alpha_basket'])} | {_n(v['t_stat'])} | {_p(v['total_return'])} | "
                     f"{_n(v['sharpe'])} | {_p(v['max_drawdown'])} | {sum(v['refused'].values())} |")
    lines += ["", "## Years", "", "| Year | Rule | Basket | SPY | Alpha vs basket |", "|---|---|---|---|---|"]
    for y in r["yearly"]:
        lines.append(f"| {y['year']} | {_p(y['rule'])} | {_p(y['basket'])} | {_p(y['spy'])} | "
                     f"{_p(y['alpha_vs_basket'])} |")
    if r.get("twins"):
        lines += ["", "## Random twins", "", "| Twin | Runs | Replayed alpha | Twin median | Share beaten |",
                  "|---|---|---|---|---|"]
        for k, t in r["twins"].items():
            lines.append(f"| random {k} | {t['runs']} | {_p(t['replayed_alpha'])} | {_p(t['twin_alpha_median'])} | "
                         f"{t['share_beaten']:.0%} |")
    return "\n".join(lines) + "\n"
