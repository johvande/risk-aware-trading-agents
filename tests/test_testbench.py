"""The test bench (fix 5): long market, yearly lists, delistings, alpha with t-statistics, Holm, verdicts, twins, the
Belgian "worth trading" check, the budget of test runs, and the baseline reproduced through the bench."""

from __future__ import annotations

import math
from datetime import date

import numpy as np
import pandas as pd
import pytest

from riskaware.research.data import bundled_market
from riskaware.research.testbench import BASELINE, Bench, LongMarket, Membership, RuleSpec, run_rule, verdicts
from riskaware.research.testbench import skill as K
from riskaware.research.testbench.market import MARKET_FILE, MEMBERSHIP_FILE
from riskaware.research.testbench.runner import BudgetExceeded, NotFrozen
from riskaware.research.testbench.universe import UniverseGate, basket_curve, yearly_lists
from riskaware.research.testbench.worth import BelgianTax, next_carry, tracker_after_tax, worth_trading
from riskaware.universe import preset_symbols


# ----------------------------------------------------------------------------------- synthetic long market
def _walk(days: pd.DatetimeIndex, seed: int, drift: float = 0.0004, vol: float = 0.015, volume: float = 1e6):
    rng = np.random.default_rng(seed)
    close = 50 * np.exp(np.cumsum(rng.normal(drift, vol, len(days))))
    open_ = close * np.exp(rng.normal(0, 0.003, len(days)))
    f = pd.DataFrame({"open": open_, "high": np.maximum(open_, close) * 1.004, "low": np.minimum(open_, close) * 0.996,
                      "close": close, "volume": volume * (1 + seed % 7), "adj": 1.0, "dividend": 0.0, "split": 0.0},
                     index=days)
    f.index.name = "date"
    return f


@pytest.fixture(scope="module")
def synth() -> LongMarket:
    days = pd.bdate_range("2003-01-02", "2014-12-31")
    frames = {"SPY": _walk(days, 1, 0.0003, 0.01, 5e7)}
    bil = pd.DataFrame({"open": 100.0, "high": 100.0, "low": 100.0, "close": 100 * np.cumprod(np.full(len(days), 1.00008)),
                        "volume": 1e5, "adj": 1.0, "dividend": 0.0, "split": 0.0}, index=days)
    bil.index.name = "date"
    frames["BIL"] = bil
    for i in range(30):
        frames[f"S{i:02d}"] = _walk(days, 100 + i)
    frames["DEAD"] = _walk(days, 7, volume=1e9).loc[: "2008-06-30"]  # delisted mid-2008, large while alive
    frames["LATE"] = _walk(days, 8, volume=1e9).loc["2009-03-02":]  # listed in 2009
    spells = {f"S{i:02d}": [(date(2000, 1, 1), None)] for i in range(25)}
    spells["S25"] = [(date(2000, 1, 1), date(2007, 6, 30))]  # left the index in 2007
    spells["DEAD"] = [(date(2000, 1, 1), date(2008, 6, 30))]
    spells["LATE"] = [(date(2010, 6, 1), None)]
    return LongMarket(frames, Membership(spells), label="synthetic")


def test_delisted_stock_is_padded_flat_and_detected(synth):
    assert synth.delisted == {"DEAD": date(2008, 6, 30)}
    f = synth.raw("DEAD")
    after = f.loc["2008-07-01":]
    assert len(after) > 100 and (after["close"] == f.loc["2008-06-30", "close"]).all()
    assert synth.listed("DEAD", date(2008, 6, 30)) and not synth.listed("DEAD", date(2008, 7, 1))
    assert not synth.listed("LATE", date(2009, 1, 2)) and synth.listed("LATE", date(2009, 3, 2))


def test_yearly_lists_use_only_members_known_before_the_year(synth):
    lists = yearly_lists(synth, [2006, 2008, 2009, 2010, 2011], size=10)
    assert "DEAD" in lists[2008] and "DEAD" not in lists[2009]  # the top stock by value until it died
    assert "S25" not in lists[2008]  # left the index in 2007
    assert "LATE" not in lists[2010] and "LATE" in lists[2011]  # joined the index in June 2010
    assert all(len(v) == 10 for v in lists.values())
    # poisoning every price after the last day of 2009 leaves the 2010 list unchanged
    assert yearly_lists(synth.poisoned(date(2009, 12, 31)), [2010], size=10)[2010] == lists[2010]


def test_membership_file_round_trip(tmp_path):
    p = tmp_path / MEMBERSHIP_FILE
    p.write_text("symbol,start,end\nAAA,2004-01-01,2006-05-01\nAAA,2008-01-01,\nBBB,2005-01-01,\n")
    m = Membership.read(p)
    assert m.clean
    assert m.members(date(2005, 6, 1), ["AAA", "BBB", "CCC"]) == ["AAA", "BBB"]
    assert m.members(date(2007, 1, 1), ["AAA", "BBB"]) == ["BBB"]
    assert m.members(date(2009, 1, 1), ["AAA", "BBB"]) == ["AAA", "BBB"]
    assert not Membership.read(tmp_path / "none.csv").clean


def test_basket_reforms_each_year_without_a_gap(synth):
    idx = synth.calendar[(synth.calendar.year >= 2007) & (synth.calendar.year <= 2008)]
    lists = {2007: ["S00", "S01"], 2008: ["S02"]}
    b = basket_curve(synth, lists, idx, 100.0)
    c = {s: synth.frame(s)["close"] for s in ("S00", "S01", "S02")}
    end07 = idx[idx.year == 2007][-1]
    first07 = idx[0]
    want07 = 50 * (c["S00"][end07] / c["S00"][first07] + c["S01"][end07] / c["S01"][first07])
    assert b[end07] == pytest.approx(want07)
    want08 = want07 * c["S02"][idx[-1]] / c["S02"][end07]  # bought at the 2007 close: no day is skipped
    assert b.iloc[-1] == pytest.approx(want08)


def test_gate_drops_buys_off_the_list_and_sells_delisted_holdings(synth):
    from riskaware.types import Action, Signal

    class Always:
        name, params = "always", {}

        def on_start(self, u):
            pass

        def warmup_bars(self):
            return 0

        def on_bar(self, ctx):
            return [Signal("S00", Action.BUY, 0.5), Signal("S29", Action.BUY, 0.5), Signal("DEAD", Action.BUY, 0.5)]

    class Ctx:
        def __init__(self, day, held):
            self.day, self._held = day, held

        def position(self, s):
            return object() if s in self._held else None

    g = UniverseGate(Always(), {2009: ["S00", "DEAD"]}, {"DEAD": date(2008, 6, 30)})
    out = g.on_bar(Ctx(date(2009, 3, 2), {"DEAD"}))
    assert [(s.symbol, s.action) for s in out] == [("S00", Action.BUY), ("DEAD", Action.SELL)]
    assert g.dropped == {"not on the year's list": 1, "delisted": 1}


# ----------------------------------------------------------------------------------- statistics
def test_alpha_recovers_a_known_intercept_and_beta():
    idx = pd.bdate_range("2013-01-01", periods=2520)
    rng = np.random.default_rng(3)
    b = rng.normal(0.0004, 0.01, len(idx))
    r = 0.0002 + 0.6 * b + rng.normal(0, 0.004, len(idx))
    eq, bk = pd.Series(np.cumprod(1 + r), idx), pd.Series(np.cumprod(1 + b), idx)
    a = K.alpha(eq, bk)
    assert a.beta == pytest.approx(0.6, abs=0.03)
    assert a.alpha_annual == pytest.approx(0.0002 * 252, abs=0.02)
    assert a.t_stat == pytest.approx(a.edge_ratio * math.sqrt(a.years), rel=0.15)
    clean = K.alpha(eq, bk, exclude_years=(2020, 2022))
    assert clean.days == a.days - int(((idx.year == 2020) | (idx.year == 2022)).sum())


def test_power_table_matches_the_proposal():
    t = K.power_table(11)
    assert t.loc[0.0, "alone"] == pytest.approx(0.05)
    assert round(t.loc[0.3, "alone"], 2) == 0.26 and round(t.loc[0.3, "after_holm_worst_case"], 2) == 0.11
    assert t.loc[0.5, "alone"] == pytest.approx(0.50, abs=0.01) and round(t.loc[0.75, "alone"], 1) == 0.8


def test_holm_step_down():
    h = K.holm({"a": 0.01, "b": 0.015, "c": 0.04, "d": 0.5})  # bars 0.0125, 0.0167, 0.025, 0.05
    assert h["a"]["passes"] and h["b"]["passes"] and not h["c"]["passes"] and not h["d"]["passes"]
    assert h["a"]["t_bar"] == pytest.approx(2.24, abs=0.01)
    h2 = K.holm({"a": 0.02, "b": 0.001})
    assert h2["b"]["passes"] and h2["a"]["passes"]
    assert not K.holm({"a": 0.013, "b": math.inf, "c": math.inf, "d": math.inf})["a"]["passes"]


def test_verdict_levels():
    def a(alpha, t):
        return K.Alpha("basket", 2772, 11, alpha, 0.7, t, 0.1, 0.1, alpha / 0.1)

    ok = K.core_checks({5: 0.01, 8: 0.02, 10: 0.02, 12: -0.01, 15: 0.01, 20: 0.01}, 0.95, 0.01)
    assert all(ok.values())
    assert K.verdict(a(0.03, 2.5), True, ok).verdict == "shown"
    assert K.verdict(a(0.03, 1.0), False, ok).verdict == "promising"
    assert K.verdict(a(0.03, 0.5), False, ok).verdict == "not shown"
    assert K.verdict(a(-0.01, 3.0), True, ok).verdict == "not shown"
    two_bad = K.core_checks({5: -0.01, 8: -0.02, 10: 0.02, 12: 0.01, 15: 0.01, 20: 0.01}, 0.95, 0.01)
    assert K.verdict(a(0.03, 2.5), True, two_bad).verdict == "not shown"
    no_twin = K.core_checks({5: 0.01, 8: 0.02, 10: 0.02, 12: 0.01, 15: 0.01, 20: 0.01}, None, 0.01)
    v = K.verdict(a(0.03, 2.5), True, no_twin)
    assert v.verdict == "not shown" and "twin" in v.notes[0]


def test_sharpe_change_and_deflated_sharpe_run():
    idx = pd.bdate_range("2013-01-01", periods=1500)
    rng = np.random.default_rng(5)
    old = pd.Series(np.cumprod(1 + rng.normal(0.0004, 0.012, len(idx))), idx)
    new = pd.Series(np.cumprod(1 + old.pct_change().fillna(0).to_numpy() * 0.5 + 0.0002), idx)
    sc = K.sharpe_change(new, old, n_boot=200)
    assert sc["change"] > 0 and sc["ci95_low"] <= sc["change"] <= sc["ci95_high"]
    d = K.deflated_sharpe(new.pct_change().dropna(), [0.02, 0.05, 0.01])
    assert 0.0 <= d["dsr"] <= 1.0 and d["trials"] == 3


# ----------------------------------------------------------------------------------- Belgian check
def test_carry_forward_of_the_exemption():
    tax = BelgianTax()
    c = 0.0
    for _ in range(4):
        c = next_carry(c, 0.0, tax)
    assert c == 4000.0
    for _ in range(3):
        c = next_carry(c, 0.0, tax)
    assert c == 5000.0  # at most 15,000 in total
    assert next_carry(5000.0, 12_000.0, tax) == 3000.0


def test_tracker_pays_tax_once():
    idx = pd.bdate_range("2013-01-01", periods=252 * 3)
    tr = pd.Series(np.linspace(100, 160, len(idx)), idx)
    t = tracker_after_tax(tr, 100_000.0)
    buy = 120.0
    gross = (100_000 - buy) * 1.6
    sell = gross * 0.0012
    gain = gross - sell - 100_000
    assert t["end_wealth"] == pytest.approx(gross - sell - 0.10 * (gain - 12_000.0))


def test_worth_trading_haircut_and_taxes():
    idx = pd.bdate_range("2013-01-01", periods=252 * 2)
    tr = pd.Series(np.linspace(100, 120, len(idx)), idx)
    eq = pd.Series(np.linspace(100_000, 150_000, len(idx)), idx)
    trades = pd.DataFrame([
        {"date": idx[10], "symbol": "X", "side": "BUY", "qty": 100, "price": 100.0, "value": 10_000.0, "pnl": np.nan},
        {"date": idx[300], "symbol": "X", "side": "SELL", "qty": 100, "price": 400.0, "value": 40_000.0,
         "pnl": 30_000.0}])
    w = worth_trading(eq, trades, tr)
    r = w["rule"]
    assert r["haircut_0.25"]["end_wealth"] < r["haircut_0.5"]["end_wealth"] < r["haircut_0.75"]["end_wealth"]
    assert r["haircut_0.5"]["cgt_paid"] > 0 and r["haircut_0.5"]["tob_paid"] > 0
    assert w["go"] is True


# ----------------------------------------------------------------------------------- the runner
def _megacap(period: str) -> LongMarket:
    m = bundled_market(period)
    keep = set(preset_symbols("megacap")) | {"SPY", "BIL"}
    return LongMarket({s: m.raw(s) for s in m.symbols if s in keep})


@pytest.mark.parametrize("period,want,ew", [("2026", 0.2046, 0.1142), ("2022", -0.0706, -0.1235),
                                            ("2020", 0.3568, 0.4007)])
def test_bench_reproduces_the_paper_baseline(tmp_path, period, want, ew):
    """Regression check: through the bench (long market, gate, fixed list) the baseline gives the reproduced
    numbers, and the basket is the paper's equal weight (Table III)."""
    r = run_rule(Bench(tmp_path), _megacap(period), BASELINE, "design", slots=(10,), twins=0, years=(int(period),))
    assert r["metrics"]["total_return"] == pytest.approx(want, abs=5e-4)
    assert r["basket_metrics"]["total_return"] == pytest.approx(ew, abs=5e-4)
    assert r["leak_check"] == "pass"
    assert r["label"].startswith("description only")


def test_test_years_need_freezing_and_respect_the_budget(tmp_path, synth):
    bench = Bench(tmp_path)
    rule = RuleSpec("trend", "swing_trend", {}, role="primary")
    with pytest.raises(NotFrozen):
        run_rule(bench, synth, rule, "test", slots=(10,), twins=0, years=(2013, 2014), leak=False)
    bench.freeze(rule)
    r = run_rule(bench, synth, rule, "test", slots=(10, 12), twins=20, years=(2013, 2014), leak=False)
    assert r["label"] is None and r["stock_list"]["clean"]
    assert r["alpha_basket"]["days"] < len(r["series"]["equity"])  # nothing excluded in 2013-2014 but day one
    assert set(r["twins"]) == {"stock", "date"}
    assert (tmp_path / "runs").glob("test-trend-*")
    v = verdicts(bench)["trend"]
    assert v["verdict"] in ("shown", "promising", "not shown")
    assert v["checks"]["twin"] is None  # the fix's own twin is not recorded
    # the same frozen rule again spends no budget; 7 more rules fill it, a ninth is refused
    for i in range(7):
        bench.log({"digest": f"x{i}", "name": f"x{i}", "role": "secondary", "phase": "test"})
    bench.check_budget(rule)
    other = RuleSpec("other", "swing_trend", {"news_block_below": -0.1}, role="secondary")
    bench.freeze(other)
    with pytest.raises(BudgetExceeded):
        bench.check_budget(other)


def test_folder_round_trip(tmp_path, synth):
    from riskaware.research.testbench.market import COLUMNS, MANIFEST_FILE, sha256

    rows = []
    for s in ("SPY", "BIL", "S00", "S01", "DEAD"):
        f = synth.raw(s)
        if s == "DEAD":
            f = f.loc[: "2008-06-30"]
        rows.append(f.reset_index().assign(symbol=s))
    t = pd.concat(rows)[COLUMNS]
    t["date"] = t["date"].dt.strftime("%Y-%m-%d")
    t.to_csv(tmp_path / MARKET_FILE, index=False)
    (tmp_path / MEMBERSHIP_FILE).write_text("symbol,start,end\nS00,2000-01-01,\nDEAD,2000-01-01,2008-06-30\n")
    import json

    (tmp_path / MANIFEST_FILE).write_text(json.dumps({"source": "test", "files": {
        MARKET_FILE: {"sha256": sha256(tmp_path / MARKET_FILE)}}}))
    m = LongMarket.from_folder(tmp_path)
    assert m.delisted == {"DEAD": date(2008, 6, 30)} and m.membership.clean
    (tmp_path / MARKET_FILE).write_bytes((tmp_path / MARKET_FILE).read_bytes() + b"\n")
    with pytest.raises(ValueError):
        LongMarket.from_folder(tmp_path)


# ----------------------------------------------------------------------------------- building a folder
def test_membership_spells_from_snapshots():
    from riskaware.research.testbench.build import members_between, membership_spells

    snaps = pd.DataFrame({"date": ["2004-01-02", "2005-03-01", "2006-07-03", "2008-01-02"],
                          "tickers": ["AAA,BBB,CCC", "AAA,BBB,DDD", "AAA,DDD", "AAA,BBB,DDD"]})
    sp = membership_spells(snaps)
    rows = {(r.symbol, r.start, r.end) for r in sp.itertuples(index=False)}
    assert rows == {("AAA", "2004-01-02", ""), ("BBB", "2004-01-02", "2006-07-02"), ("BBB", "2008-01-02", ""),
                    ("CCC", "2004-01-02", "2005-02-28"), ("DDD", "2005-03-01", "")}
    assert members_between(sp, date(2006, 1, 1), date(2007, 12, 31)) == ["AAA", "BBB", "DDD"]


def test_cash_standin_joins_bil():
    from riskaware.research.testbench.build import cash_standin

    days = pd.bdate_range("2006-01-02", "2008-12-31")
    irx = pd.DataFrame({"close": 5.0}, index=days)
    bil_days = days[days >= "2007-05-30"]
    bil = pd.DataFrame({"open": 50.0, "high": 50.0, "low": 50.0, "close": 50.0, "volume": 1e5, "adj": 1.0,
                        "dividend": 0.0, "split": 0.0}, index=bil_days)
    c = cash_standin(irx, bil)
    assert c.index[0] == days[0] and c.loc[bil_days[0], "close"] == 50.0
    r = c["close"].pct_change().loc[: "2007-05-25"].dropna()
    assert r.mean() == pytest.approx(0.05 / 252, rel=1e-6)


def test_folder_without_delisted_prices_is_description_only(tmp_path, synth):
    from riskaware.research.testbench.build import write_folder
    from riskaware.research.testbench.market import LongMarket as LM

    frames = {s: synth.raw(s) for s in ("SPY", "BIL", *[f"S{i:02d}" for i in range(12)])}
    spells = pd.DataFrame({"symbol": [f"S{i:02d}" for i in range(12)] + ["GONE"],
                           "start": ["2000-01-01"] * 13, "end": [""] * 12 + ["2010-06-30"]})
    man = write_folder(tmp_path, frames, spells, {"source": "test", "survivorship_complete": False}, [2009, 2010])
    assert man["coverage"]["by_year"]["2010"] == {"members": 13, "with_prices": 12, "missing": ["GONE"]}
    m = LM.from_folder(tmp_path)
    bench = Bench(tmp_path / "bench")
    r = run_rule(bench, m, BASELINE, "design", slots=(10,), twins=0, years=(2010,), list_size=10, leak=False)
    assert r["label"].startswith("description only: the price source lacks")
    assert r["stock_list"]["members_without_prices"]["2010"] == {"members": 13, "without_prices": 1}


def test_random_date_twin_has_no_edge_on_random_walks(synth):
    """On random walks no rule has skill, so neither twin may earn alpha. The first version kept the rule's own stocks
    and moved only the dates: it earned about +12% a year here, because the rule's stocks are the ones whose path rose
    that year."""
    from riskaware.research.testbench.runner import _rf, run_slots
    from riskaware.research.testbench.twins import twin_test

    lists = yearly_lists(synth, [2009, 2010, 2011], size=20)
    cal = synth.calendar
    d = cal[(cal.year >= 2009) & (cal.year <= 2011)]
    res = run_slots(synth, BASELINE, d[0].date(), d[-1].date(), lists, (10,), leak=False)[10]["result"]
    rf = _rf(synth, res.equity.index)
    bk = basket_curve(synth, lists, res.equity.index, float(res.equity.iloc[0]))
    for kind in ("stock", "date"):
        t = twin_test(synth, res.equity, res.trades, bk, rf, lists, kind, 60, 0)
        assert abs(t["twin_alpha_median"]) < 0.04, (kind, t)


def test_renames_move_spells_to_the_current_ticker():
    from riskaware.research.testbench.build import apply_renames

    idx = pd.bdate_range("2003-01-02", "2025-12-31")
    f = pd.DataFrame({"close": 1.0}, index=idx)
    spells = pd.DataFrame({"symbol": ["FISV", "FI", "XYZQ", "OLD"], "start": ["2005-01-03", "2023-06-07", "2006-01-03",
                                                                               "2006-01-03"],
                           "end": ["2023-06-06", "", "2009-01-01", "2010-01-01"]})
    out, info = apply_renames(spells, {"FI": f, "NEWX": f.loc["2015":]}, {"FISV": "FI", "OLD": "NEWX"})
    assert info["applied"] == {"FISV": "FI"} and "OLD" in info["refused"]
    fi = out[out["symbol"] == "FI"]
    assert len(fi) == 1 and fi.iloc[0]["start"] == "2005-01-03" and fi.iloc[0]["end"] == ""
