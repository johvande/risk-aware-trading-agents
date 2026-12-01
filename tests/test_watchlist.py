"""The watchlist paper ledger: the phantom day gives the last close's decisions, those decisions are the ones a later
replay makes (no look-ahead, so the decision match can hold), the journal never changes, and short histories wait."""

from __future__ import annotations

import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pytest

from riskaware.research import watchlist as W


def _walk(days: pd.DatetimeIndex, seed: int, vol: float = 0.025, volume: float = 2e6) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    # long swings so the EMA20/50 cross often
    drift = 0.004 * np.sin(np.arange(len(days)) / (25 + seed % 9))
    close = 30 * np.exp(np.cumsum(drift + rng.normal(0, vol, len(days))))
    open_ = close * np.exp(rng.normal(0, 0.004, len(days)))
    f = pd.DataFrame({"open": open_, "high": np.maximum(open_, close) * 1.01, "low": np.minimum(open_, close) * 0.99,
                      "close": close, "volume": volume, "adj": 1.0, "dividend": 0.0, "split": 0.0}, index=days)
    f.index.name = "date"
    return f


@pytest.fixture(scope="module")
def frames() -> dict[str, pd.DataFrame]:
    days = pd.bdate_range("2023-01-02", "2026-12-01")
    out = {"SPY": _walk(days, 1, 0.01, 5e7)}
    bil = _walk(days, 2, 0.0, 1e5)
    bil[["open", "high", "low", "close"]] = 100.0
    out["BIL"] = bil
    for i, s in enumerate(["AAA", "BBB", "CCC", "DDD", "EEE"]):
        out[s] = _walk(days, 10 + i)
    out["NEW"] = _walk(days, 30).loc["2026-05-01":]  # about 150 bars by the end: never tradable
    return out


def _upto(frames: dict[str, pd.DataFrame], day: str) -> dict[str, pd.DataFrame]:
    return {s: f.loc[:day] for s, f in frames.items()}


ST = W.Settings(("AAA", "BBB", "CCC", "DDD", "EEE", "NEW", "GONE"), "2026-01-02", cash=50_000, slots=10)


def test_phantom_day_follows_the_last_close(frames):
    f, ph = W.with_phantom(_upto(frames, "2026-06-05"))  # a Friday
    assert ph == pd.Timestamp("2026-06-08")
    assert f["AAA"].index[-1] == ph and f["AAA"].iloc[-1]["open"] == f["AAA"].iloc[-2]["close"]


def test_last_close_decisions_match_a_later_replay(frames):
    """What the ledger records on a day (data up to that day, phantom next day) is what every later replay decides."""
    later = W.replay(frames, ST)
    assert later is not None and later.trades.shape[0] >= 6  # the rule trades in this market
    days_with_orders = [d for d, v in later.decisions.items() if v["orders"]][:8]
    assert days_with_orders
    for d in days_with_orders:
        then = W.replay(_upto(frames, d), ST)
        assert then.last_day.isoformat() == d
        ok, notes = W.same_decision(then.decisions[d], later.decisions[d])
        assert ok, (d, notes)
        assert then.decisions == {k: v for k, v in later.decisions.items() if k <= d}
        # the orders decided at that close fill at the next open in the later replay
        nxt = later.trades[pd.to_datetime(later.trades["date"]) > pd.Timestamp(d)]
        first_fill_day = pd.to_datetime(nxt["date"]).min()
        filled = set(nxt.loc[pd.to_datetime(nxt["date"]) == first_fill_day, "symbol"])
        assert {o[0] for o in then.decisions[d]["orders"]} <= filled


def test_short_history_name_waits_for_200_bars(frames):
    rep = W.replay(frames, ST)
    assert "NEW" not in set(rep.trades["symbol"])
    st = W.name_state("NEW", frames, False, frames["SPY"].index[-1])
    assert st["bars"] < W.EMA_BARS and st["state"].startswith("waiting") and "eligible_from" in st
    assert W.name_state("GONE", frames, False, frames["SPY"].index[-1])["state"].startswith("no data")


def test_never_more_than_one_slot_per_name_and_ten_percent(frames):
    rep = W.replay(frames, ST)
    eq = rep.equity
    buys = rep.trades[rep.trades["side"] == "BUY"]
    for r in buys.itertuples(index=False):
        before = eq.loc[eq.index < pd.Timestamp(r.date)].iloc[-1]
        assert r.qty * r.price <= 0.1 * before * 1.08  # sized at the close, filled at the open (gap allowed)


def test_journal_is_append_only_and_flags_mismatch_and_late(tmp_path, frames):
    path = tmp_path / "journal.jsonl"
    early = W.replay(_upto(frames, "2026-03-02"), ST)
    on_time = datetime(2026, 3, 2, 22, 30, tzinfo=timezone.utc)  # 17:30 New York, before the next open
    m = W.sync_journal(path, early, ST, on_time)
    assert m["checked"] == 0 and m["new_days"][-1] == "2026-03-02"
    j = W.read_journal(path)
    assert j["2026-03-02"]["late"] is False and j["2026-01-02"]["late"] is True  # first run catches up late
    later = W.replay(_upto(frames, "2026-03-10"), ST)
    m = W.sync_journal(path, later, ST, datetime(2026, 3, 10, 22, 30, tzinfo=timezone.utc))
    assert m["checked"] == len(early.decisions) and m["matched"] == m["checked"] and not m["mismatches"]
    # tamper with one recorded day: the next run reports it and does not overwrite the record
    lines = path.read_text().splitlines()
    rec = json.loads(lines[-1])
    rec["signals"] = [["ZZZ", "BUY", "made up"]]
    lines[-1] = json.dumps(rec)
    path.write_text("\n".join(lines) + "\n")
    m = W.sync_journal(path, later, ST, datetime(2026, 3, 11, 22, 30, tzinfo=timezone.utc))
    assert [x["day"] for x in m["mismatches"]] == [rec["day"]]
    assert W.read_journal(path)[rec["day"]]["signals"] == [["ZZZ", "BUY", "made up"]]


def test_small_share_drift_is_not_a_new_decision():
    a = {"signals": [], "refused": [], "orders": [["AAA", "BUY", 100.0, "x"]]}
    assert W.same_decision(a, {**a, "orders": [["AAA", "BUY", 101.0, "x"]]})[0]
    assert not W.same_decision(a, {**a, "orders": [["AAA", "BUY", 110.0, "x"]]})[0]
    assert not W.same_decision(a, {**a, "orders": [["AAA", "SELL", 100.0, "x"]]})[0]


def test_todays_moving_bar_is_dropped_until_after_the_close(frames):
    f = _upto(frames, "2026-12-01")
    during = datetime(2026, 12, 1, 20, 0, tzinfo=timezone.utc)  # 15:00 New York
    after = datetime(2026, 12, 1, 22, 0, tzinfo=timezone.utc)  # 17:00 New York
    assert W.complete_bars(f, during)["SPY"].index[-1] < pd.Timestamp("2026-12-01")
    assert W.complete_bars(f, after)["SPY"].index[-1] == pd.Timestamp("2026-12-01")


def test_report_and_description_render(tmp_path, frames):
    rep = W.replay(frames, ST)
    m = W.sync_journal(tmp_path / "j.jsonl", rep, ST, datetime(2026, 12, 1, 22, 30, tzinfo=timezone.utc))
    go = W.go_progress(ST, W.read_journal(tmp_path / "j.jsonl"), rep.trades, rep.last_day)
    text = W.render(ST, rep, frames, m, go)
    assert "Orders for the next open" in text and "NEW" in text and "Go/stop" in text
    d = W.describe(frames, list(ST.symbols), "2024-01-02")
    out = W.render_describe(d)
    assert "Description only" in out and d["missing"] == ["GONE"] and d["max_positions_held"] <= 10
    assert "Buy and hold" in out and max(d["tradable_by_year"].values()) == 5  # NEW never reaches 200 bars


def test_settings_digest_is_stable():
    s = W.Settings(("A", "B"), "2026-12-01")
    assert W.Settings.from_json(json.loads(json.dumps(s.to_json()))).digest() == s.digest()
    assert W.Settings(("A", "B"), "2026-12-01", slots=9).digest() != s.digest()
