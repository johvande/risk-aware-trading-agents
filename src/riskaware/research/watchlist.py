"""Paper trading the unchanged trend rule (``swing_trend``) on a fixed watchlist, with a ledger that cannot be
rewritten afterwards.

**Why not ``riskaware run``.** The live loop runs at 15:40 New York, before the close, through the risk manager
(cash floor, sector caps, limit orders). The go/stop rules for real money ask that every paper decision match the
backtest, and the backtest decides *after the close* and fills *at the next open* with plain execution. So this
module runs the backtester itself, every evening, from the paper start date to the last complete close:

1. download the daily bars (Yahoo, on your machine) from a fixed first day (``DATA_START``: an EMA depends on the
   first bar it sees, so the first day must never move);
2. replay the rule from the start date with the frozen settings, plus one *phantom* day after the last close, so the
   backtester also decides on the last real close (it stops before deciding on its final day). Fills on the phantom
   day are thrown away; the decisions of the last real close are tomorrow's orders;
3. write each new day's decisions to ``journal.jsonl`` the first time they are seen, and never change them. Every
   later replay is compared with the journal: that is the "100% decision match" check. A day first written after
   the next open is marked ``late`` (it was not a forward decision);
4. write a report: account, positions, tomorrow's orders, each name's state, the match and the go/stop progress.

The fills in the ledger are the backtester's modelled fills at the real next open (with the chosen cost model), on
total-return prices. No order goes to any broker.

**Names with a short history.** The rule needs EMA200, which the package only computes from the 200th bar
(``indicators.ema``, ``min_periods``). A name with fewer bars is skipped, exactly as in every backtest; the report
says how many bars it has and about when it becomes tradable. No shorter stand-in average is used: that would be a
different, untested rule, and the decisions would no longer match the backtest.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from ..config import RISKAWARE_HOME
from ..strategy import Strategy
from .experiment import Experiment, _config, _run
from .strategies import RESEARCH_STRATEGIES
from .testbench.market import LongMarket

NY = ZoneInfo("America/New_York")
HOME = RISKAWARE_HOME / "watchlist-paper"
WATCHLIST = ["SHAZ", "BE", "NBIS", "SNDK", "DRAM", "CLSK", "IREN", "BTDR", "FRMI"]
EXTRA = ["SPY", "BIL"]  # the calendar and benchmark; the cash rate
DATA_START = "2015-01-02"
EMA_BARS = 200
#: Yahoo's bar for today is still moving until the close; it counts as complete this long after 16:00 New York
CLOSE_BUFFER = timedelta(minutes=45)
#: go/stop rules for real money (proposal, rev 112): paper trading at least this long and about this many orders
GO_MONTHS, GO_ORDERS = 6, 100
QTY_TOLERANCE = 0.02  # a share count that moves by less than this (dividend re-adjustment) is not a new decision


@dataclass(frozen=True)
class Settings:
    """What a paper ledger is run with. Frozen at ``init``: a change starts a new ledger."""

    symbols: tuple[str, ...]
    start: str  # the first close the rule decides on
    cash: float = 100_000.0
    slots: int = 10  # max positions; each new position is 1/slots of the account
    costs: str = "realistic"
    strategy: str = "swing_trend"
    params: dict[str, Any] = field(default_factory=dict)
    data_start: str = DATA_START

    def digest(self) -> str:
        d = asdict(self)
        d["symbols"] = list(self.symbols)
        return hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest()[:16]

    def to_json(self) -> dict[str, Any]:
        return {**asdict(self), "symbols": list(self.symbols), "digest": self.digest()}

    @classmethod
    def from_json(cls, d: dict[str, Any]) -> Settings:
        d = {k: v for k, v in d.items() if k != "digest"}
        d["symbols"] = tuple(d["symbols"])
        return cls(**d)

    def make(self) -> Strategy:
        params = {"news": False, **self.params}  # no live headline feed in the backtest logic
        return RESEARCH_STRATEGIES[self.strategy](**params)


# ----------------------------------------------------------------------------------- data
def complete_bars(frames: dict[str, pd.DataFrame], now: datetime) -> dict[str, pd.DataFrame]:
    """Drop today's bar while the US session is still open (or just closed): it is not a close yet."""
    ny = now.astimezone(NY)
    if ny.time() >= (datetime.combine(ny.date(), time(16, 0)) + CLOSE_BUFFER).time():
        return frames
    today = pd.Timestamp(ny.date())
    return {s: f.loc[f.index < today] for s, f in frames.items()}


def next_bday(ts: pd.Timestamp) -> pd.Timestamp:
    """The next weekday (US holidays are not known here; the phantom day only needs to come after the last close)."""
    return ts + pd.offsets.BDay(1)


def with_phantom(frames: dict[str, pd.DataFrame]) -> tuple[dict[str, pd.DataFrame], pd.Timestamp]:
    """Every frame that reaches the last close gets one flat bar on the next weekday (see the module docstring)."""
    last = frames["SPY"].index[-1]
    ph = next_bday(last)
    out = {}
    for s, f in frames.items():
        if len(f) and f.index[-1] == last:
            row = f.iloc[[-1]].copy()
            for c in ("open", "high", "low"):
                if c in row:
                    row[c] = row["close"]
            for c in ("dividend", "split"):
                if c in row:
                    row[c] = 0.0
            row.index = pd.DatetimeIndex([ph], name=f.index.name)
            f = pd.concat([f, row])
        out[s] = f
    return out, ph


def data_digest(frames: dict[str, pd.DataFrame]) -> str:
    h = hashlib.sha256()
    for s in sorted(frames):
        h.update(s.encode())
        h.update(pd.util.hash_pandas_object(frames[s], index=True).to_numpy().tobytes())
    return h.hexdigest()


# ----------------------------------------------------------------------------------- replay
@dataclass
class Replay:
    last_day: date  # the last real close the rule decided on
    decisions: dict[str, dict[str, Any]]  # ISO day -> signals, orders, refused
    equity: pd.Series
    trades: pd.DataFrame
    holdings: dict[str, dict[str, Any]]
    closes: dict[str, float]
    data_sha: str
    notes: list[str]


def _experiment(st: Settings) -> Experiment:
    return Experiment(strategy=st.strategy, params={"news": False, **st.params}, news=False, costs=st.costs,
                      max_positions=int(st.slots), cash=float(st.cash), leak_check=False, symbols=list(st.symbols))


def tradable(st: Settings, frames: dict[str, pd.DataFrame]) -> list[str]:
    return [s for s in st.symbols if s in frames and len(frames[s])]


def replay(frames: dict[str, pd.DataFrame], st: Settings) -> Replay | None:
    """Run the rule from ``st.start`` to the last close in ``frames`` (plus the phantom day). None before the start."""
    start = pd.Timestamp(st.start)
    if "SPY" not in frames or frames["SPY"].index[-1] < start:
        return None
    syms = tradable(st, frames)
    sha = data_digest(frames)
    ph_frames, ph = with_phantom(frames)
    market = LongMarket(ph_frames, label="watchlist", fingerprint=sha)
    exp = _experiment(st)
    cfg = _config(exp, syms)
    last = frames["SPY"].index[-1]
    first = frames["SPY"].index[frames["SPY"].index >= start][0]
    res, rec, plan, _bt = _run(market, cfg, exp, st.make, syms, first.date(), ph.date(), None)
    decisions: dict[str, dict[str, Any]] = {}
    for d in sorted(set(rec.log) | set(plan.log)):
        if pd.Timestamp(d) > last:
            continue
        orders = [o for o in plan.log.get(d, []) if o["side"] != "REFUSED"]
        decisions[d.isoformat()] = {
            "signals": sorted([s["symbol"], s["action"], s["reason"]] for s in rec.log.get(d, [])),
            "orders": [[o["symbol"], o["side"], float(o["qty"]), o["reason"]] for o in orders],
            "refused": sorted([o["symbol"], o["reason"]] for o in plan.log.get(d, []) if o["side"] == "REFUSED"),
        }
    trades = res.trades.copy()
    if len(trades):
        trades = trades[pd.to_datetime(trades["date"]) <= last].reset_index(drop=True)
    equity = res.equity["equity"] if isinstance(res.equity, pd.DataFrame) else res.equity
    equity = equity.loc[equity.index <= last]
    closes = {s: float(market.frame(s)["close"].loc[:last].iloc[-1]) for s in syms
              if len(market.frame(s).loc[:last])}
    holdings = holdings_from(trades, closes)
    return Replay(last.date(), decisions, equity, trades, holdings, closes, sha, list(res.notes))


def holdings_from(trades: pd.DataFrame, closes: dict[str, float]) -> dict[str, dict[str, Any]]:
    """Open positions after the trades: shares, average cost, first buy day, last close and gain."""
    out: dict[str, dict[str, Any]] = {}
    for r in trades.sort_values("date").itertuples(index=False) if len(trades) else []:
        h = out.setdefault(r.symbol, {"qty": 0.0, "cost": 0.0, "since": None})
        if r.side == "BUY":
            if h["qty"] <= 0:
                h["since"] = str(r.date)[:10]
            h["cost"] += float(r.qty) * float(r.price)
            h["qty"] += float(r.qty)
        else:
            if h["qty"] > 0:
                h["cost"] *= max(0.0, 1 - float(r.qty) / h["qty"])
            h["qty"] -= float(r.qty)
    res = {}
    for s, h in out.items():
        if h["qty"] > 1e-9:
            avg = h["cost"] / h["qty"]
            px = closes.get(s, math.nan)
            res[s] = {"qty": h["qty"], "avg_cost": avg, "since": h["since"], "close": px,
                      "value": h["qty"] * px, "gain": px / avg - 1 if avg > 0 else math.nan}
    return res


# ----------------------------------------------------------------------------------- journal
def read_journal(path: Path) -> dict[str, dict[str, Any]]:
    if not path.is_file():
        return {}
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            e = json.loads(line)
            out.setdefault(e["day"], e)  # the first entry of a day is the record; nothing overwrites it
    return out


def next_open_utc(day: str) -> datetime:
    """09:30 New York on the next weekday after ``day``: after it, a decision for ``day`` is no longer forward."""
    nd = next_bday(pd.Timestamp(day)).date()
    return datetime.combine(nd, time(9, 30), NY).astimezone(timezone.utc)


def same_decision(a: dict[str, Any], b: dict[str, Any]) -> tuple[bool, list[str]]:
    """Whether two records of one day hold the same decisions. Share counts may drift by ``QTY_TOLERANCE`` (Yahoo
    re-adjusts old prices after a dividend); that is reported as a note, not as a different decision."""
    notes: list[str] = []
    if [tuple(x) for x in a["signals"]] != [tuple(x) for x in b["signals"]]:
        return False, ["signals differ"]
    if sorted(tuple(x) for x in a["refused"]) != sorted(tuple(x) for x in b["refused"]):
        return False, ["refused signals differ"]
    ka = [(o[0], o[1], o[3]) for o in a["orders"]]
    kb = [(o[0], o[1], o[3]) for o in b["orders"]]
    if ka != kb:
        return False, ["orders differ"]
    for oa, ob in zip(a["orders"], b["orders"], strict=True):
        qa, qb = float(oa[2]), float(ob[2])
        if abs(qa - qb) > max(1.0, QTY_TOLERANCE * max(qa, qb)):
            return False, [f"{oa[0]} {oa[1]}: {qa:g} shares then, {qb:g} now"]
        if qa != qb:
            notes.append(f"{oa[0]} {oa[1]}: {qa:g} shares then, {qb:g} now (within {QTY_TOLERANCE:.0%})")
    return True, notes


def sync_journal(path: Path, rep: Replay, st: Settings, now: datetime) -> dict[str, Any]:
    """Append the days the journal does not have yet; compare the ones it has. Returns the match summary."""
    have = read_journal(path)
    new, mismatches, drift = [], [], []
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        for day, dec in rep.decisions.items():
            if day in have:
                ok, notes = same_decision(have[day], dec)
                if not ok:
                    mismatches.append({"day": day, "why": notes[0], "then": have[day], "now": dec})
                drift += [f"{day}: {n}" for n in notes] if ok else []
                continue
            eq = rep.equity.get(pd.Timestamp(day))
            entry = {"day": day, "recorded_at": now.astimezone(timezone.utc).isoformat(timespec="seconds"),
                     "late": now.astimezone(timezone.utc) > next_open_utc(day), "settings": st.digest(),
                     "data_sha256": rep.data_sha, "equity": None if eq is None else round(float(eq), 2), **dec}
            f.write(json.dumps(entry, sort_keys=True) + "\n")
            new.append(day)
    checked = [d for d in rep.decisions if d in have]
    return {"new_days": new, "checked": len(checked), "matched": len(checked) - len(mismatches),
            "mismatches": mismatches, "qty_drift": drift,
            "late_days": sorted(d for d, e in read_journal(path).items() if e.get("late"))}


# ----------------------------------------------------------------------------------- per-name state
def name_state(sym: str, frames: dict[str, pd.DataFrame], held: bool, last: pd.Timestamp) -> dict[str, Any]:
    """Bars, EMAs and the rule's view of one name at the last close, in words."""
    from .. import indicators as ind

    f = frames.get(sym)
    if f is None or f.empty:
        return {"symbol": sym, "bars": 0, "state": "no data from Yahoo (check the ticker)"}
    adj = f["adj"].where(f["adj"] > 0, 1.0) if "adj" in f else 1.0
    close = (f["close"] * adj).loc[:last]
    n = int(len(close))
    out: dict[str, Any] = {"symbol": sym, "bars": n, "first_bar": str(close.index[0].date()),
                           "close": float(close.iloc[-1])}
    e20, e50, e200 = (ind.ema(close, k) for k in (20, 50, 200))
    out.update(ema20=float(e20.iloc[-1]), ema50=float(e50.iloc[-1]), ema200=float(e200.iloc[-1]))
    if n < EMA_BARS:
        when = (last + pd.offsets.BDay(EMA_BARS - n)).date()
        out["state"] = f"waiting: {n} of {EMA_BARS} bars, tradable from about {when}"
        out["eligible_from"] = str(when)
        return out
    up, cross_up = e20.iloc[-1] > e50.iloc[-1], close.iloc[-1] > e200.iloc[-1]
    if held:
        out["state"] = "held; exits when EMA20 < EMA50 or close < EMA200"
    elif up and cross_up:
        out["state"] = "trend up, but no fresh EMA20/50 cross: waits for the next cross"
    elif cross_up:
        out["state"] = "above EMA200, EMA20 below EMA50: buys on a cross up"
    else:
        out["state"] = "below EMA200: no buy"
    return out


# ----------------------------------------------------------------------------------- report
def _p(v: float | None, nd: int = 1) -> str:
    return "n/a" if v is None or not math.isfinite(v) else f"{v * 100:+.{nd}f}%"


def _u(v: float | None, nd: int = 0) -> str:
    return "n/a" if v is None or not math.isfinite(v) else f"{v * 100:.{nd}f}%"


def _m(v: float | None) -> str:
    return "n/a" if v is None or not math.isfinite(v) else f"{v:,.2f}"


def go_progress(st: Settings, journal: dict[str, dict[str, Any]], trades: pd.DataFrame, last: date) -> dict[str, Any]:
    start = date.fromisoformat(st.start)
    six = (pd.Timestamp(start) + pd.DateOffset(months=GO_MONTHS)).date()
    return {"start": str(start), "six_months_on": str(six), "months_done": round((last - start).days / 30.44, 1),
            "orders_filled": int(len(trades)), "orders_needed": GO_ORDERS,
            "journal_days": len(journal), "late_days": sum(1 for e in journal.values() if e.get("late"))}


def render(st: Settings, rep: Replay, frames: dict[str, pd.DataFrame], match: dict[str, Any],
           go: dict[str, Any]) -> str:
    last = pd.Timestamp(rep.last_day)
    nxt = next_bday(last).date()
    eq = float(rep.equity.iloc[-1])
    spy = frames["SPY"]
    adj = spy["adj"].where(spy["adj"] > 0, 1.0) if "adj" in spy else 1.0
    spy_tr = (spy["close"] * adj).loc[rep.equity.index]
    cash = eq - sum(h["value"] for h in rep.holdings.values())
    todays = rep.decisions.get(rep.last_day.isoformat(), {"orders": [], "refused": [], "signals": []})
    L = [f"# Watchlist paper ledger: close of {rep.last_day}", "",
         "Paper money only: no order goes to a broker. Decided after the close; orders below fill on paper at the "
         f"open of the next trading day ({nxt}, or the first trading day after it).", "",
         f"Rule `{st.strategy}` news off, {st.slots} slots at {1 / st.slots:.0%} each, `{st.costs}` costs, started "
         f"{st.start} with {st.cash:,.0f}. Settings {st.digest()}.", "",
         "## Account", "",
         "| Equity | Cash | Since start | SPY since start |", "|---|---|---|---|",
         f"| {_m(eq)} | {_m(cash)} | {_p(eq / st.cash - 1)} | {_p(float(spy_tr.iloc[-1] / spy_tr.iloc[0] - 1))} |", "",
         "## Positions", ""]
    if rep.holdings:
        L += ["| Stock | Shares | Since | Avg cost | Close | Gain | Weight |", "|---|---|---|---|---|---|---|"]
        for s, h in sorted(rep.holdings.items()):
            L.append(f"| {s} | {h['qty']:g} | {h['since']} | {_m(h['avg_cost'])} | {_m(h['close'])} | "
                     f"{_p(h['gain'])} | {h['value'] / eq:.1%} |")
    else:
        L.append("None.")
    L += ["", "## Orders for the next open", ""]
    if todays["orders"]:
        L += ["| Side | Stock | Shares | Why |", "|---|---|---|---|"]
        L += [f"| {o[1]} | {o[0]} | {o[2]:g} | {o[3]} |" for o in todays["orders"]]
    else:
        L.append("None: nothing to do tomorrow.")
    if todays["refused"]:
        L += ["", "Signals refused: " + "; ".join(f"{s} ({w})" for s, w in todays["refused"])]
    L += ["", "## Each name at the last close", "", "| Name | Bars | Close | EMA20 | EMA50 | EMA200 | State |",
          "|---|---|---|---|---|---|---|"]
    for s in st.symbols:
        n = name_state(s, frames, s in rep.holdings, last)
        L.append(f"| {s} | {n['bars']} | {_m(n.get('close'))} | {_m(n.get('ema20'))} | {_m(n.get('ema50'))} | "
                 f"{_m(n.get('ema200'))} | {n['state']} |")
    L += ["", "## Decision match (go rule: 100%)", ""]
    if match["checked"]:
        L.append(f"{match['matched']} of {match['checked']} earlier days decide the same way today as the day they "
                 "were recorded.")
    else:
        L.append("No earlier days to check yet.")
    nd = match["new_days"]
    if nd:
        L.append(f"Recorded now: {nd[0]}." if len(nd) == 1 else f"Recorded now: {len(nd)} days, {nd[0]} to {nd[-1]}.")
    for m in match["mismatches"]:
        L.append(f"- **MISMATCH {m['day']}**: {m['why']}. Then: {m['then']['orders']}; now: {m['now']['orders']}")
    for d in match["qty_drift"]:
        L.append(f"- size drift only: {d}")
    if match["late_days"]:
        L.append(f"- Recorded after the next open (not forward decisions): {', '.join(match['late_days'])}. Run every "
                 "evening to avoid this.")
    L += ["", "## Go/stop progress (paper rules)", "",
          f"- Paper trading since {go['start']}: {go['months_done']} months (6 months on {go['six_months_on']}).",
          f"- Orders filled: {go['orders_filled']} of about {go['orders_needed']}.",
          f"- Days journaled: {go['journal_days']}, of which late: {go['late_days']}.", "",
          "The stop rules (1.5x the worst backtest loss, a year below the worst 1% of backtest years) are measured "
          "against the bench baseline, not this report."]
    return "\n".join(L) + "\n"


# ----------------------------------------------------------------------------------- descriptive backtest
def describe(frames: dict[str, pd.DataFrame], symbols: list[str], start: str, slots: int = 10,
             costs: str = "realistic", cash: float = 100_000.0) -> dict[str, Any]:
    """The rule on the watchlist over the past, *description only* (the list was picked today, with hindsight)."""
    st = Settings(tuple(symbols), start, cash=cash, slots=slots, costs=costs)
    syms = tradable(st, frames)
    market = LongMarket(frames, label="watchlist backtest")
    exp = _experiment(st)
    cfg = _config(exp, syms)
    first = frames["SPY"].index[frames["SPY"].index >= pd.Timestamp(start)][0]
    res, rec, plan, _bt = _run(market, cfg, exp, st.make, syms, first.date(), frames["SPY"].index[-1].date(), None)
    eq = res.equity["equity"] if isinstance(res.equity, pd.DataFrame) else res.equity
    idx = eq.index
    spy = market.frame("SPY")["close"].reindex(idx).ffill()
    basket, alive = hold_yardstick(market, syms, idx, cash, 1.0 / slots)

    def stats(curve: pd.Series) -> dict[str, float]:
        r = curve.pct_change().dropna()
        yrs = len(r) / 252
        dd = float((curve / curve.cummax() - 1).min())
        tot = float(curve.iloc[-1] / curve.iloc[0] - 1)
        return {"total": tot, "cagr": (1 + tot) ** (1 / yrs) - 1 if yrs > 0 else math.nan,
                "vol": float(r.std() * np.sqrt(252)), "sharpe": float(r.mean() / r.std() * np.sqrt(252))
                if r.std() > 0 else math.nan, "max_dd": dd}

    def by_year(curve: pd.Series) -> dict[int, float]:
        y = curve.groupby(curve.index.year).last()
        prev = pd.concat([pd.Series([curve.iloc[0]], index=[y.index[0] - 1]), y]).shift(1).dropna()
        return {int(k): float(y[k] / prev[k] - 1) for k in y.index}

    t = res.trades
    sells = t[(t["side"] == "SELL") & t["pnl"].notna()] if len(t) else t
    per = {s: {"round_trips": int((sells["symbol"] == s).sum()), "pnl": float(sells.loc[sells["symbol"] == s, "pnl"]
                                                                              .sum())} for s in syms}
    expo = float(res.exposure.mean()) if len(res.exposure) else None
    first_bars = {s: str(frames[s].index[0].date()) for s in syms}
    return {"start": str(idx[0].date()), "end": str(idx[-1].date()), "slots": slots, "costs": costs,
            "rule": stats(eq), "spy": stats(spy), "basket": stats(basket),
            "years": {"rule": by_year(eq), "spy": by_year(spy), "basket": by_year(basket)},
            "tradable_by_year": {int(y): int(v) for y, v in alive.groupby(alive.index.year).max().items()},
            "per_name": per, "first_bar": first_bars, "orders": int(len(t)), "round_trips": int(len(sells)),
            "win_rate": float((sells["pnl"] > 0).mean()) if len(sells) else math.nan, "avg_exposure": expo,
            "max_positions_held": int(res.positions.max()) if len(res.positions) else 0,
            "missing": [s for s in symbols if s not in syms]}


def hold_yardstick(market: LongMarket, syms: list[str], idx: pd.DatetimeIndex, cash: float,
                   slot: float) -> tuple[pd.Series, pd.Series]:
    """Buy each name with one slot (``slot`` x start money, while cash lasts) at the close of its 200th bar and
    hold; idle cash earns BIL. Returns the curve and the number of tradable names each day."""
    bil = market.frame("BIL")["close"].reindex(idx).ffill() if market.has("BIL") else pd.Series(1.0, index=idx)
    bil_ret = bil.pct_change().fillna(0.0).clip(-0.01, 0.01)
    entry: dict[str, pd.Timestamp] = {}
    closes: dict[str, pd.Series] = {}
    for s in syms:
        f = market.frame(s)["close"]
        if len(f) >= EMA_BARS and f.index[EMA_BARS - 1] <= idx[-1]:
            entry[s] = max(f.index[EMA_BARS - 1], idx[0])
            closes[s] = f.reindex(idx).ffill()
    c, shares, vals, alive = float(cash), {}, [], []
    for i, ts in enumerate(idx):
        if i:
            c *= 1 + float(bil_ret.iloc[i])
        for s, d in entry.items():
            if s not in shares and ts >= d and pd.notna(closes[s].loc[ts]) and closes[s].loc[ts] > 0:
                spend = min(slot * cash, c)
                shares[s] = spend / float(closes[s].loc[ts])
                c -= spend
        vals.append(c + sum(q * float(closes[s].loc[ts]) for s, q in shares.items()))
        alive.append(sum(1 for d in entry.values() if ts >= d))
    return pd.Series(vals, index=idx), pd.Series(alive, index=idx)


HINDSIGHT = ("**Description only, with hindsight.** These nine names were picked in December 2026 from a fund's "
             "latest holdings, so they are names that have already done well enough to be held. A backtest on a list "
             "chosen today cannot tell whether the rule works: it only shows how it would have traded them. Most "
             "names are young, so the early years hold only a few of them. Not a forecast and not advice.")


def render_describe(d: dict[str, Any]) -> str:
    L = [f"# Trend rule on the watchlist, {d['start']} to {d['end']}", "", HINDSIGHT, "",
         f"{d['slots']} slots, `{d['costs']}` costs, decided after the close, filled at the next open.", "",
         "| | Rule | Buy and hold, same slots | SPY |", "|---|---|---|---|"]
    for k, lab in (("total", "Total return"), ("cagr", "Per year"), ("vol", "Volatility"), ("sharpe", "Sharpe (no rf)"),
                   ("max_dd", "Worst drop")):
        f = (lambda v: f"{v:.2f}") if k == "sharpe" else (lambda v: _u(v, 1)) if k == "vol" else _p
        L.append(f"| {lab} | {f(d['rule'][k])} | {f(d['basket'][k])} | {f(d['spy'][k])} |")
    L += ["", "*Buy and hold, same slots*: each name bought with one slot "
          f"({1 / d['slots']:.0%} of the start money) on its {EMA_BARS}th bar, the day the rule may first trade it, "
          "and never sold; the rest stays in cash at the T-bill rate, like the rule's. Same sizing and cash as the "
          "rule, so the gap is the rule's timing only.", "",
          "| Year | Names tradable | Rule | Buy and hold | SPY |", "|---|---|---|---|---|"]
    for y in d["years"]["rule"]:
        L.append(f"| {y} | {d['tradable_by_year'].get(y, 0)} | {_p(d['years']['rule'][y])} | "
                 f"{_p(d['years']['basket'].get(y))} | {_p(d['years']['spy'].get(y))} |")
    L += ["", f"Orders {d['orders']}, round trips {d['round_trips']}, winners {_u(d['win_rate'])}, average share "
          f"invested {_u(d['avg_exposure'])}, most names held at once {d['max_positions_held']}.", "",
          "| Name | First bar | Round trips | Profit |", "|---|---|---|---|"]
    for s, v in d["per_name"].items():
        L.append(f"| {s} | {d['first_bar'][s]} | {v['round_trips']} | {_m(v['pnl'])} |")
    if d["missing"]:
        L += ["", f"No Yahoo data: {', '.join(d['missing'])}."]
    return "\n".join(L) + "\n"
