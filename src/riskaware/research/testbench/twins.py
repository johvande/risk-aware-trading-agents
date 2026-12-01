"""Random twins: does the rule pick better stocks, or better dates, than chance?

Both twins replay round trips, not the full backtest: each trip holds a fixed share of the account (its share at
entry) from the close of its entry day to the close of its exit day, and the rest earns the cash rate. The rule's own
trips are replayed the same way, so the comparison is like for like; costs are left out of all of them.

* **Random-stock twin**: the rule's own entry dates and holding times, but each trip's stock is drawn at random from
  that year's list among the stocks listed on the entry day. It tests stock picking.
* **Random-date twin**: the rule's own number of trips per year, holding times and sizes, but each entry day is drawn
  at random from the same calendar year and each stock at random from that year's list (listed on that day). It is a
  random trader with the rule's turnover and exposure; the rule's edge over it is stock picking and timing together,
  and the gap between the two twins is what timing adds.

  The proposal's version kept the rule's own stocks and only moved the dates. That leaks the future: the rule buys a
  stock because its price path that year crossed upward, so a random earlier entry in the same stock and year collects
  the rise that caused the crossing. On pure random walks, where no rule can have skill, that twin earned about +12% a
  year of alpha over 2005-2012 and beat the rule in every run (``test_random_date_twin_has_no_edge_on_random_walks``).

Each twin runs ``n`` times (500 by default, fixed seed). The result is the share of twin runs whose alpha against
the basket is below the replayed rule's. The core check of a fix uses the twin named in that fix (random ranking for
fix 1, random exits for fix 2, random filter for fix 4); those twins are built with the fixes, from ``replay`` below.
Twin runs do not count against the budget of test runs.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .market import LongMarket

TRADING_DAYS = 252


@dataclass(frozen=True)
class Trip:
    symbol: str
    entry: int  # index into the day index: the day of the entry fill
    exit: int  # the day of the exit fill (the last day when still open)
    weight: float


def round_trips(trades: pd.DataFrame, equity: pd.Series) -> list[Trip]:
    """Round trips from a backtest's fills (long only): first buy to the sell that closes the position."""
    idx = equity.index
    pos = {ts: i for i, ts in enumerate(idx)}
    open_: dict[str, tuple[int, float, float]] = {}  # symbol -> (entry index, entry value, qty)
    out: list[Trip] = []
    for row in trades.sort_values("date", kind="stable").itertuples(index=False):
        i = pos.get(pd.Timestamp(row.date))
        if i is None:
            continue
        if row.side == "BUY":
            if row.symbol in open_:
                e, v, q = open_[row.symbol]
                open_[row.symbol] = (e, v + float(row.value), q + float(row.qty))
            else:
                open_[row.symbol] = (i, float(row.value), float(row.qty))
        elif row.side == "SELL" and row.symbol in open_:
            e, v, q = open_[row.symbol]
            left = q - float(row.qty)
            if left <= 1e-9:
                del open_[row.symbol]
                eq = float(equity.iloc[max(e - 1, 0)])
                out.append(Trip(row.symbol, e, i, v / eq if eq > 0 else 0.0))
            else:
                open_[row.symbol] = (e, v, left)
    for sym, (e, v, _q) in open_.items():
        eq = float(equity.iloc[max(e - 1, 0)])
        out.append(Trip(sym, e, len(idx) - 1, v / eq if eq > 0 else 0.0))
    return out


class Replayer:
    """Daily returns of a set of trips on the total-return closes of the market."""

    def __init__(self, market: LongMarket, index: pd.DatetimeIndex, symbols: list[str], rf_daily: pd.Series):
        self.index = index
        self.symbols = list(dict.fromkeys(symbols))
        self.col = {s: j for j, s in enumerate(self.symbols)}
        closes = pd.DataFrame({s: market.frame(s)["close"] for s in self.symbols if market.has(s)}).reindex(index)
        closes = closes.reindex(columns=self.symbols).ffill()
        self.R = closes.pct_change().fillna(0.0).to_numpy()
        self.rf = rf_daily.reindex(index).fillna(0.0).to_numpy()
        self.listed = np.zeros_like(self.R, dtype=bool)
        for s, j in self.col.items():
            if not market.has(s):
                continue
            raw = market.raw(s).index
            first = index.searchsorted(raw[0])
            last_day = market.delisted.get(s)
            last = index.searchsorted(pd.Timestamp(last_day), side="right") if last_day else len(index)
            self.listed[first:last, j] = True

    def replay(self, trips: list[Trip]) -> np.ndarray:
        n = len(self.index)
        port = np.zeros(n)
        invested = np.zeros(n + 1)
        for t in trips:
            j = self.col.get(t.symbol)
            if j is None or t.exit <= t.entry:
                continue
            port[t.entry + 1: t.exit + 1] += t.weight * self.R[t.entry + 1: t.exit + 1, j]
            invested[t.entry + 1] += t.weight
            invested[t.exit + 1] -= t.weight
        cash = 1.0 - np.clip(np.cumsum(invested)[:n], 0.0, 1.0)
        return port + cash * self.rf


def _alpha(r: np.ndarray, b: np.ndarray, rf: np.ndarray, keep: np.ndarray) -> float:
    y, x = (r - rf)[keep], (b - rf)[keep]
    vx = x.var()
    beta = ((x - x.mean()) * (y - y.mean())).mean() / vx if vx > 0 else 0.0
    return float((y.mean() - beta * x.mean()) * TRADING_DAYS)


def twin_test(market: LongMarket, equity: pd.Series, trades: pd.DataFrame, basket: pd.Series, rf_daily: pd.Series,
              lists: dict[int, list[str]], kind: str = "stock", n: int = 500, seed: int = 0,
              exclude_years: tuple[int, ...] = ()) -> dict:
    """Run one twin ``n`` times; return the replayed rule's alpha, the twins' alphas and the share it beats."""
    if kind not in ("stock", "date"):
        raise ValueError("kind must be 'stock' or 'date'")
    idx = equity.index
    trips = round_trips(trades, equity)
    syms = sorted({t.symbol for t in trips} | {s for v in lists.values() for s in v})
    rp = Replayer(market, idx, syms, rf_daily)
    b = basket.reindex(idx).ffill().pct_change().fillna(0.0).to_numpy()
    keep = ~np.isin(idx.year, list(exclude_years))
    keep[0] = False
    own = _alpha(rp.replay(trips), b, rp.rf, keep)
    rng = np.random.default_rng(seed)
    years = idx.year.to_numpy()
    list_cols = {y: np.array([rp.col[s] for s in v if s in rp.col]) for y, v in lists.items()}
    alphas = np.empty(n)
    for k in range(n):
        tw: list[Trip] = []
        for t in trips:
            if kind == "stock":
                cols = list_cols.get(int(years[t.entry]), np.array([], dtype=int))
                cols = cols[rp.listed[t.entry, cols]] if len(cols) else cols
                if len(cols) == 0:
                    tw.append(t)
                    continue
                tw.append(Trip(rp.symbols[int(rng.choice(cols))], t.entry, t.exit, t.weight))
            else:
                hold = t.exit - t.entry
                y = years[t.entry]
                days = np.flatnonzero(years == y)
                days = days[days + hold < len(idx)]
                cols = list_cols.get(int(y), np.array([], dtype=int))
                if len(days) == 0 or len(cols) == 0:
                    tw.append(t)
                    continue
                e = int(rng.choice(days))
                live = cols[rp.listed[e, cols]]
                if len(live) == 0:
                    tw.append(t)
                    continue
                tw.append(Trip(rp.symbols[int(rng.choice(live))], e, e + hold, t.weight))
        alphas[k] = _alpha(rp.replay(tw), b, rp.rf, keep)
    return {"kind": kind, "runs": n, "trips": len(trips), "replayed_alpha": own,
            "twin_alpha_median": float(np.median(alphas)), "twin_alpha_p90": float(np.percentile(alphas, 90)),
            "share_beaten": float((alphas < own).mean())}
