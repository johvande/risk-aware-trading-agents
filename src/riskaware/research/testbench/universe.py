"""The yearly stock list, the gate that keeps a rule inside it, and the equal-weight basket of the same list.

**The list rule (written down before the first run).** For each calendar year Y the bench takes, on the last
trading day of Y-1:

1. the stocks that were members of the index on that day (``membership.csv``; every stock when there is no file);
2. that were listed on that day and had at least ``min_history`` (126) bars by then;
3. ranked by their median daily traded value (close as traded x volume) over the last 63 trading days;
4. the top ``size`` (100) of them.

Only data up to that day is used, so the list is known before Y starts. Traded value stands in for size because a
market-cap history needs shares outstanding for every day, which the price data does not have; the two rank large US
stocks in nearly the same order, but not exactly.

**The gate.** During Y a rule may only buy stocks on Y's list that are still listed. It keeps the stocks it already
holds after they drop off the list, and its own exits decide when to sell them. A delisted holding is sold at the
next open (see ``market``).

**The equal-weight basket.** On the first trading day of each year it buys every stock on that year's list in equal
amounts at the close and holds them to the year's last close, without rebalancing; a delisted stock is held at its
last price, as cash that earns nothing. Then it is re-formed with the new list. Over a single year with a fixed list it
is the same as the repo's ``equal_weight_curve`` (``research/stats.py:72``).
"""

from __future__ import annotations

from datetime import date
from typing import Any

import numpy as np
import pandas as pd

from ...strategy import Strategy
from ...types import Action, Signal
from .market import LongMarket

LIST_SIZE = 100
MIN_HISTORY = 126
VALUE_WINDOW = 63


def yearly_lists(market: LongMarket, years: list[int], size: int = LIST_SIZE, min_history: int = MIN_HISTORY,
                 window: int = VALUE_WINDOW) -> dict[int, list[str]]:
    """Year -> its stock list, by the rule in the module docstring."""
    cal = market.calendar
    out: dict[int, list[str]] = {}
    stocks = market.stocks()
    for y in years:
        before = cal[cal < pd.Timestamp(date(y, 1, 1))]
        if len(before) == 0:
            raise ValueError(f"no trading day before {y}: the data must start at least a year before the first year")
        day = before[-1]
        members = market.membership.members(day.date(), stocks)
        scores: list[tuple[float, str]] = []
        for s in members:
            if not market.listed(s, day.date()):
                continue
            r = market.raw(s)
            r = r.loc[r.index <= day]
            if len(r) < min_history:
                continue
            tail = r.iloc[-window:]
            value = float((pd.to_numeric(tail["close"]) * pd.to_numeric(tail["volume"])).median())
            if np.isfinite(value) and value > 0:
                scores.append((value, s))
        scores.sort(key=lambda t: (-t[0], t[1]))
        out[y] = sorted(s for _, s in scores[:size])
    return out


def missing_members(market: LongMarket, years: list[int]) -> dict[int, dict[str, int]]:
    """Per year: index members on the last day of the year before, and how many of them have no prices (the
    survivorship gap of a price source without delisted stocks)."""
    spells = market.membership.spells
    if spells is None:
        return {}
    cal = market.calendar
    out = {}
    for y in years:
        before = cal[cal < pd.Timestamp(date(y, 1, 1))]
        if len(before) == 0:
            continue
        day = before[-1].date()
        members = market.membership.members(day, sorted(spells))
        gone = [s for s in members if not market.listed(s, day)]
        out[y] = {"members": len(members), "without_prices": len(gone)}
    return out


def fixed_lists(symbols: list[str], years: list[int]) -> dict[int, list[str]]:
    """The same list every year (today's list: the fallback with hindsight)."""
    return {y: sorted(symbols) for y in years}


class UniverseGate(Strategy):
    """Wraps a rule: drops its buys outside the year's list or of delisted stocks, and sells delisted holdings."""

    def __init__(self, inner: Strategy, lists: dict[int, list[str]], delisted: dict[str, date]):  # noqa: D107
        self.inner = inner
        self.name = inner.name
        self.description = getattr(inner, "description", "")
        self.params = getattr(inner, "params", {})
        self.lists = {y: set(v) for y, v in lists.items()}
        self.delisted = dict(delisted)
        self.dropped: dict[str, int] = {"not on the year's list": 0, "delisted": 0}

    def on_start(self, universe: list[str]) -> None:
        self.inner.on_start(universe)

    def warmup_bars(self) -> int:
        return self.inner.warmup_bars()

    def _gone(self, sym: str, day: date) -> bool:
        d = self.delisted.get(sym)
        return d is not None and day > d

    def on_bar(self, ctx: Any) -> list[Signal]:
        day = ctx.day
        allowed = self.lists.get(day.year, set())
        out: list[Signal] = []
        sold: set[str] = set()
        for sig in self.inner.on_bar(ctx) or []:
            if sig.action == Action.BUY:
                if self._gone(sig.symbol, day):
                    self.dropped["delisted"] += 1
                    continue
                if sig.symbol not in allowed:
                    self.dropped["not on the year's list"] += 1
                    continue
            if sig.action == Action.SELL:
                sold.add(sig.symbol)
            out.append(sig)
        for sym in self.delisted:
            if sym not in sold and self._gone(sym, day) and ctx.position(sym) is not None:
                out.append(Signal(sym, Action.SELL, 0.9, "delisted: sold at the last traded price", fraction=1.0,
                                  emergency=True))
        return out


def basket_curve(market: LongMarket, lists: dict[int, list[str]], index: pd.DatetimeIndex,
                 cash: float) -> pd.Series:
    """The equal-weight basket re-formed each January (module docstring), on total-return closes, over ``index``."""
    value = float(cash)
    parts: list[pd.Series] = []
    prev: pd.Timestamp | None = None
    for y in sorted({ts.year for ts in index}):
        days = index[index.year == y]
        # the first year buys at its first close (as the repo does); later years at the previous year's last close,
        # so no day's return falls between two baskets
        span = days if prev is None else pd.DatetimeIndex([prev]).append(days)
        syms = [s for s in lists.get(y, []) if market.has(s)]
        cols = []
        for s in syms:
            c = market.frame(s)["close"].reindex(span).ffill()
            if pd.notna(c.iloc[0]) and c.iloc[0] > 0:
                cols.append(c / c.iloc[0])
        if not cols:
            seg = pd.Series(value, index=span)
        else:
            seg = pd.concat(cols, axis=1).mean(axis=1) * value
        seg = seg.loc[days]
        parts.append(seg)
        value = float(seg.iloc[-1])
        prev = days[-1]
    return pd.concat(parts)
