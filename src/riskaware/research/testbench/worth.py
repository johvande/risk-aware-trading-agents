"""The "worth trading" check: end wealth from Belgium, after taxes, against a tracker you can actually buy.

Skill is judged after trading costs only (cost layer A, the repo's "realistic" model). This check comes once, at the
very end, for the single final rule, and answers a different question: is it worth running from a Belgian account?

1. **Haircut.** Live results usually fall short of backtests, so the rule's daily extra return over the tracker is
   cut first: ``r = r_tracker + h (r_rule - r_tracker)`` with ``h`` = 0.5 (the go/stop figure), 0.25 and 0.75.
2. **Layer B, stock exchange tax (TOB).** 0.35% of every buy and sell of shares, at most EUR 1,600 per trade. The
   tracker pays its own rate on its one buy and one sell (default 0.12%, at most EUR 1,300, the usual rate for a
   distributing fund; an accumulating fund registered in Belgium pays 1.32%: set the rate of the fund you would buy).
3. **Layer C, capital gains tax.** 10% of the net gains realised in a calendar year above an exemption of EUR 10,000;
   losses offset gains only within the same year. An unused exemption carries forward, by default EUR 1,000 a year up
   to EUR 15,000 in total. The rule pays every year on its realised gains; the tracker pays once, when it is sold.
   The tax is booked on the year's last trading day (in reality it is paid later, which slightly favours the rule).

The tax is applied as if it had been in force in every year, on an account of 100,000 counted in euros (no currency
conversion). Left out: currency costs, tax on dividends (the backtest's prices include reinvested dividends), the
rules for speculative transactions, and whether a trading bot counts as normal management of private assets.

**Unverified defaults.** The 0.35% rate and the EUR 1,600 cap were checked with FPS Finance on 1 Dec 2026; the 10%
rate and the EUR 10,000 exemption come from KPMG's summary of the law of 3 April 2026. The tracker's rate and cap and
the carry-forward amounts are from memory and must be checked against the legal text before the check is used for a
decision. All of them are parameters. This is a model, not tax advice.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from ...backtest import metrics as M


@dataclass(frozen=True)
class BelgianTax:
    tob_shares: float = 0.0035
    tob_shares_cap: float = 1600.0
    tob_tracker: float = 0.0012  # unverified default: set the rate of your fund
    tob_tracker_cap: float = 1300.0  # unverified default
    cgt_rate: float = 0.10
    cgt_exemption: float = 10_000.0
    carry_per_year: float = 1_000.0  # unverified default
    carry_max: float = 15_000.0  # unverified default (total exemption with carry-forward)

    def to_dict(self) -> dict:
        return asdict(self)


def _tob(value: float, rate: float, cap: float) -> float:
    return min(abs(value) * rate, cap)


def next_carry(carry: float, gain: float, tax: BelgianTax) -> float:
    """The carried-forward exemption after a year with net realised ``gain``: an unused part of the base exemption
    adds at most ``carry_per_year``; a gain above the base exemption uses the carried amount up first."""
    base = tax.cgt_exemption
    if gain < base:
        return min(carry + min(base - max(gain, 0.0), tax.carry_per_year), tax.carry_max - base)
    return max(carry - (gain - base), 0.0)


def rule_after_tax(equity: pd.Series, trades: pd.DataFrame, tracker: pd.Series, haircut: float,
                   tax: BelgianTax = BelgianTax()) -> dict:
    """The rule's wealth path after the haircut and layers B and C (module docstring)."""
    idx = equity.index
    r_rule = equity.pct_change().fillna(0.0).to_numpy()
    r_tr = tracker.reindex(idx).ffill().pct_change().fillna(0.0).to_numpy()
    r = r_tr + haircut * (r_rule - r_tr)
    eq_raw = equity.to_numpy()
    fills = trades.assign(date=pd.to_datetime(trades["date"])) if len(trades) else trades
    by_day: dict[pd.Timestamp, list] = {}
    for row in fills.itertuples(index=False) if len(fills) else []:
        by_day.setdefault(pd.Timestamp(row.date), []).append(row)
    years = sorted(set(idx.year))
    last_of_year = {y: idx[idx.year == y][-1] for y in years}
    w = np.empty(len(idx))
    value = float(eq_raw[0])
    gains: dict[int, float] = {}
    carry, tob_paid, cgt_paid = 0.0, 0.0, 0.0
    for i, ts in enumerate(idx):
        if i:
            value *= 1.0 + r[i]
        scale = value / eq_raw[i] if eq_raw[i] > 0 else 1.0
        for row in by_day.get(ts, []):
            t = _tob(float(row.value) * scale, tax.tob_shares, tax.tob_shares_cap)
            value -= t
            tob_paid += t
            if row.side == "SELL" and np.isfinite(row.pnl):
                gains[ts.year] = gains.get(ts.year, 0.0) + float(row.pnl) * scale
        if ts == last_of_year[ts.year]:
            g = gains.get(ts.year, 0.0)
            avail = min(tax.cgt_exemption + carry, tax.carry_max)
            taxable = max(g - avail, 0.0)
            carry = next_carry(carry, g, tax)
            c = tax.cgt_rate * taxable
            value -= c
            cgt_paid += c
        w[i] = value
    path = pd.Series(w, index=idx)
    return {"end_wealth": float(w[-1]), "tob_paid": tob_paid, "cgt_paid": cgt_paid, "path": path}


def tracker_after_tax(tracker: pd.Series, cash: float, tax: BelgianTax = BelgianTax()) -> dict:
    """Buy the tracker on the first day and sell it on the last: one TOB each way, one capital gains tax at the end
    with the exemption plus what a never-used exemption carried forward."""
    t = tracker.dropna()
    buy = _tob(cash, tax.tob_tracker, tax.tob_tracker_cap)
    units_value = (cash - buy) * t / t.iloc[0]
    gross = float(units_value.iloc[-1])
    sell = _tob(gross, tax.tob_tracker, tax.tob_tracker_cap)
    carry = 0.0
    for _ in sorted(set(t.index.year))[:-1]:  # no gain realised before the sale
        carry = next_carry(carry, 0.0, tax)
    avail = tax.cgt_exemption + carry
    gain = gross - sell - cash
    cgt = tax.cgt_rate * max(gain - avail, 0.0)
    path = units_value.copy()
    path.iloc[-1] = gross - sell - cgt
    return {"end_wealth": gross - sell - cgt, "tob_paid": buy + sell, "cgt_paid": cgt, "path": path}


def worth_trading(equity: pd.Series, trades: pd.DataFrame, tracker: pd.Series, rf_daily: pd.Series | None = None,
                  tax: BelgianTax = BelgianTax(), haircuts: tuple[float, ...] = (0.5, 0.25, 0.75)) -> dict:
    """The go/no-go figure: end wealth of the rule (after haircut and all three cost layers) against the tracker, plus
    the smoother-ride comparison with a mix of two thirds tracker and one third cash."""
    cash = float(equity.iloc[0])
    trk = tracker_after_tax(tracker.reindex(equity.index).ffill(), cash, tax)
    rows = {}
    for h in haircuts:
        r = rule_after_tax(equity, trades, tracker, h, tax)
        rows[f"haircut_{h:g}"] = {"keep_share_of_extra_return": h, "end_wealth": r["end_wealth"],
                                  "tob_paid": r["tob_paid"], "cgt_paid": r["cgt_paid"],
                                  "max_drawdown": M.max_drawdown(r["path"])[0],
                                  "beats_tracker": r["end_wealth"] >= trk["end_wealth"]}
    tr = tracker.reindex(equity.index).ffill()
    rf = rf_daily.reindex(equity.index).fillna(0.0) if rf_daily is not None else pd.Series(0.0, index=equity.index)
    mix = (1 + (2 / 3) * tr.pct_change().fillna(0.0) + (1 / 3) * rf).cumprod() * cash
    return {"tax": tax.to_dict(), "tracker": {"end_wealth": trk["end_wealth"], "tob_paid": trk["tob_paid"],
                                               "cgt_paid": trk["cgt_paid"], "max_drawdown": M.max_drawdown(tr)[0]},
            "mix_two_thirds_tracker": {"end_wealth_before_tax": float(mix.iloc[-1]),
                                       "max_drawdown": M.max_drawdown(mix)[0]},
            "rule": rows, "go": rows.get("haircut_0.5", {}).get("beats_tracker")}
