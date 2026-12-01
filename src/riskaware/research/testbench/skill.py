"""How the bench measures skill: alpha with a t-statistic, the Holm correction, the verdicts and the power table.

**Alpha.** A long-only rule earns money because stocks rise, and a trend rule sits partly in cash. So skill is the
intercept of a regression of the rule's daily excess return (over the cash rate) on the yardstick's daily excess
return: ``r - rf = alpha + beta (b - rf) + e``. A rule that behaves like 60% basket and 40% cash is compared with
exactly that mix. The t-statistic uses Newey-West standard errors with 5 lags, so a week of correlated days does not
look like five independent ones. The main yardstick is the equal-weight basket of the same stock list; the second
is SPY. Only the days asked for enter the regression (the clean test years leave out every day of 2020 and 2022).

**Edge ratio** = yearly alpha / yearly wobble of the residual ``e``, the number the power table is written in.
Over ``n`` years the t-statistic is about edge ratio x sqrt(n).

**Verdicts** (pass marks of the proposal, fix 5): *shown* = alpha > 0, clears the Holm bar across the primary rules
and the three core checks hold; *promising* = alpha > 0 with t >= 0.84 (one-sided p < 0.20) and the core checks hold;
*not shown* = anything else. A miss is "not shown", never "no alpha".
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from statistics import NormalDist

import numpy as np
import pandas as pd

TRADING_DAYS = 252
NW_LAGS = 5
PROMISING_T = 0.84
HOLM_ALPHA = 0.05
TWIN_BAR = 0.90
_N = NormalDist()


def _returns(s: pd.Series) -> pd.Series:
    return s.dropna().pct_change().dropna()


def day_mask(index: pd.DatetimeIndex, exclude_years: tuple[int, ...] = ()) -> np.ndarray:
    return ~np.isin(index.year, list(exclude_years))


def newey_west_ols(y: np.ndarray, x: np.ndarray, lags: int = NW_LAGS) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """OLS of y on [1, x]: coefficients, Newey-West standard errors (Bartlett weights), residuals."""
    X = np.column_stack([np.ones_like(x), x])
    xtx_inv = np.linalg.pinv(X.T @ X)
    coef = xtx_inv @ X.T @ y
    e = y - X @ coef
    u = X * e[:, None]
    s = u.T @ u
    for k in range(1, min(lags, len(y) - 1) + 1):
        w = 1.0 - k / (lags + 1.0)
        g = u[k:].T @ u[:-k]
        s += w * (g + g.T)
    cov = xtx_inv @ s @ xtx_inv
    return coef, np.sqrt(np.maximum(np.diag(cov), 0.0)), e


@dataclass
class Alpha:
    yardstick: str
    days: int
    years: float
    alpha_annual: float
    beta: float
    t_stat: float
    p_one_sided: float
    residual_vol: float
    edge_ratio: float

    def to_dict(self) -> dict:
        return asdict(self)


def alpha(equity: pd.Series, yardstick: pd.Series, rf_daily: pd.Series | None = None, name: str = "basket",
          exclude_years: tuple[int, ...] = (), lags: int = NW_LAGS) -> Alpha:
    """Alpha of ``equity`` against ``yardstick`` over the days not in ``exclude_years`` (module docstring)."""
    r = _returns(equity)
    b = yardstick.reindex(equity.index).ffill().pct_change().reindex(r.index).fillna(0.0)
    rf = rf_daily.reindex(r.index).fillna(0.0) if rf_daily is not None else pd.Series(0.0, index=r.index)
    keep = day_mask(r.index, exclude_years)
    y = (r - rf).to_numpy()[keep]
    x = (b - rf).to_numpy()[keep]
    n = len(y)
    if n < 20:
        return Alpha(name, n, n / TRADING_DAYS, math.nan, math.nan, math.nan, math.nan, math.nan, math.nan)
    coef, se, e = newey_west_ols(y, x, lags)
    a_ann = float(coef[0] * TRADING_DAYS)
    t = float(coef[0] / se[0]) if se[0] > 0 else math.nan
    vol = float(e.std(ddof=2) * math.sqrt(TRADING_DAYS))
    return Alpha(name, n, n / TRADING_DAYS, a_ann, float(coef[1]), t,
                 float(1.0 - _N.cdf(t)) if math.isfinite(t) else math.nan, vol, a_ann / vol if vol > 0 else math.nan)


def yearly_table(equity: pd.Series, basket: pd.Series, spy: pd.Series, rf_daily: pd.Series | None = None) -> pd.DataFrame:
    """Per calendar year: the rule's, the basket's and SPY's return, and the rule's alpha against the basket."""
    rows = []
    for y in sorted(set(equity.index.year)):
        m = equity.index.year == y
        e, bk, sp = equity[m], basket.reindex(equity.index)[m], spy.reindex(equity.index)[m]
        # a year's return runs from the previous year's last close when there is one
        prev = equity.index[equity.index.year < y]
        if len(prev):
            p = prev[-1]
            e0, b0, s0 = equity[p], basket.reindex(equity.index)[p], spy.reindex(equity.index)[p]
        else:
            e0, b0, s0 = e.iloc[0], bk.iloc[0], sp.iloc[0]
        a = alpha(e, bk, rf_daily) if m.sum() > 25 else None
        rows.append({"year": y, "rule": e.iloc[-1] / e0 - 1, "basket": bk.iloc[-1] / b0 - 1, "spy": sp.iloc[-1] / s0 - 1,
                     "alpha_vs_basket": a.alpha_annual if a else math.nan, "beta": a.beta if a else math.nan})
    return pd.DataFrame(rows).set_index("year")


def holm(pvalues: dict[str, float], level: float = HOLM_ALPHA) -> dict[str, dict]:
    """Holm's step-down correction: for each rule, its threshold and whether it clears it."""
    order = sorted(pvalues, key=lambda k: (math.inf if not math.isfinite(pvalues[k]) else pvalues[k]))
    m = len(order)
    out, going = {}, True
    for i, k in enumerate(order):
        thr = level / (m - i)
        ok = going and math.isfinite(pvalues[k]) and pvalues[k] <= thr
        going = going and ok
        out[k] = {"p": pvalues[k], "rank": i + 1, "threshold": thr, "t_bar": _N.inv_cdf(1 - thr), "passes": ok}
    return out


@dataclass
class Verdict:
    verdict: str  # shown, promising, not shown
    alpha_annual: float
    t_stat: float
    holm_passes: bool | None
    checks: dict[str, bool | None] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def core_checks(slot_alphas: dict[int, float], twin_share_beaten: float | None, spy_alpha: float) -> dict[str, bool | None]:
    """The three core checks: alpha positive at all but at most one slot count (5 of 6), beats 90% of its twin's runs,
    alpha against SPY positive. ``None`` means the check was not run."""
    vals = [v for v in slot_alphas.values() if math.isfinite(v)]
    need = max(len(slot_alphas) - 1, 1)
    return {"slot_counts": (sum(v > 0 for v in vals) >= need) if vals else None,
            "twin": None if twin_share_beaten is None else bool(twin_share_beaten >= TWIN_BAR),
            "spy_alpha": None if not math.isfinite(spy_alpha) else bool(spy_alpha > 0)}


def verdict(main: Alpha, holm_passes: bool | None, checks: dict[str, bool | None]) -> Verdict:
    notes = []
    missing = [k for k, v in checks.items() if v is None]
    if missing:
        notes.append(f"check{'s' if len(missing) > 1 else ''} not run: {', '.join(missing)}; a check not run does "
                     "not hold")
    if holm_passes is None:
        notes.append("Holm bar not applied (fewer than the primary rules have run); 'shown' is not possible yet")
    core = all(v is True for v in checks.values())
    pos = math.isfinite(main.alpha_annual) and main.alpha_annual > 0
    if pos and core and holm_passes:
        v = "shown"
    elif pos and core and math.isfinite(main.t_stat) and main.t_stat >= PROMISING_T:
        v = "promising"
    else:
        v = "not shown"
    return Verdict(v, main.alpha_annual, main.t_stat, holm_passes, checks, notes)


def power_table(years: float, edges: tuple[float, ...] = (0.0, 0.3, 0.5, 0.75, 1.0), n_rules: int = 4) -> pd.DataFrame:
    """Chance that a rule with a given true edge ratio reaches "shown": alone (one-sided 5%) and after Holm, worst case
    (one-sided 5% / ``n_rules``). Textbook normal approximation: steady edge, independent years."""
    z1 = _N.inv_cdf(1 - HOLM_ALPHA)
    zh = _N.inv_cdf(1 - HOLM_ALPHA / n_rules)
    rows = [{"edge_ratio": e, "alone": 1 - _N.cdf(z1 - e * math.sqrt(years)),
             "after_holm_worst_case": 1 - _N.cdf(zh - e * math.sqrt(years))} for e in edges]
    return pd.DataFrame(rows).set_index("edge_ratio")


def alpha_series(equity: pd.Series, yardstick: pd.Series, rf_daily: pd.Series | None = None,
                 exclude_years: tuple[int, ...] = ()) -> pd.Series:
    """Daily alpha plus residual (the return left after the yardstick exposure), for the deflated Sharpe ratio."""
    r = _returns(equity)
    b = yardstick.reindex(equity.index).ffill().pct_change().reindex(r.index).fillna(0.0)
    rf = rf_daily.reindex(r.index).fillna(0.0) if rf_daily is not None else pd.Series(0.0, index=r.index)
    keep = day_mask(r.index, exclude_years)
    y, x = (r - rf)[keep], (b - rf)[keep]
    coef, _, _ = newey_west_ols(y.to_numpy(), x.to_numpy())
    return y - coef[1] * x


def deflated_sharpe(series: pd.Series, trial_sharpes: list[float]) -> dict[str, float]:
    """Deflated Sharpe ratio (Bailey and Lopez de Prado, 2014) of a daily series, given the daily Sharpe ratios of
    every trial run on the same years (this one included). Reported, never a pass mark."""
    x = series.dropna().to_numpy()
    t = len(x)
    if t < 30 or x.std() == 0:
        return {"dsr": math.nan}
    sr = float(x.mean() / x.std(ddof=1))
    skew = float(((x - x.mean()) ** 3).mean() / x.std() ** 3)
    kurt = float(((x - x.mean()) ** 4).mean() / x.std() ** 4)
    n = max(len(trial_sharpes), 1)
    if n > 1:
        v = float(np.var(trial_sharpes, ddof=1))
        g = 0.5772156649
        sr0 = math.sqrt(v) * ((1 - g) * _N.inv_cdf(1 - 1 / n) + g * _N.inv_cdf(1 - 1 / (n * math.e)))
    else:
        sr0 = 0.0
    den = math.sqrt(max(1 - skew * sr + (kurt - 1) / 4 * sr * sr, 1e-12))
    return {"dsr": _N.cdf((sr - sr0) * math.sqrt(t - 1) / den), "sharpe_daily": sr, "sr0_daily": sr0, "trials": n}


def sharpe_change(equity_new: pd.Series, equity_old: pd.Series, rf_daily: pd.Series | None = None,
                  exclude_years: tuple[int, ...] = (), n_boot: int = 2000, block: int = 5, seed: int = 0) -> dict:
    """Change in Sharpe ratio of a rule against another on the same days (fix 3's mark), with a moving-block
    bootstrap of the paired daily returns. The change is "shown" when the 95% range excludes zero."""
    a, b = _returns(equity_new), _returns(equity_old)
    idx = a.index.intersection(b.index)
    idx = idx[day_mask(idx, exclude_years)]
    rf = rf_daily.reindex(idx).fillna(0.0).to_numpy() if rf_daily is not None else np.zeros(len(idx))
    ra, rb = a.reindex(idx).to_numpy(), b.reindex(idx).to_numpy()

    def sh(r: np.ndarray, f: np.ndarray) -> float:
        s = r.std()
        return float((r - f).mean() / s * math.sqrt(TRADING_DAYS)) if s > 0 else math.nan

    n = len(idx)
    rng = np.random.default_rng(seed)
    nb = max(1, math.ceil(n / block))
    starts = rng.integers(0, max(1, n - block + 1), size=(n_boot, nb))
    ii = (starts[:, :, None] + np.arange(block)[None, None, :]).reshape(n_boot, -1)[:, :n]
    d = np.array([sh(ra[i], rf[i]) - sh(rb[i], rf[i]) for i in ii])
    d = d[np.isfinite(d)]
    lo, hi = (float(v) for v in np.percentile(d, [2.5, 97.5]))
    return {"sharpe_new": sh(ra, rf), "sharpe_old": sh(rb, rf), "change": sh(ra, rf) - sh(rb, rf),
            "ci95_low": lo, "ci95_high": hi, "shown": bool(lo > 0), "days": n}
