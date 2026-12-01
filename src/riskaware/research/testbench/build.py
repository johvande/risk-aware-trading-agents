"""Building a long-market folder (see ``market``): the S&P 500 membership history and the daily bars.

**Membership** comes from the public lists of S&P 500 members since 1996 by Farrell Aultman
(github.com/fja05680/sp500, MIT licence): a CSV of ``date,tickers`` snapshots, one row per change. ``membership_spells``
turns it into ``symbol,start,end`` spells: a spell starts on the first snapshot that lists the ticker and ends the day
before the first snapshot that does not (each snapshot is a change date). Tickers are as the list spells them (``BRK.B``); a ticker that was reused by
another company later can point at the wrong prices, which ``coverage`` catches when the prices start after the
spell does. Renamed companies (``RENAMES``) are moved to their current ticker, under which Yahoo keeps their history.

**Prices** come from Yahoo Finance (``yfinance``, ``auto_adjust=False``; the same columns as the bundled periods).
Yahoo keeps few delisted stocks, so most former members that failed or were bought have no prices: the stock list
then leaves them out, and the bench labels every result *description only*. ``coverage`` counts them by year.

**Cash** is BIL from its first day (30 May 2007). Before that a stand-in is built from Yahoo's 13-week T-bill yield
(``^IRX``): each day earns the yield / 252, joined to BIL so that the two meet on BIL's first day.
"""

from __future__ import annotations

import gzip
import io
import json
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

from .market import COLUMNS, MANIFEST_FILE, MARKET_FILE, MEMBERSHIP_FILE, sha256

FJA05680_URL = ("https://raw.githubusercontent.com/fja05680/sp500/master/"
                "S%26P%20500%20Historical%20Components%20%26%20Changes%20(Updated).csv")


def membership_spells(snapshots: pd.DataFrame) -> pd.DataFrame:
    """``date,tickers`` snapshots -> ``symbol,start,end`` spells (``end`` empty while still a member)."""
    snaps = snapshots.assign(date=pd.to_datetime(snapshots["date"])).sort_values("date")
    sets = [(row.date.date(), {t.strip().upper() for t in str(row.tickers).split(",") if t.strip()})
            for row in snaps.itertuples(index=False)]
    open_: dict[str, date] = {}
    rows = []
    for d, members in sets:
        for s in members:
            if s not in open_:
                open_[s] = d
        for s in [s for s in open_ if s not in members]:
            # a snapshot is a change date: the stock was a member up to the day before the one that drops it
            rows.append({"symbol": s, "start": open_.pop(s).isoformat(), "end": (d - timedelta(days=1)).isoformat()})
    for s, a in open_.items():
        rows.append({"symbol": s, "start": a.isoformat(), "end": ""})
    return pd.DataFrame(rows, columns=["symbol", "start", "end"]).sort_values(["symbol", "start"]).reset_index(drop=True)


def members_between(spells: pd.DataFrame, first: date, last: date) -> list[str]:
    """Every ticker that was a member at some point between ``first`` and ``last``."""
    end = pd.to_datetime(spells["end"].replace("", None)).fillna(pd.Timestamp.max)
    start = pd.to_datetime(spells["start"])
    keep = (start <= pd.Timestamp(last)) & (end >= pd.Timestamp(first))
    return sorted(set(spells.loc[keep, "symbol"]))


#: Tickers the membership list spells as they were, for companies that still trade under a new ticker (renames and
#: legal-successor mergers only, never a takeover by another company). Yahoo keeps the full history under the new
#: ticker and nothing under the old one. Applied only when the old ticker has no prices and the new one has prices on
#: the first day of the old spell (``apply_renames``). Chains point to the latest ticker (WLP -> ANTM -> ELV).
RENAMES: dict[str, str] = {
    "WLP": "ELV", "ANTM": "ELV",  # WellPoint -> Anthem -> Elevance Health
    "BBT": "TFC",  # BB&T -> Truist (BB&T the legal survivor)
    "HRS": "LHX",  # Harris -> L3Harris
    "ABC": "COR",  # AmerisourceBergen -> Cencora
    "FISV": "FI",  # Fiserv
    "PKI": "RVTY",  # PerkinElmer -> Revvity
    "FLT": "CPAY",  # FleetCor -> Corpay
    "TMK": "GL",  # Torchmark -> Globe Life
    "COG": "CTRA",  # Cabot Oil & Gas -> Coterra
    "HCP": "DOC", "PEAK": "DOC",  # HCP -> Healthpeak
    "CTL": "LUMN",  # CenturyLink -> Lumen
    "CBS": "PARA", "VIAC": "PARA",  # CBS -> ViacomCBS -> Paramount Global
    "KFT": "MDLZ",  # Kraft Foods Inc -> Mondelez
    "WAG": "WBA",  # Walgreen -> Walgreens Boots Alliance
    "FB": "META",
    "SYMC": "GEN", "NLOK": "GEN",  # Symantec -> NortonLifeLock -> Gen Digital
    "DISCA": "WBD",  # Discovery -> Warner Bros. Discovery
    "UTX": "RTX",  # United Technologies -> Raytheon Technologies -> RTX
    "WLTW": "WTW",  # Willis Towers Watson
    "BHGE": "BKR",  # Baker Hughes
    "JEC": "J",  # Jacobs
    "HCN": "WELL",  # Health Care REIT -> Welltower
    "PCLN": "BKNG",  # Priceline -> Booking
    "DPS": "KDP",  # Dr Pepper Snapple -> Keurig Dr Pepper
    "CBG": "CBRE",
    "LUK": "JEF",  # Leucadia -> Jefferies Financial
    "BLL": "BALL",
    "ADS": "BFH",  # Alliance Data -> Bread Financial
    "KORS": "CPRI",  # Michael Kors -> Capri
    "COH": "TPR",  # Coach -> Tapestry
    "FBHS": "FBIN",  # Fortune Brands Home & Security -> Fortune Brands Innovations
    "RE": "EG",  # Everest Re -> Everest Group
    "ARNC": "HWM",  # Arconic Inc -> Howmet
    "LB": "BBWI",  # L Brands -> Bath & Body Works
    "MHP": "SPGI", "MHFI": "SPGI",  # McGraw-Hill -> McGraw Hill Financial -> S&P Global
    "GPS": "GAP",
}


def apply_renames(spells: pd.DataFrame, frames: dict[str, pd.DataFrame],
                  renames: dict[str, str] = RENAMES) -> tuple[pd.DataFrame, dict]:
    """Move the spells of a renamed ticker to its current ticker (see ``RENAMES``), then join spells of the same
    ticker that touch or overlap. Returns the new spells and what was applied or refused, and why."""
    out = spells.copy()
    applied, refused = {}, {}
    for old, new in renames.items():
        rows = out["symbol"] == old
        if not rows.any():
            continue
        if old in frames and not frames[old].empty:
            refused[old] = f"{old} has its own prices"
            continue
        f = frames.get(new)
        first = pd.Timestamp(min(out.loc[rows, "start"]))
        if f is None or f.empty or f.index[0] > first + pd.Timedelta(days=10):
            refused[old] = f"{new} has no prices on {first.date()}"
            continue
        out.loc[rows, "symbol"] = new
        applied[old] = new
    merged = []
    for sym, g in out.groupby("symbol", sort=True):
        g = g.assign(s=pd.to_datetime(g["start"]),
                     e=pd.to_datetime(g["end"].replace("", None)).fillna(pd.Timestamp.max)).sort_values("s")
        cur_s, cur_e = None, None
        for r in g.itertuples(index=False):
            if cur_s is not None and r.s <= cur_e + pd.Timedelta(days=1):
                cur_e = max(cur_e, r.e)
                continue
            if cur_s is not None:
                merged.append((sym, cur_s, cur_e))
            cur_s, cur_e = r.s, r.e
        merged.append((sym, cur_s, cur_e))
    res = pd.DataFrame([{"symbol": s, "start": a.date().isoformat(),
                         "end": "" if b == pd.Timestamp.max else b.date().isoformat()} for s, a, b in merged])
    return res, {"applied": applied, "refused": refused}


def yahoo_symbol(ticker: str) -> str:
    return ticker.replace(".", "-")


def cash_standin(irx: pd.DataFrame, bil: pd.DataFrame | None) -> pd.DataFrame:
    """BIL with a T-bill stand-in before its first day (module docstring). Both in the bundled-file columns."""
    y = pd.to_numeric(irx["close"], errors="coerce").ffill().clip(lower=0.0) / 100.0
    level = (1.0 + y / 252.0).cumprod()
    if bil is not None and not bil.empty:
        first = bil.index[0]
        bil_tr = bil["close"] * bil["adj"]
        before = level.loc[level.index < first]
        if len(before):
            scale = float(bil_tr.iloc[0]) / float(level.asof(first))
            before = before * scale
        stand = pd.DataFrame({c: before for c in ("open", "high", "low", "close")})
        stand["volume"], stand["adj"], stand["dividend"], stand["split"] = 1e6, 1.0, 0.0, 0.0
        real = bil.copy()
        return pd.concat([stand, real])[["open", "high", "low", "close", "volume", "adj", "dividend", "split"]]
    stand = pd.DataFrame({c: level * 100.0 for c in ("open", "high", "low", "close")})
    stand["volume"], stand["adj"], stand["dividend"], stand["split"] = 1e6, 1.0, 0.0, 0.0
    return stand


def coverage(spells: pd.DataFrame, frames: dict[str, pd.DataFrame], years: list[int]) -> dict:
    """For each year: members on the last day of the year before, and how many of them have prices on that day."""
    out = {}
    missing_all: set[str] = set()
    for y in years:
        day = pd.Timestamp(date(y - 1, 12, 31))
        start = pd.to_datetime(spells["start"])
        end = pd.to_datetime(spells["end"].replace("", None)).fillna(pd.Timestamp.max)
        members = sorted(set(spells.loc[(start <= day) & (end >= day), "symbol"]))
        have = [s for s in members if s in frames and not frames[s].empty
                and frames[s].index[0] <= day and frames[s].index[-1] >= day - pd.Timedelta(days=10)]
        miss = sorted(set(members) - set(have))
        missing_all |= set(miss)
        out[str(y)] = {"members": len(members), "with_prices": len(have), "missing": miss}
    return {"by_year": out, "missing_any_year": sorted(missing_all)}


def tidy(sym: str, df: pd.DataFrame) -> pd.DataFrame:
    """Yahoo's columns -> the bundled-file rows of one symbol."""
    d = df.copy()
    d.index = pd.to_datetime(d.index).tz_localize(None).normalize()
    d = d[d["Close"].notna() & (d["Close"] > 0)]
    o = d["Open"].where(d["Open"] > 0, d["Close"])
    h = pd.concat([d["High"], o, d["Close"]], axis=1).max(axis=1)
    lo = pd.concat([d["Low"].where(d["Low"] > 0), o, d["Close"]], axis=1).min(axis=1)
    adj = (d["Adj Close"] / d["Close"]).where(d["Adj Close"] > 0, 1.0)
    return pd.DataFrame({
        "date": d.index.strftime("%Y-%m-%d"), "symbol": sym, "open": o.round(4).to_numpy(),
        "high": h.round(4).to_numpy(), "low": lo.round(4).to_numpy(), "close": d["Close"].round(4).to_numpy(),
        "volume": d["Volume"].fillna(0).round().astype("int64").to_numpy(), "adj": adj.round(7).to_numpy(),
        "dividend": (d["Dividends"] if "Dividends" in d else 0.0).fillna(0.0).round(6).to_numpy(),
        "split": (d["Stock Splits"] if "Stock Splits" in d else 0.0).fillna(0.0).round(6).to_numpy()})


def download_yahoo(symbols: list[str], start: date, end: date, batch: int = 40) -> dict[str, pd.DataFrame]:
    """Daily bars from Yahoo, in batches with retries. Keys are the tickers as given (``BRK.B``)."""
    import yfinance as yf

    out: dict[str, pd.DataFrame] = {}
    for i in range(0, len(symbols), batch):
        part = symbols[i:i + batch]
        ys = [yahoo_symbol(s) for s in part]
        for attempt in range(4):
            try:
                raw = yf.download(tickers=ys, start=start.isoformat(), end=(end + timedelta(days=1)).isoformat(),
                                  auto_adjust=False, actions=True, group_by="ticker", progress=False, threads=True)
                break
            except Exception as exc:  # noqa: BLE001 - rate limits and timeouts: wait and retry
                print(f"  retry {attempt + 1} for {part[0]}..: {exc}")
                time.sleep(5 * (attempt + 1))
        else:
            print(f"  gave up on {', '.join(part)}")
            continue
        for s, y in zip(part, ys, strict=True):
            try:
                df = raw[y].dropna(how="all") if len(ys) > 1 else raw.dropna(how="all")
            except KeyError:
                continue
            if not df.empty and "Close" in df:
                out[s] = df
        print(f"  {min(i + batch, len(symbols))}/{len(symbols)} symbols, {len(out)} with data")
    return out


def write_folder(folder: Path, frames: dict[str, pd.DataFrame], spells: pd.DataFrame | None, source: dict,
                 years: list[int]) -> dict:
    """Write market_long.csv.gz (sorted, fixed gzip time), membership.csv and the manifest with coverage."""
    folder.mkdir(parents=True, exist_ok=True)
    rows = []
    for sym, f in sorted(frames.items()):
        g = f.reset_index().rename(columns={"index": "date"})
        g["date"] = pd.to_datetime(g["date"]).dt.strftime("%Y-%m-%d")
        g["symbol"] = sym
        rows.append(g[COLUMNS])
    table = pd.concat(rows).sort_values(["date", "symbol"], kind="stable")
    buf = io.StringIO()
    table.to_csv(buf, index=False, float_format="%.7g")
    with gzip.GzipFile(folder / MARKET_FILE, "wb", mtime=0) as gz:
        gz.write(buf.getvalue().encode())
    files = {MARKET_FILE: {"sha256": sha256(folder / MARKET_FILE), "rows": int(len(table))}}
    cov = None
    if spells is not None:
        spells.to_csv(folder / MEMBERSHIP_FILE, index=False)
        files[MEMBERSHIP_FILE] = {"sha256": sha256(folder / MEMBERSHIP_FILE), "rows": int(len(spells))}
        cov = coverage(spells, frames, years)
    complete = bool(source.get("survivorship_complete", False))
    man = {"name": "riskaware long market", "built": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           **source, "survivorship_complete": complete,
           "first": str(min(f.index[0] for f in frames.values()).date()),
           "last": str(max(f.index[-1] for f in frames.values()).date()),
           "symbols": len(frames), "files": files, "coverage": cov}
    (folder / MANIFEST_FILE).write_text(json.dumps(man, indent=2, default=str), encoding="utf-8")
    return man


def frames_from_rows(rows: pd.DataFrame) -> dict[str, pd.DataFrame]:
    rows = rows.assign(date=pd.to_datetime(rows["date"]))
    out = {}
    for s, g in rows.groupby("symbol"):
        f = g.drop(columns="symbol").set_index("date").sort_index()
        f.index.name = "date"
        out[str(s)] = f
    return out


__all__ = ["FJA05680_URL", "RENAMES", "apply_renames", "cash_standin", "coverage", "download_yahoo", "frames_from_rows", "members_between",
           "membership_spells", "tidy", "write_folder", "yahoo_symbol"]
