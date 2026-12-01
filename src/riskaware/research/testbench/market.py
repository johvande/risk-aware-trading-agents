"""The long market: daily bars for 2003 to 2025 (or any span), built on your machine and never shipped.

The bundled periods (``research/data.py``) hold three single years of 56 of today's megacaps. The test bench needs
about twenty years and the stocks that were large at the time, including the ones that later failed or were bought.
That data comes from a vendor you pay for, so it is not distributed: ``scripts/build_long_market.py`` writes it into
a folder on your machine, and this module reads that folder.

A folder holds:

* ``market_long.csv.gz``: the same columns as a bundled period (date, symbol, open, high, low, close, volume, adj,
  dividend, split), with SPY (the calendar and a yardstick) and BIL (the cash rate; before BIL traded, a stand-in
  built from the 13-week T-bill yield).
* ``membership.csv`` (optional): ``symbol,start,end``, one row per spell in the index the stock list is drawn from
  (an empty ``end`` means still a member). Without it, every stock in the file counts as a member all the time: that
  is today's list with hindsight, and every result says so.
* ``manifest_long.json``: what the folder holds, where it came from, and the SHA-256 of each file.

**Delistings.** A stock whose bars stop before the end of the data was delisted (bought, merged or failed) on the
day after its last bar. A run must be able to leave it, so its last close is carried forward as flat bars, with its
average volume of the 20 days before, to the end of the data. The bench sells a delisted holding at the next open,
which is that last close: the cash-out price is the last traded price, less the usual trading costs. For a cash
takeover that is close to what holders received; for a bankruptcy the last traded price is usually already near
zero. Flat bars cannot trigger a buy: the bench only lets a rule buy stocks that are listed and in that year's list.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from ..data import FrozenMarket

MARKET_FILE = "market_long.csv.gz"
MEMBERSHIP_FILE = "membership.csv"
MANIFEST_FILE = "manifest_long.json"
COLUMNS = ["date", "symbol", "open", "high", "low", "close", "volume", "adj", "dividend", "split"]
NON_STOCKS = {"SPY", "BIL", "SGOV", "SHV", "^IRX"}
#: a stock whose bars end this many trading days or more before the end of the data counts as delisted
DELIST_GAP_DAYS = 5


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@dataclass(frozen=True)
class Membership:
    """Spells of index membership: ``symbol -> [(start, end or None), ...]``. ``None`` means every stock always."""

    spells: dict[str, list[tuple[date, date | None]]] | None

    @property
    def clean(self) -> bool:
        """Whether the list comes from a membership history (no hindsight), not from today's file."""
        return self.spells is not None

    def members(self, on: date, symbols: list[str]) -> list[str]:
        if self.spells is None:
            return list(symbols)
        out = []
        for s in symbols:
            for a, b in self.spells.get(s, []):
                if a <= on and (b is None or on <= b):
                    out.append(s)
                    break
        return out

    @classmethod
    def read(cls, path: Path | None) -> Membership:
        if path is None or not Path(path).is_file():
            return cls(None)
        t = pd.read_csv(path, dtype=str).fillna("")
        spells: dict[str, list[tuple[date, date | None]]] = {}
        for row in t.itertuples(index=False):
            sym = str(row.symbol).strip().upper()
            if not sym:
                continue
            start = date.fromisoformat(str(row.start)[:10])
            end = date.fromisoformat(str(row.end)[:10]) if str(row.end).strip() else None
            spells.setdefault(sym, []).append((start, end))
        return cls(spells)


class LongMarket(FrozenMarket):
    """A ``FrozenMarket`` over a folder built by ``scripts/build_long_market.py`` (or over frames, in tests).

    Unlike a bundled period it has no fixed test window: the bench picks the dates. ``delisted`` maps each delisted
    stock to its last real trading day; its bars after that day are the flat carry-forward described above.
    """

    def __init__(self, frames: dict[str, pd.DataFrame], membership: Membership | None = None,
                 label: str = "long market", fingerprint: str | None = None, pad_delisted: bool = True,
                 source: dict | None = None):
        self.period = "long"
        self.membership = membership or Membership(None)
        self.source = source or {}
        if "SPY" not in frames:
            raise ValueError("the long market needs SPY: its days are the trading calendar")
        cal = frames["SPY"].index
        self.delisted: dict[str, date] = {}
        if pad_delisted:
            frames = dict(frames)
            last = cal[-1]
            for sym, f in list(frames.items()):
                if sym in NON_STOCKS or sym.startswith("^") or f.empty:
                    continue
                end = f.index[-1]
                gap = int(((cal > end) & (cal <= last)).sum())
                if gap >= DELIST_GAP_DAYS:
                    self.delisted[sym] = end.date()
                    frames[sym] = _pad_flat(f, cal[cal > end])
        self._raw = frames
        self.label = label
        self._fingerprint = fingerprint
        self._adjusted = {}

    @property
    def experiment_start(self) -> date:  # the bench always passes its own dates
        return self.calendar[0].date()

    def stocks(self) -> list[str]:
        return [s for s in self.symbols if s not in NON_STOCKS and not s.startswith("^")]

    def listed(self, symbol: str, on: date) -> bool:
        """Whether ``symbol`` had a real (not carried-forward) bar on or before ``on`` and was not yet delisted."""
        f = self._raw.get(symbol)
        if f is None or f.empty or f.index[0].date() > on:
            return False
        d = self.delisted.get(symbol)
        return d is None or on <= d

    def poisoned(self, cut: date, seed: int = 0) -> LongMarket:
        # the bundled market's poisoning, on a plain copy (its period label plays no part in it)
        p = FrozenMarket(self._raw, label=self.label, fingerprint=self._fingerprint).poisoned(cut, seed)
        out = LongMarket.__new__(LongMarket)
        out.period, out.membership, out.source = "long", self.membership, self.source
        out.delisted = dict(self.delisted)
        out._raw, out.label, out._fingerprint, out._adjusted = p._raw, f"poisoned after {cut}", None, {}
        return out

    @classmethod
    def from_folder(cls, folder: str | Path, check: bool = True) -> LongMarket:
        folder = Path(folder).expanduser()
        path = folder / MARKET_FILE
        if not path.is_file():
            raise FileNotFoundError(f"no {MARKET_FILE} in {folder}: build it with scripts/build_long_market.py")
        man_path = folder / MANIFEST_FILE
        man = json.loads(man_path.read_text(encoding="utf-8")) if man_path.is_file() else {}
        digest = sha256(path)
        want = man.get("files", {}).get(MARKET_FILE, {}).get("sha256")
        if check and want and want != digest:
            raise ValueError(f"{MARKET_FILE} does not match the SHA-256 in {MANIFEST_FILE}: the file changed after "
                             "it was built; rebuild it or pass check=False")
        frames = read_market_file(path)
        mem = Membership.read(folder / MEMBERSHIP_FILE)
        return cls(frames, mem, label=f"long market {folder.name}", fingerprint=digest, source=man)


def read_market_file(path: Path) -> dict[str, pd.DataFrame]:
    table = pd.read_csv(path, dtype={"date": str, "symbol": str})
    table["date"] = pd.to_datetime(table["date"])
    out: dict[str, pd.DataFrame] = {}
    for sym, g in table.groupby("symbol", sort=True):
        f = g.drop(columns="symbol").set_index("date").sort_index()
        f.index.name = "date"
        out[str(sym)] = f
    return out


def _pad_flat(f: pd.DataFrame, days: pd.DatetimeIndex) -> pd.DataFrame:
    """Carry the last close forward as flat bars over ``days`` (see the module docstring)."""
    if len(days) == 0:
        return f
    last = f.iloc[-1]
    vol = float(pd.to_numeric(f["volume"].iloc[-20:], errors="coerce").mean())
    pad = pd.DataFrame(index=days)
    for c in ("open", "high", "low", "close"):
        pad[c] = float(last["close"])
    pad["volume"] = vol if np.isfinite(vol) and vol > 0 else 1.0
    pad["adj"] = float(last.get("adj", 1.0))
    pad["dividend"], pad["split"] = 0.0, 0.0
    pad.index.name = "date"
    return pd.concat([f, pad[f.columns.intersection(pad.columns)]])
