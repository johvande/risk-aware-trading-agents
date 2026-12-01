"""The test bench for the trend rule (fix 5 of the proposal "five fixes to look for real alpha in the trend rule").

It answers one question before any fix is tried: can a result be told from luck? It adds:

* ``market``: about twenty years of daily bars built on your machine (not shipped), with delisted stocks;
* ``universe``: a stock list re-formed each year from what was known then, the gate that keeps a rule inside it,
  and the equal-weight basket of the same list;
* ``runner``: design years 2005 to 2012, test years 2013 to 2025 without 2020 and 2022 (plus a "contaminated"
  13-year figure), six slot counts, frozen settings and a budget of 8 rules on the test years;
* ``skill``: alpha against the basket and SPY with Newey-West t-statistics, Holm, the verdicts and the power table;
* ``twins``: random-stock and random-date twins;
* ``worth``: the "worth trading" check with the Belgian stock exchange tax and capital gains tax.

See docs/testbench.md.
"""

from .market import LongMarket, Membership
from .runner import BASELINE, Bench, RuleSpec, run_rule, verdicts
from .skill import alpha, holm, power_table
from .worth import BelgianTax, worth_trading

__all__ = ["BASELINE", "BelgianTax", "Bench", "LongMarket", "Membership", "RuleSpec", "alpha", "holm", "power_table",
           "run_rule", "verdicts", "worth_trading"]
