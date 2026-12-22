"""Random-entry test: does the classic breakout signal beat entering similar coins on a random day?

Prices, exits, costs and the number of trades stay real; only the entries move.
The design, fixed before any result, is in
docs/superpowers/specs/2026-12-22-random-entry-test.md.

`python -m validation.random_entry` runs it and writes results/random_entry_test.json.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit

from config_loader import BREAKOUT_CONFIG
from validation import kernel, settings
from validation.kernel import REASONS, SEGMENT_END, Prepared, prepare, simulate
from validation.mcpt import quasi_p
from validation.metrics import profit_factor
from validation.panel import Panel, load_panel

RESULT = Path(__file__).resolve().parents[1] / "results" / "random_entry_test.json"
# The configured rules, not the best of the grid
CANDIDATE = settings.Candidate(frozenset({"breakout"}), BREAKOUT_CONFIG["prior_surge_min_pct"],
                               BREAKOUT_CONFIG["consolidation_min_days"], BREAKOUT_CONFIG["rvol_threshold"])
VOLATILITY_GROUPS = 3
FALLBACKS = ("similar", "any_volatility", "any_member")
STREAM = 2                  # separates these draws from the permutations and the selection seeds
MAX_TRIES = 1000
AFTER_DAYS = 30             # window of the "after" draws, the signal day included
# Name, fill, matched, days. The first decides. The last two were added after its result:
# a month with breakouts is known to have risen, which helps random entries made before them.
VERSIONS = (("matched", "close", True, "month"), ("matched_next_open", "next_open", True, "month"),
            ("loose", "close", False, "month"),
            ("after_the_signal", "close", True, "after"), ("same_day", "close", True, "same_day"))
LABELS = {"matched": "Similar coin, same month (decides)",
          "matched_next_open": "The same, filled at the next open",
          "loose": "Any coin, same month",
          "after_the_signal": "Similar coin, within 30 days from the signal (added after the result)",
          "same_day": "Similar coin, same day (added after the result)"}
ENTRY = np.dtype([("asset", np.int64), ("signal", np.int64), ("exit", np.int64)])


@njit(cache=True, nogil=True)
def _exits(asset, signal, last, low, close, stop, exit_ema, next_open):
    """Last bar and reason of a trade entered on each signal bar, by the kernel's exit rules."""
    end, reason = np.empty(len(asset), np.int64), np.empty(len(asset), np.int64)
    for i in range(len(asset)):
        j, s = asset[i], signal[i]
        end[i], reason[i] = last[j], SEGMENT_END
        for t in range(s + 1, last[j] + 1):
            stopped = low[j, t] <= stop[j, s]
            if stopped or close[j, t] < exit_ema[j, t]:
                if t + next_open <= last[j]:
                    end[i], reason[i] = t + next_open, 0 if stopped else 1
                break
    return end, reason


def exits(prepared: Prepared, asset: np.ndarray, signal: np.ndarray, fill: str) -> tuple[np.ndarray, np.ndarray]:
    p = prepared
    return _exits(np.ascontiguousarray(asset), np.ascontiguousarray(signal), p.last, p.low, p.close, p.stop,
                  p.exit_ema, int(fill == "next_open"))


def _account(prepared: Prepared, asset, signal, fill):
    """Daily net simple returns, and each trade's own net return before weighting."""
    p, next_open = prepared, int(fill == "next_open")
    asset, signal = np.ascontiguousarray(asset), np.ascontiguousarray(signal)
    end, reason = exits(p, asset, signal, fill)
    rate, delist_rate = settings.TAKER_FEE + settings.SLIPPAGE, settings.TAKER_FEE + settings.DELIST_SLIPPAGE
    start = signal + next_open
    _, _, trade_days, offsets = kernel._account(asset, start, end, reason, p.last, p.open, p.close, next_open,
                                                settings.MIN_SLOTS, rate, delist_rate)
    daily = kernel._sum_trades(trade_days, offsets, start, np.ones(len(asset), dtype=np.bool_), p.close.shape[1])

    forced = reason == SEGMENT_END
    bought = p.open[asset, start] if next_open else p.close[asset, signal]
    sold = np.where(forced | (not next_open), p.close[asset, end], p.open[asset, end])
    delisted = forced & (p.last[asset] < p.close.shape[1] - 1)
    return daily, sold / bought - 1 - rate - np.where(delisted, delist_rate, rate)


def net_returns(prepared: Prepared, asset: np.ndarray, signal: np.ndarray, fill: str) -> np.ndarray:
    """Daily net log returns of the portfolio that enters on these signal bars."""
    return np.log1p(_account(prepared, asset, signal, fill)[0])


class RandomEntry:
    """The real trades from bar `start` on, and random draws that imitate them."""

    def __init__(self, panel: Panel, trades: np.ndarray, start: int, fill: str = "close", matched: bool = True,
                 days: str = "month"):
        """`days` a signal day may move to: its "month", the 30 days from it on ("after"), or only the "same_day"."""
        if days not in ("month", "after", "same_day"):
            raise ValueError(f"unknown days {days!r}")
        self.prepared = p = prepare(panel)
        self.start, self.fill, self.days = start, fill, days
        self.lead = int(fill == "next_open")
        kept = trades[trades["t0"] - self.lead >= start]
        self.real = self._entries(kept["asset"], kept["t0"] - self.lead)

        bars = np.arange(len(panel.dates))
        self.month = np.asarray(panel.dates.year * 12 + panel.dates.month)
        usable = p.member & np.isfinite(p.stop) & (bars >= start) & (bars < p.last[:, None])
        similar = (usable & (p.close > p.exit_ema) & (p.prior_surge >= CANDIDATE.surge_min)
                   & (p.prior_surge <= BREAKOUT_CONFIG["prior_surge_max_pct"]))
        volatility = (p.close - p.stop) / p.close       # a fixed multiple of ATR / close

        self.group = np.zeros(p.close.shape, dtype=np.int64)    # 1 to 3 for a similar coin, else 0
        self.real_group = np.ones(len(self.real), dtype=np.int64)
        for month in np.unique(self.month[start:]):
            in_month = np.flatnonzero(self.month == month)
            pool = similar[:, in_month]
            if not pool.any():
                continue
            cuts = np.quantile(volatility[:, in_month][pool], np.arange(1, VOLATILITY_GROUPS) / VOLATILITY_GROUPS)
            self.group[:, in_month] = np.where(pool, np.searchsorted(cuts, volatility[:, in_month]) + 1, 0)
            mine = self.month[self.real["signal"]] == month
            self.real_group[mine] = 1 + np.searchsorted(
                cuts, volatility[self.real["asset"][mine], self.real["signal"][mine]])

        self._masks = {**{g: self.group == g for g in range(1, VOLATILITY_GROUPS + 1)},
                       "any_volatility": similar, "any_member": usable}
        self._coins = {}
        asset, bar = np.nonzero(usable)
        self._exit = np.zeros(p.close.shape, dtype=np.int64)
        self._exit[asset, bar] = self._entries(asset, bar)["exit"]
        self.fallback = np.zeros(len(self.real), dtype=np.int64)    # index into FALLBACKS
        self._clusters = [self._cluster(day, matched) for day in np.unique(self.real["signal"])]

    def _entries(self, asset, signal) -> np.ndarray:
        """Entries with the bar whose close ends them, from which the coin may be bought again."""
        end, reason = exits(self.prepared, asset, signal, self.fill)
        entries = np.empty(len(asset), dtype=ENTRY)
        entries["asset"], entries["signal"] = asset, signal
        entries["exit"] = np.where(reason == SEGMENT_END, end, end - self.lead)
        return entries

    def _cluster(self, day: int, matched: bool):
        """Trades of one signal day, by pool, and the allowed days that can host them all."""
        rows = np.flatnonzero(self.real["signal"] == day)
        if self.days == "month":
            days = np.flatnonzero(self.month == self.month[day])
        else:
            days = np.arange(day, min(day + (AFTER_DAYS if self.days == "after" else 1), len(self.month)))
        by_group = [(int(g), rows[self.real_group[rows] == g]) for g in np.unique(self.real_group[rows])]
        levels = [by_group, [("any_volatility", rows)], [("any_member", rows)]]
        for level in range(0 if matched else 2, len(levels)):
            enough = [self._masks[pool][:, days].sum(axis=0) >= len(members) for pool, members in levels[level]]
            hosts = days[np.all(enough, axis=0)]
            if len(hosts):
                self.fallback[rows] = level
                return hosts, levels[level]
        raise ValueError(f"no allowed day can host the {len(rows)} trades of bar {day}")

    def _pool(self, pool, day: int) -> np.ndarray:
        if (pool, day) not in self._coins:
            self._coins[pool, day] = np.flatnonzero(self._masks[pool][:, day])
        return self._coins[pool, day]

    def draw(self, rng: np.random.Generator) -> np.ndarray:
        """One random version of the real trades, row by row."""
        drawn = np.empty(len(self.real), dtype=ENTRY)
        held: dict[int, list[tuple[int, int]]] = {}
        for hosts, pools in self._clusters:
            for _ in range(MAX_TRIES):
                day = int(hosts[rng.integers(len(hosts))])
                picks = [(rows, rng.choice(self._pool(pool, day), len(rows), replace=False)) for pool, rows in pools]
                coins = [int(j) for _, chosen in picks for j in chosen]
                if not any(day < exit_ and signal < self._exit[j, day]
                           for j in coins for signal, exit_ in held.get(j, ())):
                    break
            else:
                raise RuntimeError(f"no free coins for the trades drawn on bar {day}")
            for rows, chosen in picks:
                drawn["asset"][rows], drawn["signal"][rows] = chosen, day
                drawn["exit"][rows] = self._exit[chosen, day]
            for j in coins:
                held.setdefault(j, []).append((day, int(self._exit[j, day])))
        return drawn

    def _score(self, entries: np.ndarray) -> tuple[float, float]:
        daily, trades = _account(self.prepared, entries["asset"], entries["signal"], self.fill)
        return profit_factor(np.log1p(daily)[self.start:]), float(trades.mean())

    def run(self, n: int) -> dict:
        """Real score, `n` random scores and the p-value."""
        real, real_trade = self._score(self.real)
        scores = [self._score(self.draw(np.random.default_rng([settings.SEED, i, STREAM])))
                  for i in range(1, n + 1)]
        random = [score for score, _ in scores]
        return {"fill": self.fill, "real": float(real), "p": float(quasi_p(real, np.array(random))),
                "random_median": float(np.median(random)),
                "needed": float(np.quantile(random, 0.99, method="higher")),
                "real_mean_trade": real_trade, "random_mean_trade": float(np.mean([mean for _, mean in scores])),
                "trades": len(self.real), "signal_days": len(self._clusters),
                "fallbacks": {name: int(np.sum(self.fallback == k)) for k, name in enumerate(FALLBACKS)},
                "random": [float(score) for score in random]}


def run_all(panel: Panel, n: int = settings.N_PERMUTATIONS) -> dict[str, dict]:
    """Run every version and write the results file."""
    start = panel.dates.get_loc(settings.EVAL_START)
    results = {}
    for name, fill, matched, days in VERSIONS:
        trades = simulate(panel, CANDIDATE, fill=fill).trades
        results[name] = RandomEntry(panel, trades, start, fill, matched, days).run(n)
    RESULT.write_text(json.dumps(results, allow_nan=False) + "\n", encoding="utf-8")
    return results


def table(results: dict[str, dict]) -> pd.DataFrame:
    """One row per version, formatted for display."""
    rows = [{"Random entries": LABELS[name], "Real net PF": f"{r['real']:.3f}",
             "Median random net PF": f"{r['random_median']:.3f}", "p-value": f"{r['p']:.3f}",
             "Real average trade": f"{r['real_mean_trade']:+.1%}",
             "Random average trade": f"{r['random_mean_trade']:+.1%}"} for name, r in results.items()]
    return pd.DataFrame(rows)


if __name__ == "__main__":
    print(table(run_all(load_panel())).to_string(index=False))
