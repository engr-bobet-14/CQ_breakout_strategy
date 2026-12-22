"""Synchronised bar permutation of a whole panel, for the Monte Carlo tests.

The method is that of neurotrader888/mcpt's `get_permutation`: each bar's high,
low and close relative to its open (with its volumes) are shuffled together, and
the move from the previous close to the open is shuffled independently. Coins
with different lives share no common index, so bars are shuffled within each
calendar year, in one order for all coins. A coin alive for part of a year uses
that order filtered to its own bars, so coins alive all year stay in step. Each
coin's close on its last bar stays the real one, as does its close at each year
end unless the year grouping is turned off.

An order is a length-T integer array whose entry i is the source row of row i.
A coin's anchor is bar `start`, or its first bar if that is later. It and all
bars before it are copied unchanged.
"""

from dataclasses import replace

import numpy as np
import pandas as pd
from numba import njit

from validation.panel import Panel


def draw_orders(dates: pd.DatetimeIndex, start: int, rng: np.random.Generator,
                by_year: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """The intrabar and gap orders: independent shuffles of the rows after `start`.

    Rows stay within their calendar year unless `by_year` is False.
    """
    rows = np.arange(start + 1, len(dates))
    if by_year:
        years = dates.year.to_numpy()[rows]
        groups = np.split(rows, np.flatnonzero(np.diff(years)) + 1)
    else:
        groups = [rows]

    def draw():
        order = np.arange(len(dates))
        for group in groups:
            order[group] = rng.permutation(group)
        return order

    return draw(), draw()


def apply_orders(panel: Panel, intrabar: np.ndarray, gap: np.ndarray, start: int) -> Panel:
    """A new panel with each coin's bars after its anchor rebuilt in the given orders."""
    open_, high, low, close, source = _rebuild(panel.open, panel.high, panel.low, panel.close,
                                               intrabar, gap, start)
    return replace(panel, open=open_, high=high, low=low, close=close,
                   volume=np.take_along_axis(panel.volume, source, axis=0),
                   quote_volume=np.take_along_axis(panel.quote_volume, source, axis=0))


@njit(cache=True, nogil=True)
def _rebuild(open_, high, low, close, intrabar, gap, start):
    """New prices, and the row each bar's intrabar moves and volumes come from.

    Loops run over dates, then coins, which is the arrays' memory order.
    """
    n_dates, n_coins = close.shape
    first = np.full(n_coins, n_dates)
    last = np.full(n_coins, -1)
    source = np.empty((n_dates, n_coins), dtype=np.int64)
    for t in range(n_dates):
        for j in range(n_coins):
            source[t, j] = t
            if np.isfinite(close[t, j]):
                first[j] = min(first[j], t)
                last[j] = t
    anchor = np.maximum(first, start)

    # The shared orders, keeping only the entries that are each coin's movable bars.
    # With orders that stay within years, this filters year by year, as rows ascend.
    gap_source = np.empty((n_dates, n_coins), dtype=np.int64)
    row_i, row_g = anchor + 1, anchor + 1
    for t in range(n_dates):
        for j in range(n_coins):
            if anchor[j] < intrabar[t] <= last[j]:
                source[row_i[j], j] = intrabar[t]
                row_i[j] += 1
            if anchor[j] < gap[t] <= last[j]:
                gap_source[row_g[j], j] = gap[t]
                row_g[j] += 1

    new_open, new_high, new_low, new_close = open_.copy(), high.copy(), low.copy(), close.copy()
    previous = np.empty(n_coins)        # log close of the bar before, once past the anchor
    for t in range(n_dates):
        for j in range(n_coins):
            if t == anchor[j] and t < last[j]:
                previous[j] = np.log(close[t, j])
            elif anchor[j] < t <= last[j]:
                g, i = gap_source[t, j], source[t, j]
                log_open = previous[j] + np.log(open_[g, j] / close[g - 1, j])
                base = np.log(open_[i, j])
                previous[j] = log_open + (np.log(close[i, j]) - base)
                new_open[t, j] = np.exp(log_open)
                new_high[t, j] = np.exp(log_open + (np.log(high[i, j]) - base))
                new_low[t, j] = np.exp(log_open + (np.log(low[i, j]) - base))
                new_close[t, j] = np.exp(previous[j])
    return new_open, new_high, new_low, new_close, source
