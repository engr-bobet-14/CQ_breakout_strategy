"""Compiled backtest of one candidate on a panel, trade for trade the repo engine.

Signals are those of `strategies/breakout.py`; exits are the engine's stop and
EMA20 exits with the time, scale-out and EMA10 exits switched off. Every value
on day d comes from data up to day d.

A signal needs `member` on its own bar; losing membership does not close a
position. Unlike the strategy, the kernel does not refuse coins with fewer than
100 bars, because that would use the coin's future length: membership already
requires 100 earlier bars.

Timing by fill mode, for a signal on bar s and an exit condition on bar e:

               t0      t1      held over days   weight change to reach day d's weights
  close        s       e       t0+1 .. t1       at the close of d-1, charged on d-1
  next_open    s+1     e+1     t0 .. t1         at the open of d, charged on d

A position still open on its coin's last bar, or whose next-open exit would fall
after it, leaves at that bar's close with reason `segment_end`.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from numba import njit

from config_loader import (BREAKOUT_CONFIG, MOMENTUM_CONTINUATION_CONFIG,
                           TREND_PULLBACK_CONFIG, VOLUME_SURGE_CONFIG)
from validation import settings
from validation.panel import Panel

REASONS = np.array(["stop_loss", "ema_20_exit", "segment_end"])
STOP_LOSS, EMA_EXIT, SEGMENT_END = range(3)
TRADE_DTYPE = np.dtype([("asset", np.int64), ("t0", np.int64), ("t1", np.int64),
                        ("reason", REASONS.dtype)])


@dataclass(frozen=True)
class Prepared:
    """What all candidates share. Arrays are coins x dates, so a coin's bars are contiguous."""

    panel: Panel
    first: np.ndarray           # each coin's first bar, and its last; last < first if it has none
    last: np.ndarray
    open: np.ndarray
    low: np.ndarray
    close: np.ndarray
    member: np.ndarray
    stop: np.ndarray            # stop of a position whose signal is on this bar
    exit_ema: np.ndarray
    rvol: np.ndarray
    prior_surge: np.ndarray
    consolidation_days: np.ndarray
    classic: np.ndarray         # classic breakout, before the candidate's three thresholds
    pullback: np.ndarray        # trend pullback, before the candidate's RVOL
    volume_surge: np.ndarray    # complete signals
    momentum: np.ndarray


@dataclass(frozen=True)
class Sim:
    """Trades sorted by coin, then date, and daily portfolio log returns."""

    trades: np.ndarray          # asset, t0, t1, reason
    gross: np.ndarray
    net: np.ndarray
    n_open: np.ndarray          # positions held over each day
    trade_days: np.ndarray      # each trade's net simple return on days t0..t1, end to end
    offsets: np.ndarray         # where each trade starts in trade_days
    cost_rate: float            # ordinary fee plus slippage per side


@njit(cache=True, nogil=True)
def _run_lengths(flag):
    """Length of the run of true values ending on each bar."""
    out = np.zeros(flag.shape, dtype=np.int64)
    for j in range(flag.shape[0]):
        run = 0
        for t in range(flag.shape[1]):
            run = run + 1 if flag[j, t] else 0
            out[j, t] = run
    return out


def _lifetimes(panel: Panel) -> tuple[np.ndarray, np.ndarray]:
    alive = np.isfinite(panel.open) & np.isfinite(panel.high) & np.isfinite(panel.low)
    alive &= np.isfinite(panel.close) & np.isfinite(panel.volume)
    first = alive.argmax(axis=0)
    last = len(alive) - 1 - alive[::-1].argmax(axis=0)
    last[~alive.any(axis=0)] = -1
    broken = alive.sum(axis=0) != np.where(last >= 0, last - first + 1, 0)
    if broken.any():
        raise ValueError(f"missing bars inside the life of {[panel.names[j] for j in np.flatnonzero(broken)]}")
    return first, last


def prepare(panel: Panel) -> Prepared:
    """Indicators and the signal parts that no candidate changes.

    pandas computes them, with the strategy's own formulas, so that they equal the
    engine's to the last bit. NaNs before a coin lists leave its values unchanged.
    Windows and factors written as numbers are hard-coded in the strategy too.
    """
    first, last = _lifetimes(panel)
    open_, high, low, close, volume = (
        pd.DataFrame(getattr(panel, field)) for field in ("open", "high", "low", "close", "volume"))
    cfg = BREAKOUT_CONFIG

    def ema(span):
        return close.ewm(span=span, adjust=False).mean()

    ema_mid, ema_slow = ema(cfg["ema_mid"]), ema(cfg["ema_slow"])
    exit_ema = ema_mid if cfg["ema_mid"] == settings.EXIT_EMA_PERIOD else ema(settings.EXIT_EMA_PERIOD)

    previous_close = close.shift(1)
    day_range = high - low
    true_range = np.fmax(day_range, np.fmax((high - previous_close).abs(), (low - previous_close).abs()))
    atr = true_range.rolling(settings.ATR_PERIOD).mean()
    rvol = volume / volume.rolling(cfg["volume_avg_period"]).mean()

    surge_base = close.shift(cfg["prior_surge_lookback_days"])
    prior_surge = (close - surge_base) / surge_base
    tight_atr = atr < atr.rolling(20).mean() * 0.8
    classic = (close > high.rolling(20).max().shift(1)) & (prior_surge <= cfg["prior_surge_max_pct"])
    if cfg["ema_fan_required"]:
        classic &= (ema(cfg["ema_fast"]) > ema_mid) & (ema_mid > ema_slow)

    pullback = ((low <= ema_mid) & (close > close * (1 - TREND_PULLBACK_CONFIG["max_pullback_pct"]))
                & (close > ema_slow) & (close > open_))

    volume_surge = ((rvol > VOLUME_SURGE_CONFIG["rvol_threshold"])
                    & (close / close.shift(5) - 1 > VOLUME_SURGE_CONFIG["min_momentum_pct"])
                    & (close > ema_mid) & (close > open_))

    momentum = ((close / close.shift(10) - 1 > MOMENTUM_CONTINUATION_CONFIG["min_trend_pct"])
                & (day_range / close < day_range.rolling(20).mean() / close * 0.5)
                & (close > high.rolling(5).max().shift(1))
                & (rvol > 1.0)      # the strategy ignores its config value
                & (close > ema_slow))

    def by_coin(values):
        return np.ascontiguousarray(np.asarray(values).T)

    return Prepared(
        panel=panel, first=first, last=last,
        open=by_coin(open_), low=by_coin(low), close=by_coin(close), member=by_coin(panel.member),
        stop=by_coin(close - atr * settings.STOP_ATR_MULTIPLIER), exit_ema=by_coin(exit_ema),
        rvol=by_coin(rvol), prior_surge=by_coin(prior_surge),
        consolidation_days=_run_lengths(by_coin(tight_atr)),
        classic=by_coin(classic), pullback=by_coin(pullback),
        volume_surge=by_coin(volume_surge), momentum=by_coin(momentum))


@njit(cache=True, nogil=True)
def _signals(member, rvol, prior_surge, consolidation_days, classic, pullback, volume_surge, momentum,
             use_classic, use_pullback, use_volume_surge, use_momentum, surge_min, consol_days, rvol_min):
    out = np.zeros(member.shape, dtype=np.bool_)
    for j in range(member.shape[0]):
        for t in range(member.shape[1]):
            if member[j, t]:
                out[j, t] = (
                    (use_classic and classic[j, t] and prior_surge[j, t] >= surge_min
                     and consolidation_days[j, t] >= consol_days and rvol[j, t] > rvol_min)
                    or (use_pullback and pullback[j, t] and rvol[j, t] > rvol_min)
                    or (use_volume_surge and volume_surge[j, t])
                    or (use_momentum and momentum[j, t]))
    return out


@njit(cache=True, nogil=True)
def _find_trades(signal, first, last, low, close, stop, exit_ema, next_open):
    """Asset, entry bar, exit bar and reason of every trade. Exits come before entries."""
    asset = np.empty(signal.size, dtype=np.int64)
    t0, t1, reason = np.empty_like(asset), np.empty_like(asset), np.empty_like(asset)
    n = 0
    for j in range(signal.shape[0]):
        end = last[j]
        entry = -1                      # signal bar of the open position
        for t in range(first[j], end + 1):
            if entry >= 0:
                why = -1
                if low[j, t] <= stop[j, entry]:
                    why = STOP_LOSS
                elif close[j, t] < exit_ema[j, t]:
                    why = EMA_EXIT
                if why >= 0:
                    asset[n], t0[n], t1[n], reason[n] = j, entry + next_open, t + next_open, why
                    if t1[n] > end:     # no next bar to fill on
                        t1[n], reason[n] = end, SEGMENT_END
                    n += 1
                    entry = -1
            if entry < 0 and signal[j, t] and t + next_open <= end:
                entry = t
        if entry >= 0:
            asset[n], t0[n], t1[n], reason[n] = j, entry + next_open, end, SEGMENT_END
            n += 1
    return asset[:n].copy(), t0[:n].copy(), t1[:n].copy(), reason[:n].copy()


@njit(cache=True, nogil=True)
def _account(asset, t0, t1, reason, last, open_, close, next_open, min_slots, rate, delist_rate):
    """Positions held, gross simple returns and each trade's net simple returns."""
    n_days = close.shape[1]
    lead = 0 if next_open else 1        # first held day is t0 + lead
    n_open = np.zeros(n_days + 1, dtype=np.int64)
    offsets = np.zeros(len(asset) + 1, dtype=np.int64)
    for i in range(len(asset)):
        offsets[i + 1] = offsets[i] + t1[i] - t0[i] + 1
        n_open[t0[i] + lead] += 1
        n_open[t1[i] + 1] -= 1
    n_open = np.cumsum(n_open)[:n_days]
    weight = 1.0 / np.maximum(n_open, min_slots)

    gross = np.zeros(n_days)
    trade_days = np.zeros(offsets[-1])
    for i in range(len(asset)):
        j, start, end = asset[i], t0[i] + lead, t1[i]
        if start > end:                 # bought at the coin's last close: never held
            continue
        day0 = offsets[i] - t0[i]       # trade_days[day0 + d] is day d
        forced = reason[i] == SEGMENT_END
        for d in range(start, end + 1):
            bought = open_[j, d] if next_open and d == start else close[j, d - 1]
            sold = open_[j, d] if next_open and d == end and not forced else close[j, d]
            earned = weight[d] * (sold / bought - 1.0)
            gross[d] += earned
            trade_days[day0 + d] += earned
            if d > start:               # rebalanced from yesterday's weight
                trade_days[day0 + d - lead] -= rate * abs(weight[d] - weight[d - 1])
        trade_days[offsets[i]] -= rate * weight[start]
        exit_rate = delist_rate if forced and last[j] < n_days - 1 else rate
        trade_days[day0 + end] -= exit_rate * weight[end]
    return n_open, gross, trade_days, offsets


@njit(cache=True, nogil=True)
def _sum_trades(trade_days, offsets, t0, keep, n_days):
    """Daily simple return of the kept trades."""
    out = np.zeros(n_days)
    for i in range(len(t0)):
        if keep[i]:
            for k in range(offsets[i], offsets[i + 1]):
                out[t0[i] + k - offsets[i]] += trade_days[k]
    return out


def simulate(panel: Panel, cand: settings.Candidate, fill: str = "close",
             slippage: float = settings.SLIPPAGE, prepared: Prepared | None = None) -> Sim:
    """Backtest one candidate. Pass `prepare(panel)` to share it between candidates.

    A position's weight over a day is 1 / max(positions held over it, MIN_SLOTS),
    ignoring price drift. Each trade pays for its own weight changes, so an exit
    and a new entry in one coin at the same price are two orders, as in the engine.
    """
    if fill not in settings.FILL_MODES:
        raise ValueError(f"unknown fill mode {fill!r}")
    if not cand.setups <= settings.ALL_SETUPS:
        raise ValueError(f"unknown setups {sorted(cand.setups - settings.ALL_SETUPS)}")
    if prepared is None:
        prepared = prepare(panel)
    elif prepared.panel is not panel:
        raise ValueError("prepared belongs to another panel")
    p, next_open = prepared, int(fill == "next_open")
    cost_rate = settings.TAKER_FEE + slippage

    signal = _signals(p.member, p.rvol, p.prior_surge, p.consolidation_days,
                      p.classic, p.pullback, p.volume_surge, p.momentum,
                      "breakout" in cand.setups, "trend_pullback" in cand.setups,
                      "volume_surge" in cand.setups, "momentum_continuation" in cand.setups,
                      cand.surge_min, cand.consol_days, cand.rvol)
    asset, t0, t1, reason = _find_trades(signal, p.first, p.last, p.low, p.close,
                                         p.stop, p.exit_ema, next_open)
    n_open, gross, trade_days, offsets = _account(
        asset, t0, t1, reason, p.last, p.open, p.close, next_open, settings.MIN_SLOTS,
        cost_rate, settings.TAKER_FEE + settings.DELIST_SLIPPAGE)

    trades = np.empty(len(asset), dtype=TRADE_DTYPE)
    trades["asset"], trades["t0"], trades["t1"], trades["reason"] = asset, t0, t1, REASONS[reason]
    net = _sum_trades(trade_days, offsets, t0, np.ones(len(asset), dtype=np.bool_), len(gross))
    return Sim(trades=trades, gross=np.log1p(gross), net=np.log1p(net), n_open=n_open,
               trade_days=trade_days, offsets=offsets, cost_rate=cost_rate)


def clear_of(sim: Sim, windows: list[tuple[int, int]]) -> np.ndarray:
    """Which trades have a [t0, t1] that touches no window (ends inclusive)."""
    t0, t1 = sim.trades["t0"], sim.trades["t1"]
    keep = np.ones(len(t0), dtype=np.bool_)
    for start, end in windows:
        keep &= (t1 < start) | (t0 > end)
    return keep


def net_excluding(sim: Sim, panel: Panel, windows: list[tuple[int, int]]) -> np.ndarray:
    """Net log returns without the trades whose [t0, t1] touches a window (ends inclusive).

    The other trades keep their weights and costs. They are summed afresh rather than
    subtracting the dropped ones, so days with no trade left are exactly zero.
    """
    t0 = np.ascontiguousarray(sim.trades["t0"])
    return np.log1p(_sum_trades(sim.trade_days, sim.offsets, t0, clear_of(sim, windows), len(panel.dates)))
