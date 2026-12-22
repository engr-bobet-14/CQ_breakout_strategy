"""Aligned daily arrays of every coin, ticker segments and monthly membership.

`python -m validation.panel` builds the panel from the cache and prints its
quality report.
"""

from dataclasses import dataclass, fields

import numpy as np
import pandas as pd

from validation import settings, universe

PRICE_FIELDS = ("open", "high", "low", "close")
VOLUME_FIELDS = ("volume", "quote_volume")


@dataclass(frozen=True)
class Panel:
    """T dates x N coins. Arrays are NaN, and `member` False, outside a coin's life."""

    dates: pd.DatetimeIndex
    names: list[str]
    open: np.ndarray
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray
    volume: np.ndarray
    quote_volume: np.ndarray
    member: np.ndarray      # bool: in the universe on that day
    redenominations: tuple[tuple[str, pd.Timestamp, int], ...] = ()     # name, date, k


def _segments(frame: pd.DataFrame) -> list[pd.DataFrame]:
    """Cut a sorted frame wherever SEGMENT_GAP_DAYS or more days are missing."""
    if frame.empty:
        return []
    missing = (frame.index[1:] - frame.index[:-1]).days.to_numpy() - 1
    cuts = [0, *(np.flatnonzero(missing >= settings.SEGMENT_GAP_DAYS) + 1), len(frame)]
    return [frame.iloc[a:b] for a, b in zip(cuts[:-1], cuts[1:])]


def _back_adjust(segment: pd.DataFrame) -> tuple[pd.DataFrame, list[tuple[pd.Timestamp, int]]]:
    """Restate bars from before a redenomination in the later unit, like a stock split.

    A redenomination is a gap followed by an open 10^k times the last close.
    Returns the adjusted segment and the (date, k) of each event.
    """
    after_gap = np.flatnonzero((segment.index[1:] - segment.index[:-1]).days > 1) + 1
    ratio = segment["open"].to_numpy()[after_gap] / segment["close"].to_numpy()[after_gap - 1]
    power = np.rint(np.log10(ratio))
    found = (power != 0) & (np.abs(ratio / 10.0 ** power - 1) <= settings.REDENOMINATION_TOLERANCE)
    if not found.any():
        return segment, []
    segment, events = segment.copy(), []
    for row, k in zip(after_gap[found], power[found].astype(int)):
        earlier = segment.index[:row]
        segment.loc[earlier, list(PRICE_FIELDS)] *= 10.0 ** k
        segment.loc[earlier, "volume"] /= 10.0 ** k
        events.append((segment.index[row], int(k)))
    return segment, events


def _carry(segment: pd.DataFrame) -> pd.DataFrame:
    """Fill missing days with flat bars at the previous close and zero volume."""
    days = pd.date_range(segment.index[0], segment.index[-1], freq="D")
    filled = segment.reindex(days)
    gap = ~days.isin(segment.index)
    previous_close = segment["close"].reindex(days, method="ffill").to_numpy()
    for field in PRICE_FIELDS:
        filled.loc[gap, field] = previous_close[gap]
    filled.loc[gap, list(VOLUME_FIELDS)] = 0.0
    return filled


def _membership(dates: pd.DatetimeIndex, alive: np.ndarray, quote_volume: np.ndarray) -> np.ndarray:
    """Universe of each month, chosen from the days before its first."""
    member = np.zeros_like(alive)
    history = np.cumsum(alive, axis=0) - alive      # bars strictly before each day
    starts = np.flatnonzero(dates.day == 1)
    for start in starts:
        window = quote_volume[max(start - settings.UNIVERSE_LOOKBACK_DAYS, 0):start]
        if not len(window):
            continue
        median = np.median(np.nan_to_num(window), axis=0)
        eligible = np.flatnonzero(alive[start]
                                  & (history[start] >= settings.UNIVERSE_MIN_BARS)
                                  & (median >= settings.UNIVERSE_MIN_QUOTE_VOLUME))
        ranked = eligible[np.argsort(-median[eligible], kind="stable")]  # ties: column order
        end = start + dates[start].days_in_month
        member[start:end, ranked[:settings.UNIVERSE_SIZE]] = True
    return member & alive


def build_panel(frames: dict[str, pd.DataFrame], start, end) -> Panel:
    """Align per-symbol daily bars on every calendar day from `start` to `end`."""
    dates = pd.date_range(start, end, freq="D", tz="UTC", name="date")
    names, bars, redenominations = [], [], []
    for symbol in sorted(frames):
        frame = frames[symbol]
        if frame.index.has_duplicates:
            raise ValueError(f"{symbol}: duplicate dates")
        if (frame.index != frame.index.normalize()).any():
            raise ValueError(f"{symbol}: dates must be at midnight")
        frame = frame.sort_index()
        segments = _segments(frame[(frame.index >= dates[0]) & (frame.index <= dates[-1])])
        for number, segment in enumerate(segments, 1):
            name = f"{symbol}#{number}" if len(segments) > 1 else symbol
            segment, events = _back_adjust(segment)
            names.append(name)
            bars.append(_carry(segment))
            redenominations += [(name, date, k) for date, k in events]

    shape = (len(dates), len(names))
    arrays = {field: np.full(shape, np.nan) for field in PRICE_FIELDS + VOLUME_FIELDS}
    alive = np.zeros(shape, dtype=bool)
    for column, segment in enumerate(bars):
        first = (segment.index[0] - dates[0]).days
        rows = slice(first, first + len(segment))
        alive[rows, column] = True
        for field, array in arrays.items():
            array[rows, column] = segment[field].to_numpy()
    member = _membership(dates, alive, arrays["quote_volume"])
    return Panel(dates=dates, names=names, member=member,
                 redenominations=tuple(redenominations), **arrays)


def load_panel() -> Panel:
    """The panel of every eligible symbol in the cache, over the settings' data range."""
    frames = {}
    for symbol, files in universe.read_manifest().items():
        first_month = min(key[-len("YYYY-MM.zip"):-len(".zip")] for key in files)
        if universe.classify(symbol, first_month) == "eligible":
            frames[symbol] = pd.read_parquet(settings.KLINES_DIR / f"{symbol}.parquet")
    return build_panel(frames, settings.DATA_START, settings.DATA_END)


def qa_report(panel: Panel) -> pd.DataFrame:
    """One row per split, redenomination, carried bar, invalid bar and large overnight move.

    An overnight move (previous close to open) is large when the price more than
    doubles or halves. `value` is the number of missing days for a split, k for a
    redenomination by 10^k, the move for an overnight move, otherwise 0. A source bar with no
    trades, flat at the previous close, cannot be told from a carried one.
    """
    alive = np.isfinite(panel.close)
    previous_close = np.full_like(panel.close, np.nan)
    previous_close[1:] = panel.close[:-1]
    rows = []

    def add(kind, mask, values=None):
        for column, row in zip(*np.nonzero(mask.T)):
            value = 0.0 if values is None else values[row, column]
            rows.append((kind, panel.names[column], panel.dates[row], value))

    for column in range(1, len(panel.names)):
        symbol, mark, number = panel.names[column].partition("#")
        if mark and int(number) > 1:
            first = alive[:, column].argmax()
            last = np.flatnonzero(alive[:, column - 1])[-1]
            rows.append(("split", panel.names[column], panel.dates[first], float(first - last - 1)))

    rows += [("redenomination", name, date, float(k)) for name, date, k in panel.redenominations]

    flat = (panel.volume == 0) & (panel.quote_volume == 0)
    for field in PRICE_FIELDS:
        flat &= getattr(panel, field) == previous_close
    add("carried", flat)

    valid = ((panel.low <= panel.open) & (panel.open <= panel.high)
             & (panel.low <= panel.close) & (panel.close <= panel.high))
    add("invalid_bar", alive & ~valid)

    move = panel.open / previous_close - 1
    add("overnight_move", (move > 1.0) | (move < -0.5), move)
    return pd.DataFrame(rows, columns=["kind", "name", "date", "value"])


def main() -> None:
    panel = load_panel()
    report = qa_report(panel)
    arrays = [getattr(panel, f.name) for f in fields(panel) if f.name not in ("dates", "names", "redenominations")]
    print(f"shape: {len(panel.dates)} dates x {len(panel.names)} columns, "
          f"{sum(a.nbytes for a in arrays) / 1e6:.0f} MB")

    by_kind = {kind: rows for kind, rows in report.groupby("kind")}
    empty = report.iloc[:0]
    for kind in ("split", "redenomination", "carried", "invalid_bar", "overnight_move"):
        rows = by_kind.get(kind, empty)
        print(f"\n{kind}: {len(rows)}")
        if kind == "carried":
            continue
        for r in rows.itertuples(index=False):
            print(f"  {r.name} {r.date:%Y-%m-%d} {r.value:g}")

    counts = pd.Series(panel.member.sum(axis=1), index=panel.dates)
    monthly = counts[counts.index.day == 1]
    print("\nmembers on the first of each month, per year (min, max):")
    for year, group in monthly.groupby(monthly.index.year):
        print(f"  {year}: {group.min()}, {group.max()}")


if __name__ == "__main__":
    main()
