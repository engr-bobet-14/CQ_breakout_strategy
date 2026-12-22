from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from conftest import panel_of
from reference_bar_permute import get_permutation

from validation.permute import apply_orders, draw_orders

ARRAYS = ("open", "high", "low", "close", "volume", "quote_volume")
TOL = 1e-9


def around_the_clock(close, volume, seed):
    """Bars of a market that never shuts: each opens close to the previous close."""
    noise = 0.001 * np.random.default_rng(seed).standard_normal(len(close))
    open_ = close.shift(fill_value=close.iloc[0]) * np.exp(noise)
    return pd.DataFrame({"open": open_, "high": np.maximum(open_, close) * 1.005,
                         "low": np.minimum(open_, close) * 0.995, "close": close,
                         "volume": volume})


@pytest.fixture
def two_full(synth):
    """Two correlated coins, alive on every day of 2024 and part of 2025."""
    a, other = synth(0), synth(1)
    own = np.exp(np.cumsum(0.008 * np.random.default_rng(1).standard_normal(len(a))))
    return panel_of(around_the_clock(a["close"], a["volume"], 2),
                    around_the_clock(a["close"] * own, other["volume"], 3))


@pytest.fixture
def mixed(synth, two_full):
    """two_full plus a coin that lists and delists mid-year."""
    return panel_of(*to_frames(two_full), synth(2).iloc[100:250])


def to_frames(panel):
    return [pd.DataFrame({f: getattr(panel, f)[:, j] for f in ARRAYS[:5]}, index=panel.dates)
            for j in range(len(panel.names))]


def permuted(panel, seed, start=0, by_year=True):
    rng = np.random.default_rng(seed)
    intrabar, gap = draw_orders(panel.dates, start, rng, by_year=by_year)
    return apply_orders(panel, intrabar, gap, start)


def intrabar_moves(panel, j):
    """(high, low, close relative to open in logs, volume, quote volume) per bar."""
    log_open = np.log(panel.open[:, j])
    return np.column_stack([np.log(panel.high[:, j]) - log_open,
                            np.log(panel.low[:, j]) - log_open,
                            np.log(panel.close[:, j]) - log_open,
                            panel.volume[:, j], panel.quote_volume[:, j]])


def gap_moves(panel, j):
    return np.log(panel.open[1:, j]) - np.log(panel.close[:-1, j])


def sorted_rows(a):
    return a[np.lexsort(np.round(a, 9).T)]


# --- reference and the brief's properties ----------------------------------

def test_matches_reference(two_full):
    n = len(two_full.dates); np.random.seed(7)
    intrabar = np.r_[0, np.random.permutation(n - 1) + 1]
    gap = np.r_[0, np.random.permutation(n - 1) + 1]
    ours = apply_orders(two_full, intrabar, gap, 0)
    ref = get_permutation(to_frames(two_full), seed=7)
    for j in range(2):
        for field in ("open", "high", "low", "close"):
            np.testing.assert_allclose(getattr(ours, field)[:, j], ref[j][field], rtol=TOL)


def test_anchors_and_life_preserved(mixed):
    q = permuted(mixed, 1)
    np.testing.assert_array_equal(np.isfinite(q.close), np.isfinite(mixed.close))
    for j in range(3):
        i = np.flatnonzero(np.isfinite(mixed.close[:, j]))[[0, -1]]
        np.testing.assert_allclose(q.close[i, j], mixed.close[i, j], rtol=TOL)
    assert (q.high >= np.fmax(q.open, q.close) * (1 - 1e-12))[np.isfinite(q.close)].all()


def test_correlation_preserved(two_full):
    c = lambda p: np.corrcoef(np.diff(np.log(p.close), axis=0).T)[0, 1]
    assert abs(c(permuted(two_full, 2)) - c(two_full)) < 0.02


def test_pre_anchor_untouched_post_anchor_changed(mixed):
    q = permuted(mixed, 3, start=300)
    np.testing.assert_array_equal(q.close[:301], mixed.close[:301])
    assert not np.allclose(q.close[301:, 0], mixed.close[301:, 0])


# --- orders ----------------------------------------------------------------

@pytest.mark.parametrize("start", [0, 300, 400])
def test_orders_shuffle_within_each_year_after_start(two_full, start):
    dates = two_full.dates
    n = len(dates)
    intrabar, gap = draw_orders(dates, start, np.random.default_rng(0))
    for order in (intrabar, gap):
        np.testing.assert_array_equal(np.sort(order), np.arange(n))
        np.testing.assert_array_equal(order[:start + 1], np.arange(start + 1))
        np.testing.assert_array_equal(dates.year[order], dates.year)
        assert (order[start + 1:] != np.arange(start + 1, n)).any()
    assert (intrabar != gap).any()


def test_orders_without_year_groups_cross_years(two_full):
    dates = two_full.dates
    intrabar, gap = draw_orders(dates, 10, np.random.default_rng(0), by_year=False)
    for order in (intrabar, gap):
        np.testing.assert_array_equal(np.sort(order), np.arange(len(dates)))
        np.testing.assert_array_equal(order[:11], np.arange(11))
        assert (dates.year[order] != dates.year).any()


def test_same_seed_same_result(mixed):
    a, b, other = permuted(mixed, 5), permuted(mixed, 5), permuted(mixed, 6)
    for field in ARRAYS:
        np.testing.assert_array_equal(getattr(a, field), getattr(b, field))
    assert not np.allclose(a.close[:, 0], other.close[:, 0])


# --- what a permutation keeps ----------------------------------------------

def test_year_end_closes_preserved(mixed):
    q = permuted(mixed, 4)
    ends = np.flatnonzero((mixed.dates.month == 12) & (mixed.dates.day == 31))
    ends = np.r_[ends, len(mixed.dates) - 1]
    assert len(ends) == 2
    np.testing.assert_allclose(q.close[ends], mixed.close[ends], rtol=TOL)


def test_moves_are_reordered_within_their_year(two_full):
    q = permuted(two_full, 8)
    for year in (2024, 2025):
        rows = two_full.dates.year == year
        for j in range(2):
            real = intrabar_moves(two_full, j)[rows]
            fake = intrabar_moves(q, j)[rows]
            assert not np.allclose(fake, real)
            # whole rows match, so volume travels with its intrabar bar
            np.testing.assert_allclose(sorted_rows(fake), sorted_rows(real), rtol=TOL, atol=1e-12)
            np.testing.assert_allclose(np.sort(gap_moves(q, j)[rows[1:]]),
                                       np.sort(gap_moves(two_full, j)[rows[1:]]), atol=1e-12)


def test_full_life_coins_share_one_order(two_full):
    intrabar, gap = draw_orders(two_full.dates, 0, np.random.default_rng(9))
    q = apply_orders(two_full, intrabar, gap, 0)
    for j in range(2):
        np.testing.assert_allclose(intrabar_moves(q, j), intrabar_moves(two_full, j)[intrabar],
                                   rtol=TOL, atol=1e-12)
        np.testing.assert_allclose(gap_moves(q, j), gap_moves(two_full, j)[gap[1:] - 1], atol=1e-12)


@pytest.mark.parametrize("by_year", [True, False])
def test_part_life_coin_uses_the_shared_order_filtered_to_its_bars(synth, two_full, by_year):
    panel = panel_of(*to_frames(two_full), synth(2).iloc[300:450])     # spans the year end
    intrabar, gap = draw_orders(panel.dates, 0, np.random.default_rng(10), by_year=by_year)
    q = apply_orders(panel, intrabar, gap, 0)
    movable = np.arange(301, 450)
    source = [s for s in intrabar if 301 <= s < 450]
    np.testing.assert_allclose(intrabar_moves(q, 2)[movable], intrabar_moves(panel, 2)[source],
                               rtol=TOL, atol=1e-12)
    source = np.array([s for s in gap if 301 <= s < 450])
    np.testing.assert_allclose(gap_moves(q, 2)[movable - 1], gap_moves(panel, 2)[source - 1], atol=1e-12)


@pytest.mark.parametrize("first, stop, start", [
    (400, 500, 200),    # lists after start: its first bar is the anchor
    (100, 250, 300),    # delisted before start: nothing moves
    (100, 250, 249),    # last bar is start: nothing moves
    (100, 250, 100),    # first bar is start
])
def test_listing_and_delisting_around_start(synth, two_full, first, stop, start):
    panel = panel_of(*to_frames(two_full), synth(2).iloc[first:stop])
    q = permuted(panel, 11, start=start)
    np.testing.assert_array_equal(np.isfinite(q.close), np.isfinite(panel.close))
    anchor = max(start, first)
    for field in ARRAYS:
        real, fake = getattr(panel, field)[:, 2], getattr(q, field)[:, 2]
        np.testing.assert_array_equal(fake[:anchor + 1], real[:anchor + 1])
    np.testing.assert_allclose(q.close[stop - 1, 2], panel.close[stop - 1, 2], rtol=TOL)
    if anchor < stop - 1:
        assert not np.allclose(q.close[anchor + 1:stop, 2], panel.close[anchor + 1:stop, 2])


def test_input_untouched_and_other_fields_carried(mixed):
    events = (("C0", mixed.dates[5], 3),)
    panel = replace(mixed, redenominations=events)
    before = {f: getattr(panel, f).copy() for f in ARRAYS + ("member",)}
    q = permuted(panel, 12)
    for field, values in before.items():
        np.testing.assert_array_equal(getattr(panel, field), values)
    np.testing.assert_array_equal(q.member, panel.member)
    assert q.names == panel.names and q.dates.equals(panel.dates)
    assert q.redenominations == events
