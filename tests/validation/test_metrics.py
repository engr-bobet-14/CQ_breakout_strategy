"""Tests for the performance and overfitting metrics."""

from itertools import combinations

import numpy as np
import pytest
from scipy import stats

from validation.metrics import (dsr, expected_max_sharpe, max_drawdown, pbo,
                                profit_factor, profit_factor_of_sums, psr, sharpe)


def noise(seed: int, shape=(400,)) -> np.ndarray:
    return np.random.default_rng(seed).normal(0.0004, 0.01, shape)


def test_profit_factor_edges():
    assert profit_factor(np.array([.02, -.01, 0])) == pytest.approx(2)
    assert np.isnan(profit_factor(np.zeros(5)))
    assert profit_factor(np.array([.01, .02])) == 10.0   # capped, never infinite


def test_profit_factor_only_losses_nan_days_and_cap():
    assert profit_factor(np.array([-.01, 0, -.02])) == 0
    assert np.isnan(profit_factor(np.array([])))
    assert np.isnan(profit_factor(np.array([np.nan, 0])))
    assert profit_factor(np.array([np.nan, .02, -.01, np.nan])) == pytest.approx(2)
    assert profit_factor(np.array([1.0, -.001])) == 10.0


def test_profit_factor_of_sums():
    pf = profit_factor_of_sums(np.array([[.02, 0, .03], [0, 5, 0]]), np.array([[.01, .01, 0], [0, .1, .2]]))
    np.testing.assert_array_equal(pf, [[2, 0, 10], [np.nan, 10, 0]])


def test_psr_known_values():                             # kurt is non-excess
    assert psr(.10, 1001, 0, 3) == pytest.approx(0.9991959, abs=1e-6)
    assert psr(.05, 1001, -1, 6) == pytest.approx(0.9383103, abs=1e-6)


def test_psr_benchmark():
    assert psr(.07, 500, -1, 6, benchmark=.07) == pytest.approx(0.5)


def test_expected_max_sharpe():
    assert expected_max_sharpe(54, 0.0004) == pytest.approx(0.0461129, abs=1e-6)


def test_max_drawdown():
    assert max_drawdown(np.log([1.1, .5, 1.2])) == pytest.approx(-.5)


def test_max_drawdown_counts_the_start_as_a_peak():
    assert max_drawdown(np.log([.8, .5, 1.1])) == pytest.approx(-.6)
    assert max_drawdown(np.log([1.1, 1.2])) == 0
    assert max_drawdown(np.array([np.nan, np.log(.9), np.nan, np.log(.5)])) == pytest.approx(-.55)
    assert max_drawdown(np.array([np.nan])) == 0


def test_sharpe():
    r = np.array([np.nan, .02, -.01, .03, np.nan])
    assert sharpe(r) == pytest.approx(np.mean(r[1:4]) / np.std(r[1:4], ddof=1))
    for flat in ([.01], [], [np.nan, np.nan], np.zeros(5), np.full(7, .1)):
        assert np.isnan(sharpe(np.asarray(flat, dtype=float)))


def expected_dsr(r, trials):
    finite = trials[np.isfinite(trials)]
    return psr(sharpe(r), len(r), stats.skew(r), stats.kurtosis(r, fisher=False),
               expected_max_sharpe(len(trials), np.var(finite, ddof=1)))


def test_dsr_is_psr_against_the_expected_maximum():
    r = noise(1)
    trials = noise(2, (54,))
    assert dsr(r, trials) == pytest.approx(expected_dsr(r, trials))
    assert dsr(np.r_[np.nan, r, np.nan], trials) == dsr(r, trials)


def test_dsr_nan_trial_counts_towards_n_only():
    r = noise(1)
    trials = np.r_[noise(2, (10,)), np.nan, np.nan]
    assert dsr(r, trials) == pytest.approx(expected_dsr(r, trials))
    assert dsr(r, trials) < dsr(r, trials[:10])


def test_dsr_falls_as_the_number_of_trials_rises():
    r = noise(1)
    values = [dsr(r, np.tile([-.02, .02], k)) for k in (2, 5, 27, 200)]
    assert np.all(np.diff(values) < 0)


def test_dsr_undefined():
    assert np.isnan(dsr(np.zeros(50), noise(2, (54,))))
    assert np.isnan(dsr(np.array([np.nan]), noise(2, (54,))))
    assert np.isnan(dsr(noise(1), np.array([.1, np.nan, np.nan])))


def test_pbo_extremes():
    noise = lambda s: np.random.default_rng(s).normal(0, .01, (1600, 20))
    good = noise(0); good[:, 4] += .01
    assert pbo(good) == 0
    assert .35 < np.mean([pbo(noise(s)) for s in range(20)]) < .65


def direct_pbo(R, n_blocks):
    """CSCV written out split by split."""
    blocks = np.array_split(np.arange(len(R)), n_blocks)
    logits = []
    for chosen in combinations(range(n_blocks), n_blocks // 2):
        inside = np.concatenate([blocks[b] for b in chosen])
        outside = np.concatenate([blocks[b] for b in range(n_blocks) if b not in chosen])
        is_sr, oos_sr = (np.nan_to_num([sharpe(c) for c in R[days].T], nan=-np.inf)
                         for days in (inside, outside))
        w = stats.rankdata(oos_sr)[np.argmax(is_sr)] / (R.shape[1] + 1)
        logits.append(np.log(w / (1 - w)))
    return np.mean(np.array(logits) <= 0)


@pytest.mark.parametrize("seed", range(10))
def test_pbo_matches_direct_implementation(seed):
    R = noise(seed, (103, 5))                # uneven blocks
    assert pbo(R, 6) == pytest.approx(direct_pbo(R, 6))


@pytest.mark.parametrize("seed", range(10))
def test_pbo_ties_nan_days_and_flat_candidates(seed):
    R = noise(seed, (103, 6))
    R[:, 1] = R[:, 0]                        # tied candidates
    R[:, 2] = 0                              # never trades: NaN Sharpe
    R[:40, 3] = 0                            # flat in some splits only
    R[:7, :] = np.nan                        # days before the series starts
    R[50, 4] = np.nan
    assert pbo(R, 6) == pytest.approx(direct_pbo(R, 6))


def test_pbo_ranks_nan_sharpe_last():
    R = noise(0, (600, 3))
    R[:, 0] += .01                           # always best
    R[:, 1:] = 0
    assert pbo(R) == 0
