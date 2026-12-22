from dataclasses import replace
from inspect import signature
from itertools import combinations

import numpy as np
import pandas as pd
import pytest
from conftest import panel_of

from validation import selection, settings
from validation.kernel import TRADE_DTYPE, Sim, net_excluding
from validation.metrics import profit_factor
from validation.selection import (cpcv, purged_kfold, select_weights, simulate_grid,
                                  training_matrix, walk_forward)

N = len(settings.GRID)
ENOUGH = np.full(N, 100)


# --- helpers ---------------------------------------------------------------

@pytest.fixture(scope="module")
def panel(synth):
    return panel_of(*[synth(i, 1200) for i in range(30)])


@pytest.fixture(scope="module")
def sims(panel):
    return simulate_grid(panel)


def tradeless(net, gross=None, rate=0.002):
    """A candidate with the given daily log returns and no trades to train on."""
    net = np.asarray(net, dtype=float)
    return Sim(trades=np.empty(0, TRADE_DTYPE), gross=net if gross is None else np.asarray(gross),
               net=net, n_open=np.zeros(len(net), int), trade_days=np.empty(0),
               offsets=np.zeros(1, int), cost_rate=rate)


def panel_of_days(n):
    """A flat one-coin panel, for tests where only the number of days matters."""
    return panel_of(pd.DataFrame(100.0, index=pd.date_range("2024-01-01", periods=n),
                                 columns=["open", "high", "low", "close", "volume"]))


@pytest.fixture
def selections(monkeypatch):
    """Records the (R, counts, seed) of every select_weights call."""
    calls = []

    def spy(R, counts, seed):
        calls.append((R, counts, seed))
        return select_weights(R, counts, seed)
    monkeypatch.setattr(selection, "select_weights", spy)
    return calls


def days(*ranges, total=1200):
    """Mask of the days in the given inclusive ranges."""
    mask = np.zeros(total, dtype=bool)
    for a, b in ranges:
        mask[a:b + 1] = True
    return mask


def scrambled(panel, since):
    """The panel with every price and volume from bar `since` on changed."""
    rng = np.random.default_rng(5)
    shape = panel.close[since:].shape
    scale = np.exp(np.cumsum(rng.normal(0, .05, shape), axis=0))
    changed = {f: getattr(panel, f).copy() for f in ("open", "high", "low", "close", "volume")}
    for f in ("open", "high", "low", "close"):
        changed[f][since:] *= scale
    changed["volume"][since:] *= rng.lognormal(0, 1, shape)
    return replace(panel, **changed)


# --- training matrix -------------------------------------------------------

def test_overlapping_trades_are_purged_and_embargoed(sims, panel):
    R, counts = training_matrix(sims, panel, [(400, 499)])
    assert np.isnan(R[400:620]).all() and np.isfinite(R[620:]).all()
    tr = sims[0].trades
    assert counts[0] == ((tr["t1"] < 400) | (tr["t0"] > 619)).sum()


def test_test_block_does_not_leak_into_training(synth):
    a = [synth(i, 1200) for i in range(30)]; b = [x.copy() for x in a]
    for x in b:
        x.iloc[400:500] *= np.linspace(1, 1.5, 100)[:, None]; x.iloc[500:] *= 1.5
    Ra, Rb = (training_matrix(simulate_grid(panel_of(*f)), panel_of(*f), [(400, 499)])[0]
              for f in (a, b))
    np.testing.assert_array_equal(Ra[:400], Rb[:400])
    assert min(np.corrcoef(Ra[620:, c], Rb[620:, c])[0, 1] for c in range(54)) > 0.99


def test_training_returns_come_from_the_kept_trades_only(sims, panel):
    R, counts = training_matrix(sims, panel, [(300, 399), (800, 899)], embargo=50)
    out = days((300, 449), (800, 949))
    np.testing.assert_array_equal(np.isnan(R), np.repeat(out[:, None], N, axis=1))
    for c in (0, 20, 53):
        want = net_excluding(sims[c], panel, [(300, 449), (800, 949)])
        np.testing.assert_array_equal(R[~out, c], want[~out])
        kept = [not any(t["t1"] >= a and t["t0"] <= b for a, b in ((300, 449), (800, 949)))
                for t in sims[c].trades]
        assert counts[c] == sum(kept)


def test_training_starts_at_start(sims, panel):
    full, _ = training_matrix(sims, panel, [(600, 699)])
    R, counts = training_matrix(sims, panel, [(600, 699)], start=250)
    assert np.isnan(R[:250]).all()
    np.testing.assert_array_equal(R[250:], full[250:])
    tr = sims[0].trades
    assert counts[0] == ((tr["t0"] >= 250) & ((tr["t1"] < 600) | (tr["t0"] > 819))).sum()


# --- select_weights --------------------------------------------------------

def noise(seed=0, n=500):
    return np.random.default_rng(seed).normal(0, .01, (n, N))


def test_too_few_trades_means_cash():
    w = select_weights(np.random.default_rng(0).normal(0, .01, (500, 54)), np.full(54, 29), 1)
    assert not w.any()


def test_thirty_trades_are_enough():
    counts = np.full(N, 29)
    counts[7] = 30
    np.testing.assert_array_equal(select_weights(noise(), counts, 1), np.eye(N)[7])


def test_weights_match_a_plain_implementation():
    R = noise(3, 487)
    R[100:180] = np.nan
    R[:, 5] = 0
    usable = R[~np.isnan(R[:, 0])]
    rng = np.random.default_rng([4, 2])
    scores = []
    for fold in np.array_split(usable, 5):
        n = len(fold)
        starts = rng.integers(0, n - 20 + 1, (20, -(-n // 20)))
        picks = [np.concatenate([np.arange(s, s + 20) for s in bag])[:n] for bag in starts]
        scores.append([[profit_factor(fold[p, c]) for c in range(N)] for p in picks])
    scores = np.nan_to_num(np.median(np.array(scores), axis=0), nan=-np.inf)
    want = np.bincount(scores.argmax(axis=1), minlength=N) / 20
    np.testing.assert_allclose(select_weights(R, ENOUGH, [4, 2]), want)


def test_same_seed_same_weights():
    a, b, c = (select_weights(noise(), ENOUGH, s) for s in (1, 1, 2))
    np.testing.assert_array_equal(a, b)
    assert (a != c).any()
    assert a.sum() == pytest.approx(1) and (a >= 0).all()


def test_better_candidate_gets_most_of_the_weight():
    R = noise()
    R[:, 11] += .006
    w = select_weights(R, ENOUGH, 1)
    assert w[11] > 0.9


def test_ties_split_equally():
    R = noise()
    R[:, 11] += .02
    R[:, 30] = R[:, 40] = R[:, 11]
    w = select_weights(R, ENOUGH, 1)
    np.testing.assert_allclose(w[[11, 30, 40]], 1 / 3)
    assert w.sum() == pytest.approx(1)


def test_undefined_scores_never_win():
    R = np.zeros((500, N))
    assert not select_weights(R, ENOUGH, 1).any()
    R[:, 3] = -.01                          # a real score of 0 beats no score
    np.testing.assert_array_equal(select_weights(R, ENOUGH, 1), np.eye(N)[3])


def test_fold_without_profit_factor_is_the_worst_fold():
    R = np.zeros((500, N))
    R[:, 0] = np.tile([.012, -.01], 250)    # about 1.2 in every fold
    R[:200, 1] = .01                        # the cap in 2 folds, nothing in 3
    R[:300, 2] = .01                        # the cap in 3 folds: median is the cap
    np.testing.assert_array_equal(select_weights(R[:, [0, 1]], ENOUGH[:2], 1), [1, 0])
    np.testing.assert_array_equal(select_weights(R[:, [0, 1, 2]], ENOUGH[:3], 1), [0, 0, 1])


# --- cross-validation ------------------------------------------------------

def test_cpcv_shape_and_coverage(sims, panel):
    paths = cpcv(sims, panel)
    assert paths.shape == (9, len(panel.dates)) and np.isfinite(paths).all()


def test_cpcv_training_excludes_both_test_blocks(sims, panel, selections):
    cpcv(sims, panel, start=200)
    splits = list(combinations(range(10), 2))
    assert len(selections) == len(splits) == 45
    assert len({tuple(seed) for _, _, seed in selections}) == 45
    for (R, counts, _), blocks in zip(selections, splits):
        windows = [(200 + 100 * b, min(299 + 100 * b + 120, 1199)) for b in blocks]
        trainable = ~days((0, 199), *windows)
        np.testing.assert_array_equal(np.isfinite(R), np.repeat(trainable[:, None], N, axis=1))
        tr = sims[0].trades
        keep = tr["t0"] >= 200
        for a, b in windows:
            keep &= (tr["t1"] < a) | (tr["t0"] > b)
        assert counts[0] == keep.sum()


def test_each_cpcv_path_uses_every_block_once(panel, monkeypatch):
    # Split s holds candidate s alone, so a path shows which split filled each block
    returns = np.random.default_rng(1).normal(0, .01, (1200, N))
    calls = iter(range(45))
    monkeypatch.setattr(selection, "select_weights", lambda *_: np.eye(N)[next(calls)])
    paths = cpcv([tradeless(r) for r in returns.T], panel)

    splits = list(combinations(range(10), 2))
    used = []
    for j, path in enumerate(paths):
        for b in range(10):
            s = [i for i, blocks in enumerate(splits) if b in blocks][j]
            used.append((s, b))
            rows = slice(120 * b, 120 * (b + 1))
            before = used[-2][0] if b else None
            turnover = 1 if b == 0 else 0 if s == before else 2
            want = np.expm1(returns[rows, s])
            want[0] -= .002 * turnover
            np.testing.assert_allclose(path[rows], np.log1p(want), atol=1e-15)
    assert sorted(used) == sorted((s, b) for s, blocks in enumerate(splits) for b in blocks)


def test_cpcv_and_kfold_start_at_start(sims, panel):
    paths = cpcv(sims, panel, start=307)
    assert np.isnan(paths[:, :307]).all() and np.isfinite(paths[:, 307:]).all()
    kfold = purged_kfold(sims, panel, start=307)
    assert np.isnan(kfold[:307]).all() and np.isfinite(kfold[307:]).all()


def test_purged_kfold_tests_each_block_once(sims, panel, selections):
    net = purged_kfold(sims, panel, k=5, start=200)
    assert net.shape == (1200,) and len(selections) == 5
    candidates = np.column_stack([np.expm1(s.net) for s in sims])
    held = np.zeros(N)
    for b, (R, counts, seed) in enumerate(selections):
        a = 200 + 200 * b
        np.testing.assert_array_equal(np.isfinite(R[:, 0]), ~days((0, 199), (a, a + 319)))
        w = select_weights(R, counts, seed)
        want = candidates[a:a + 200] @ w
        want[0] -= .002 * np.abs(w - held).sum()
        np.testing.assert_allclose(net[a:a + 200], np.log1p(want), atol=1e-14)
        held = w


# --- walk-forward ----------------------------------------------------------

def test_walk_forward_is_causal(sims, panel):
    wf = walk_forward(sims, panel, anchor=800, train=700)
    assert np.isnan(wf.net[:800]).all() and np.isfinite(wf.net[800:]).all()
    assert len(wf.weights) == 5


def test_walk_forward_trains_on_the_days_just_before_each_refit(sims, panel, selections):
    walk_forward(sims, panel, anchor=800, train=300, step=150)
    assert len(selections) == 3
    tr = sims[0].trades
    for (R, counts, _), refit in zip(selections, (800, 950, 1100)):
        np.testing.assert_array_equal(np.isfinite(R[:, 0]), days((refit - 300, refit - 1)))
        assert counts[0] == ((tr["t0"] >= refit - 300) & (tr["t1"] < refit)).sum()


@pytest.mark.parametrize("fill", settings.FILL_MODES)
def test_later_prices_do_not_change_earlier_walk_forward_results(panel, fill):
    refit = 890
    before = walk_forward(simulate_grid(panel, fill), panel, anchor=800, train=700)
    assert before.weights[:2].any(axis=1).all()

    later = scrambled(panel, refit + 1)
    after = walk_forward(simulate_grid(later, fill), later, anchor=800, train=700)
    np.testing.assert_array_equal(after.net[:refit + 1], before.net[:refit + 1])
    np.testing.assert_array_equal(after.gross[:refit + 1], before.gross[:refit + 1])
    np.testing.assert_array_equal(after.weights[:2], before.weights[:2])
    assert (after.net[refit + 1:] != before.net[refit + 1:]).any()

    # The decision for the block starting on the refit bar does not see that bar
    now = scrambled(panel, refit)
    after = walk_forward(simulate_grid(now, fill), now, anchor=800, train=700)
    np.testing.assert_array_equal(after.net[:refit], before.net[:refit])
    np.testing.assert_array_equal(after.weights[:2], before.weights[:2])
    assert (after.weights[2:] != before.weights[2:]).any()


def test_switching_cost_by_hand(monkeypatch):
    panel = panel_of_days(8)
    a = tradeless(np.log1p([0, 0, .01, .02, .03, .04, .05, .06]), np.log1p(np.full(8, .10)), rate=.003)
    b = tradeless(np.log1p([0, 0, .10, .20, .30, .40, .50, .60]), np.log1p(np.full(8, .20)), rate=.003)
    chosen = iter([[1, 0], [.25, .75], [0, 0]])
    monkeypatch.setattr(selection, "select_weights", lambda *_: np.array(next(chosen)))
    wf = walk_forward([a, b], panel, anchor=2, train=2, step=2)
    np.testing.assert_allclose(np.expm1(wf.net[2:]), [
        .01 - .003 * 1,                                 # cash to all a
        .02,
        .25 * .03 + .75 * .30 - .003 * 1.5,             # .75 out of a, .75 into b
        .25 * .04 + .75 * .40,
        -.003 * 1,                                      # to cash
        0], atol=1e-15)
    np.testing.assert_allclose(np.expm1(wf.gross[2:]), [.10, .10, .175, .175, 0, 0], atol=1e-15)
    np.testing.assert_array_equal(wf.weights, [[1, 0], [.25, .75], [0, 0]])


def test_walk_forward_needs_a_full_training_window(sims, panel):
    with pytest.raises(ValueError, match="training"):
        walk_forward(sims, panel, anchor=600, train=601)


def test_simulated_cost_rate_is_the_switching_rate(panel, sims):
    assert sims[0].cost_rate == pytest.approx(.002)
    doubled = simulate_grid(panel, slippage=settings.STRESS_SLIPPAGE)
    assert doubled[0].cost_rate == pytest.approx(.003)
    with pytest.raises(ValueError, match="cost"):
        purged_kfold([sims[0], doubled[1]], panel)


def test_defaults_are_the_frozen_settings():
    defaults = {f: {k: p.default for k, p in signature(f).parameters.items()}
                for f in (training_matrix, purged_kfold, cpcv, walk_forward)}
    assert defaults[training_matrix]["embargo"] == settings.EMBARGO_DAYS == 120
    assert defaults[purged_kfold]["k"] == settings.FOLDS == 5
    assert (defaults[cpcv]["n"], defaults[cpcv]["k"]) == (10, 2)
    assert (defaults[walk_forward]["train"], defaults[walk_forward]["step"]) == (730, 90)
