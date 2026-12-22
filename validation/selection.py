"""Choosing candidates on training days and scoring the choice on other days.

Training never uses a trade that touches a test block or the embargo after it.
The chosen candidates then earn their ordinary returns on the test days, which
include positions opened before the block. All day ranges are bar indices with
both ends included.
"""

from dataclasses import dataclass
from itertools import combinations
from math import comb

import numpy as np
from numba import njit

from validation import settings
from validation.kernel import Sim, clear_of, net_excluding, prepare, simulate
from validation.metrics import profit_factor_of_sums
from validation.panel import Panel


@dataclass(frozen=True)
class WalkForward:
    """Daily log returns, NaN before the anchor, and one row of candidate weights per refit."""

    net: np.ndarray
    gross: np.ndarray
    weights: np.ndarray


def simulate_grid(panel: Panel, fill: str = "close", slippage: float = settings.SLIPPAGE) -> list[Sim]:
    """Backtest every candidate of the grid."""
    prepared = prepare(panel)
    return [simulate(panel, cand, fill, slippage, prepared) for cand in settings.GRID]


def training_matrix(sims: list[Sim], panel: Panel, test_blocks: list[tuple[int, int]],
                    embargo: int = settings.EMBARGO_DAYS, start: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Net log returns (days x candidates) and trade counts without the test blocks.

    Each block is extended by `embargo` days. Its days are NaN and every trade that
    touches it is dropped whole. Days before `start` are NaN too, and trades entered
    before it do not count.
    """
    windows = [(first, last + embargo) for first, last in test_blocks]
    R = np.column_stack([net_excluding(sim, panel, windows) for sim in sims])
    R[:start] = np.nan
    for first, last in windows:
        R[first:last + 1] = np.nan
    counts = np.array([np.sum(clear_of(sim, windows) & (sim.trades["t0"] >= start)) for sim in sims])
    return R, counts


@njit(cache=True, nogil=True)
def _bag_sums(values, starts, block):
    """Column sums of each bag, which is `block` rows from each of its starts, trimmed to len(values) rows.

    Every column is added in the same order, so equal columns give equal sums.
    """
    n_rows, n_columns = values.shape
    out = np.zeros((len(starts), n_columns))
    for bag in range(len(starts)):
        for i in range(starts.shape[1]):
            for k in range(min(block, n_rows - i * block)):
                row = starts[bag, i] + k
                for c in range(n_columns):
                    out[bag, c] += values[row, c]
    return out


def select_weights(R: np.ndarray, counts: np.ndarray, seed) -> np.ndarray:
    """Weight of each candidate: its share of wins over bagged training days.

    The days of `R` that are not NaN form contiguous folds. A bag resamples blocks of
    days within each fold, the same ones for all candidates. A candidate's score is its
    median fold profit factor, where a fold without one is the worst. The best score
    wins the bag, and ties share it. All weights are zero, meaning cash, if no candidate
    has enough trades and a score. `seed` is anything `np.random.default_rng` takes.
    """
    rng = np.random.default_rng(seed)
    usable = R[~np.isnan(R).any(axis=1)]
    scores = np.full((settings.FOLDS, settings.BAGS, R.shape[1]), -np.inf)
    for f, fold in enumerate(np.array_split(usable, settings.FOLDS)):
        if len(fold) == 0:
            continue
        block = min(settings.BAG_BLOCK_DAYS, len(fold))
        starts = rng.integers(0, len(fold) - block + 1, (settings.BAGS, -(-len(fold) // block)))
        pf = profit_factor_of_sums(_bag_sums(np.maximum(fold, 0), starts, block),
                                   _bag_sums(np.maximum(-fold, 0), starts, block))
        scores[f] = np.where(np.isnan(pf), -np.inf, pf)

    score = np.median(scores, axis=0)
    score[:, counts < settings.MIN_TRADES] = -np.inf
    wins = (score == score.max(axis=1, keepdims=True)) & (score > -np.inf)
    wins = wins[wins.any(axis=1)]
    if len(wins) == 0:
        return np.zeros(R.shape[1])
    return (wins / wins.sum(axis=1, keepdims=True)).mean(axis=0)


def _seed(number: int) -> list[int]:
    """Seed of split or refit `number`. The final 1 keeps it apart from permutation seeds [SEED, i]."""
    return [settings.SEED, number, 1]


def _cost_rate(sims: list[Sim]) -> float:
    rates = {sim.cost_rate for sim in sims}
    if len(rates) != 1:
        raise ValueError(f"candidates were simulated at different cost rates: {sorted(rates)}")
    return rates.pop()


def _hold(returns: np.ndarray, blocks: list[tuple[int, int]], weights: np.ndarray, rate: float) -> np.ndarray:
    """Daily log returns of holding `weights[i]` of the candidates over `blocks[i]`.

    `returns` are simple. Changing the weights costs `rate` per unit of weight moved,
    on the first day of the block; the first block is entered from cash. Days outside
    the blocks are NaN.
    """
    out = np.full(len(returns), np.nan)
    previous = np.zeros(returns.shape[1])
    for (first, last), w in zip(blocks, weights):
        # not a matrix product, whose rounding can depend on the number of rows
        out[first:last + 1] = (returns[first:last + 1] * w).sum(axis=1)
        out[first] -= rate * np.abs(w - previous).sum()
        previous = w
    return np.log1p(out)


def cpcv(sims: list[Sim], panel: Panel, n: int = settings.CPCV_BLOCKS, k: int = settings.CPCV_TEST_BLOCKS,
         start: int = 0) -> np.ndarray:
    """Combinatorial purged cross-validation: net log returns, paths x days, NaN before `start`.

    The days from `start` are cut into `n` blocks and every set of `k` of them is tested
    once, in lexicographic order. The j-th test of a block belongs to path j, so each
    path covers every block once.
    """
    days = np.arange(start, len(panel.dates))
    blocks = [(int(block[0]), int(block[-1])) for block in np.array_split(days, n)]
    weights = np.empty((comb(n - 1, k - 1), n, len(sims)))     # path, block, candidate
    tested = [0] * n
    for number, split in enumerate(combinations(range(n), k)):
        R, counts = training_matrix(sims, panel, [blocks[b] for b in split], start=start)
        chosen = select_weights(R, counts, _seed(number))
        for b in split:
            weights[tested[b], b] = chosen
            tested[b] += 1

    returns = np.expm1(np.column_stack([sim.net for sim in sims]))
    return np.array([_hold(returns, blocks, path, _cost_rate(sims)) for path in weights])


def purged_kfold(sims: list[Sim], panel: Panel, k: int = settings.FOLDS, start: int = 0) -> np.ndarray:
    """Net log returns of purged `k`-fold cross-validation, NaN before `start`."""
    return cpcv(sims, panel, n=k, k=1, start=start)[0]


def walk_forward(sims: list[Sim], panel: Panel, anchor: int, train: int = settings.WF_TRAIN_DAYS,
                 step: int = settings.WF_STEP_DAYS) -> WalkForward:
    """Reselect every `step` days from bar `anchor`, on the `train` days before each refit.

    A refit on bar i sees nothing from bar i on: trades not closed by bar i - 1 are dropped.
    """
    if anchor < train:
        raise ValueError(f"anchor {anchor} leaves fewer than {train} training days")
    end = len(panel.dates) - 1
    refits = range(anchor, end + 1, step)
    weights = np.empty((len(refits), len(sims)))
    for number, i in enumerate(refits):
        # Everything from the refit on is the test block, so no embargo is needed
        R, counts = training_matrix(sims, panel, [(i, end)], embargo=0, start=i - train)
        weights[number] = select_weights(R, counts, _seed(number))

    blocks = [(i, min(i + step - 1, end)) for i in refits]
    net = np.expm1(np.column_stack([sim.net for sim in sims]))
    gross = np.expm1(np.column_stack([sim.gross for sim in sims]))
    return WalkForward(net=_hold(net, blocks, weights, _cost_rate(sims)),
                       gross=_hold(gross, blocks, weights, 0.0), weights=weights)
