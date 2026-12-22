"""Everything the validation notebook shows: real-data backtests, tables and the summary file.

Nothing here is part of a permutation score, so editing it keeps the finished permutations.
"""

import json
import multiprocessing
import os
import warnings
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from validation import mcpt, metrics, settings, universe
from validation.gates import RULES, evaluate_gates, verdict
from validation.kernel import Sim, simulate
from validation.panel import Panel, load_panel, qa_report
from validation.permute import apply_orders, draw_orders
from validation.selection import (_cost_rate, _hold, _seed, cpcv, purged_kfold, select_weights,
                                  simulate_grid, training_matrix, walk_forward)

SUMMARY_PATH = Path(__file__).resolve().parents[1] / "results" / "cq_validation_summary.json"
SETUP_NAMES = {
    settings.SETUP_CHOICES[0]: "all four",
    settings.SETUP_CHOICES[1]: "classic + momentum",
    settings.SETUP_CHOICES[2]: "classic only",
}
GATE_NAMES = {
    "psr": "PSR (walk-forward)",
    "dsr": "DSR (walk-forward, 54 trials)",
    "pbo": "PBO (54 candidates)",
    "is_mcpt_p": "In-sample permutation p-value",
    "wf_mcpt_p": "Walk-forward permutation p-value",
    "cpcv_median_pf": "Median CPCV path net profit factor",
    "wf_net_pf": "Walk-forward net profit factor, worse of the two fills",
}
SIGNS = {"at least": "≥", "at most": "≤", "below": "<", "above": ">"}
MEASURES = ("psr", "dsr", "net_pf", "gross_pf", "net_return", "max_drawdown")


# Selection seeds for the checks after the result. The results use [SEED, number, 1].
OTHER_SEEDS = range(2, 102)     # k in [SEED, number, k]
REVIEW_SEEDS = range(100)       # k in [REVIEW_SEED, k, number], a reviewer's set
REVIEW_SEED = 4242


class MissingCache(RuntimeError):
    """Data or permutation results are absent; the message names the command that creates them."""


@dataclass(frozen=True)
class Backtests:
    """Real-data results. Returns are daily log returns, NaN before their first scored day."""

    start: int                  # first evaluated bar, and the walk-forward anchor
    anchor: int
    candidates: pd.DataFrame    # one row per candidate, in grid order
    ensemble_weights: np.ndarray
    ensemble_net: np.ndarray
    ensemble_gross: np.ndarray
    cpcv_paths: np.ndarray      # net, paths x days
    walk_net: np.ndarray        # close fill
    walk_gross: np.ndarray
    walk_weights: np.ndarray    # refits x candidates
    pbo: float
    rows: pd.DataFrame          # summary rows below the candidates


@dataclass(frozen=True)
class PermutationTest:
    """Real and permuted scores of one mode, with the columns of `mcpt.COLUMNS`."""

    real: dict
    permuted: pd.DataFrame

    def p(self, column: str = "net_pf") -> float:
        return mcpt.quasi_p(self.real[column], self.permuted[column].to_numpy())


# --- loading -----------------------------------------------------------------

def load_data() -> Panel:
    """The cached panel, or an error naming the download command."""
    if not universe.read_manifest():
        raise MissingCache("The price data is not downloaded yet. From the repo root run:  "
                           "python -m validation.universe")
    return load_panel()


def load_permutation_test(panel: Panel, mode: str) -> PermutationTest:
    """The finished permutation run of `mode`. Never computes permutations itself."""
    path = mcpt.OUT_DIR / f"{mode}-{mcpt.cache_key(panel, mode)}.jsonl"
    rows, _ = mcpt._read_rows(path)
    missing = settings.N_PERMUTATIONS - len(rows.keys() & set(range(1, settings.N_PERMUTATIONS + 1)))
    if missing:
        raise MissingCache(f"{missing} permutations are missing for this code and data. "
                           f"From the repo root run:  python -m validation.mcpt {mode}")
    real = json.loads(mcpt._store_real(panel, mode, mcpt.OUT_DIR).read_text())
    return PermutationTest(real=real, permuted=mcpt.run_mcpt(panel, mode))


def permuted_panel(panel: Panel, mode: str, i: int) -> Panel:
    """The shuffled prices that permutation `i` of `mode` was scored on."""
    start = mcpt._first_row(panel, mode)
    orders = draw_orders(panel.dates, start, np.random.default_rng([settings.SEED, i]))
    return apply_orders(panel, *orders, start)


# --- backtests ---------------------------------------------------------------

def _psr(r: np.ndarray) -> float:
    r = r[~np.isnan(r)]
    return metrics.psr(metrics.sharpe(r), r.size, stats.skew(r), stats.kurtosis(r, fisher=False))


def _measures(net: np.ndarray, gross: np.ndarray | None, trials: np.ndarray) -> dict:
    """The table's measures of one return series; `trials` are all candidates' Sharpes over its days."""
    return {"psr": _psr(net), "dsr": metrics.dsr(net, trials), "net_pf": metrics.profit_factor(net),
            "gross_pf": np.nan if gross is None else metrics.profit_factor(gross),
            "net_return": float(np.expm1(np.nansum(net))), "max_drawdown": metrics.max_drawdown(net)}


def run_backtests(panel: Panel) -> Backtests:
    """Every real-data result: candidates, ensemble, cross-validation and walk-forwards."""
    start, anchor = (mcpt._first_row(panel, mode) for mode in mcpt.MODES)
    sims = simulate_grid(panel)
    trials = np.array([metrics.sharpe(sim.net[start:]) for sim in sims])
    candidates = pd.DataFrame([
        {"setups": SETUP_NAMES[cand.setups], "surge_min": cand.surge_min, "consol_days": cand.consol_days,
         "rvol": cand.rvol, "trades": int(np.sum(sim.trades["t0"] >= start)),
         **_measures(sim.net[start:], sim.gross[start:], trials)}
        for cand, sim in zip(settings.GRID, sims)])

    # The same steps as mcpt.score, which returns only the scores. The notebook checks they agree.
    R, counts = training_matrix(sims, panel, [], start=start)
    weights = select_weights(R, counts, _seed(0))
    blocks = [(start, len(panel.dates) - 1)]
    ensemble_net, ensemble_gross = (
        _hold(np.expm1(np.column_stack([getattr(sim, field) for sim in sims])), blocks, weights[None], rate)
        for field, rate in (("net", _cost_rate(sims)), ("gross", 0.0)))

    paths = cpcv(sims, panel, start=start)
    path_measures = pd.DataFrame([_measures(path, None, trials) for path in paths])
    rows = {
        "Selected ensemble, in-sample": _measures(ensemble_net, ensemble_gross, trials),
        "Purged 5-fold": _measures(purged_kfold(sims, panel, start=start), None, trials),
        "CPCV, median of 9 paths": {name: float(np.median(path_measures[name])) for name in MEASURES},
    }

    walk = None
    for label, fill, slippage in (("Walk-forward, close fill", "close", settings.SLIPPAGE),
                                  ("Walk-forward, next-open fill", "next_open", settings.SLIPPAGE),
                                  ("Walk-forward, doubled slippage", "close", settings.STRESS_SLIPPAGE)):
        own = sims if walk is None else simulate_grid(panel, fill, slippage)
        result = walk_forward(own, panel, anchor)
        walk = walk or result
        rows[label] = _measures(result.net, result.gross,
                                np.array([metrics.sharpe(sim.net[anchor:]) for sim in own]))

    return Backtests(
        start=start, anchor=anchor, candidates=candidates, ensemble_weights=weights,
        ensemble_net=ensemble_net, ensemble_gross=ensemble_gross, cpcv_paths=paths,
        walk_net=walk.net, walk_gross=walk.gross, walk_weights=walk.weights,
        pbo=metrics.pbo(np.column_stack([sim.net[start:] for sim in sims])),
        rows=pd.DataFrame.from_dict(rows, orient="index", columns=list(MEASURES)))


def setup_weights(backtests: Backtests) -> pd.DataFrame:
    """Share of the money given to each group of setups, in-sample and on average over the refits."""
    groups = backtests.candidates["setups"]
    table = pd.DataFrame({"In-sample": backtests.ensemble_weights,
                          "Walk-forward, mean of refits": backtests.walk_weights.mean(axis=0)})
    table = table.groupby(groups, sort=False).sum().map("{:.0%}".format)
    return table.rename_axis("Setups").reset_index()


def refits_all_in(backtests: Backtests, setups: str) -> tuple[int, int]:
    """Number of walk-forward refits that put all weight on one group of setups, and of all refits."""
    group = (backtests.candidates["setups"] == setups).to_numpy()
    return int(np.isclose(backtests.walk_weights[:, group].sum(axis=1), 1).sum()), len(backtests.walk_weights)


def trade_counts(panel: Panel, mode: str, shuffles: int = 10) -> pd.DataFrame:
    """Mean trades per candidate in each group of setups, on real prices and over the first shuffles."""
    start = mcpt._first_row(panel, mode)

    def counts(p: Panel) -> np.ndarray:
        return np.array([np.sum(sim.trades["t0"] >= start) for sim in simulate_grid(p)])

    shuffled = np.mean([counts(permuted_panel(panel, mode, i)) for i in range(1, shuffles + 1)], axis=0)
    table = pd.DataFrame({"Real prices": counts(panel), f"Shuffled, mean of {shuffles}": shuffled})
    table = table.groupby([SETUP_NAMES[cand.setups] for cand in settings.GRID], sort=False).mean()
    change = table.iloc[:, 1] / table.iloc[:, 0] - 1
    table = table.map("{:,.0f}".format).assign(Change=change.map("{:+.0%}".format))
    return table.rename_axis("Setups").reset_index()


def score_rebuilt(panel: Panel, mode: str) -> float:
    """Net profit factor on prices taken apart and rebuilt in their real order.

    Only rounding separates these from the real prices, so this checks the shuffling
    code and shows how far rounding alone can move the score.
    """
    same = np.arange(len(panel.dates))
    return mcpt.score(apply_orders(panel, same, same, mcpt._first_row(panel, mode)), mode)["net_pf"]


def day_after_entry(panel: Panel, start: int) -> float:
    """Mean log return on the day after an entry, less that of the average universe coin.

    Uses the candidate that matches config.json, for entries from bar `start` on.
    """
    trades = simulate(panel, settings.GRID[0]).trades
    returns = np.diff(np.log(panel.close), axis=0)      # row t is the move from bar t to t + 1
    t0, asset = trades["t0"], trades["asset"]
    kept = (t0 >= start) & (t0 < len(returns))
    in_universe = panel.member[start:-1]
    market = (np.where(in_universe, np.nan_to_num(returns[start:]), 0).sum(axis=1)
              / np.maximum(in_universe.sum(axis=1), 1))
    return float(np.nanmean(returns[t0[kept], asset[kept]] - market[t0[kept] - start]))


def gate_inputs(backtests: Backtests, tests: dict[str, PermutationTest]) -> dict[str, float]:
    """The value of each gate."""
    rows = backtests.rows
    walk = rows.loc["Walk-forward, close fill"]
    fills = rows.loc[["Walk-forward, close fill", "Walk-forward, next-open fill"], "net_pf"]
    return {"psr": float(walk["psr"]), "dsr": float(walk["dsr"]), "pbo": backtests.pbo,
            "is_mcpt_p": tests["is"].p(), "wf_mcpt_p": tests["wf"].p(),
            "cpcv_median_pf": float(rows.loc["CPCV, median of 9 paths", "net_pf"]),
            "wf_net_pf": float(np.min(fills.to_numpy()))}     # min of the array keeps a NaN


# --- checks made after the result, outside the gates --------------------------

@dataclass(frozen=True)
class _Draws:
    """What the in-sample and CPCV selections share, whatever their bagging seed."""

    returns: np.ndarray         # simple net returns, days x candidates
    rate: float
    whole: tuple                # training matrix and trade counts of the in-sample selection
    blocks: list[tuple[int, int]]
    splits: list[tuple[int, ...]]
    training: list[tuple]       # the same for each CPCV split


_draws: _Draws | None = None    # inherited by forked workers


def _draws_of(sims: list, panel: Panel, start: int) -> _Draws:
    blocks = [(int(b[0]), int(b[-1])) for b in
              np.array_split(np.arange(start, len(panel.dates)), settings.CPCV_BLOCKS)]
    splits = list(combinations(range(settings.CPCV_BLOCKS), settings.CPCV_TEST_BLOCKS))
    return _Draws(returns=np.expm1(np.column_stack([sim.net for sim in sims])), rate=_cost_rate(sims),
                  whole=training_matrix(sims, panel, [], start=start), blocks=blocks, splits=splits,
                  training=[training_matrix(sims, panel, [blocks[b] for b in split], start=start)
                            for split in splits])


def _held(draws: _Draws, weights: np.ndarray) -> np.ndarray:
    """Net log returns of fixed `weights` over all evaluated days."""
    return _hold(draws.returns, [(draws.blocks[0][0], draws.blocks[-1][1])], weights[None], draws.rate)


def _cpcv_weights(draws: _Draws, before: list[int], after: list[int]) -> np.ndarray:
    """Weights of the CPCV paths (path, block, candidate), as `selection.cpcv` sets them.

    The seed of a split is `before`, the split's number, then `after`.
    """
    tests = [[] for _ in draws.blocks]
    for number, (split, training) in enumerate(zip(draws.splits, draws.training)):
        chosen = select_weights(*training, [*before, number, *after])
        for block in split:
            tests[block].append(chosen)
    return np.array(tests).swapaxes(0, 1)


def _seed_scores(seed: tuple[list[int], list[int]]) -> tuple[float, float]:
    """In-sample net profit factor and median CPCV path one, for a `before` and `after` of `_cpcv_weights`."""
    before, after = seed
    in_sample = _held(_draws, select_weights(*_draws.whole, [*before, 0, *after]))
    paths = [_hold(_draws.returns, _draws.blocks, path, _draws.rate) for path in _cpcv_weights(_draws, before, after)]
    return metrics.profit_factor(in_sample), float(np.median([metrics.profit_factor(p) for p in paths]))


def _cash_rules(returns: np.ndarray, rate: float, training: list[tuple], blocks: list[tuple[int, int]],
                weights: np.ndarray) -> dict:
    """The walk-forward as reported and with two rules that let it wait in cash.

    `training`, `blocks` and `weights` have one entry per refit. The training profit
    factor of a mix leaves out the cost of switching into it.
    """
    mix_pf = np.array([metrics.profit_factor(np.log1p((np.expm1(R) * w).sum(axis=1)))
                       for (R, _), w in zip(training, weights)])
    lost = mix_pf < 1
    profitable = [np.array([metrics.profit_factor(r) > 1 for r in R.T]) for R, _ in training]
    rules = {
        "As reported: always the best candidates": weights,
        "Cash when the chosen mix lost in training": np.where(lost[:, None], 0.0, weights),
        "Only candidates that made money in training": np.array(
            [select_weights(R, np.where(ok, counts, 0), _seed(number))
             for number, ((R, counts), ok) in enumerate(zip(training, profitable))]),
    }
    results = []
    for name, held in rules.items():
        net = _hold(returns, blocks, held, rate)
        results.append({"rule": name, "cash_refits": int(np.sum(held.sum(axis=1) == 0)),
                        "net_pf": metrics.profit_factor(net), "net_return": float(np.expm1(np.nansum(net))),
                        "psr": _psr(net)})
    return {"training_pf_of_chosen_mix": mix_pf, "refits_with_training_loss": int(lost.sum()), "results": results}


def _exposure(sims: list[Sim], blocks: list[tuple[int, int]], weights: np.ndarray) -> np.ndarray:
    """Share of the account in coins on each day of `blocks`, holding `weights[i]` of the candidates over `blocks[i]`."""
    invested = np.column_stack([np.minimum(sim.n_open / settings.MIN_SLOTS, 1) for sim in sims])
    return np.concatenate([(invested[first:last + 1] * w).sum(axis=1) for (first, last), w in zip(blocks, weights)])


def _drift_cost(sim: Sim, panel: Panel) -> np.ndarray:
    """Daily cost, close fill, of trading each held position back to its target weight after its price moved.

    An upper bound, because a trade for drift can offset one for a new target weight.
    """
    t0, t1, asset = (np.repeat(sim.trades[name], np.diff(sim.offsets)) for name in ("t0", "t1", "asset"))
    day = t0 + np.arange(len(t0)) - np.repeat(sim.offsets[:-1], np.diff(sim.offsets))
    kept = (day > t0) & (day < t1)          # sold on t1, so nothing to restore
    day, asset = day[kept], asset[kept]
    grown = panel.close[day, asset] / panel.close[day - 1, asset] / np.exp(sim.gross[day])
    moved = np.abs(grown - 1) / np.maximum(sim.n_open[day], settings.MIN_SLOTS)
    return sim.cost_rate * np.bincount(day, moved, minlength=len(panel.dates))


def _hold_with_drift(returns: np.ndarray, drift: np.ndarray, blocks: list[tuple[int, int]], weights: np.ndarray,
                     rate: float) -> np.ndarray:
    """`_hold`, less the candidates' own `drift` cost and that of restoring the candidate weights daily."""
    net = np.expm1(_hold(returns - drift, blocks, weights, rate))
    for (first, last), w in zip(blocks, weights):
        r = returns[first:last + 1]
        mix = (r * w).sum(axis=1, keepdims=True)
        net[first:last + 1] -= rate * (w * np.abs((1 + r) / (1 + mix) - 1)).sum(axis=1)
    return np.log1p(net)


def _drift_scores(sims: list[Sim], panel: Panel, draws: _Draws, cpcv_weights: np.ndarray,
                  walk_blocks: list[tuple[int, int]], walk_weights: np.ndarray) -> dict:
    """Net profit factors with the cost of price drift charged and the selection unchanged."""
    drift = np.column_stack([_drift_cost(sim, panel) for sim in sims])

    def scores(hold) -> dict:
        paths = [metrics.profit_factor(hold(draws.blocks, path)) for path in cpcv_weights]
        return {"cpcv_median_net_pf": float(np.median(paths)),
                "walk_forward_net_pf": metrics.profit_factor(hold(walk_blocks, walk_weights))}

    return {
        "default_candidate_cost_per_year": float(drift[draws.blocks[0][0]:, 0].mean() * 365),
        "positions_only": scores(lambda *held: _hold(draws.returns - drift, *held, draws.rate)),
        "positions_and_candidate_weights":
            scores(lambda *held: _hold_with_drift(draws.returns, drift, *held, draws.rate)),
    }


def diagnostics_after_result(panel: Panel, backtests: Backtests, workers: int = 4) -> dict:
    """Why CPCV scored above in-sample, how firm the CPCV gate is, and what cash rules and drift costs change.

    Added after the results were known. No gate uses it.
    """
    global _draws
    start, anchor = backtests.start, backtests.anchor
    sims = simulate_grid(panel)
    draws = _draws_of(sims, panel, start)
    all_four = np.array([cand.setups == settings.ALL_SETUPS for cand in settings.GRID])
    group_returns = [draws.returns[start:, group].mean(axis=1) for group in (all_four, ~all_four)]
    mixes = {share: np.where(all_four, share / all_four.sum(), (1 - share) / (~all_four).sum())
             for share in (0.0, 0.05, 0.10)}
    weights = _cpcv_weights(draws, [settings.SEED], [1])
    average = weights.mean(axis=(0, 1))

    def eligible(counts):       # candidates outside "all four" with enough training trades
        return int(np.sum(counts[~all_four] >= settings.MIN_TRADES))

    last = len(panel.dates) - 1
    refits = range(anchor, last + 1, settings.WF_STEP_DAYS)
    walk_blocks = [(i, min(i + settings.WF_STEP_DAYS - 1, last)) for i in refits]
    walk_training = [training_matrix(sims, panel, [(i, last)], embargo=0, start=i - settings.WF_TRAIN_DAYS)
                     for i in refits]

    _draws = draws
    try:
        with warnings.catch_warnings():
            # The parent's other threads are idle library pools, as in mcpt.run_mcpt
            warnings.filterwarnings("ignore", ".*multi-threaded", DeprecationWarning)
            with ProcessPoolExecutor(workers, multiprocessing.get_context("fork"),
                                     initializer=mcpt._start_worker, initargs=(os.getpid(),)) as pool:
                scores = list(pool.map(_seed_scores, [([settings.SEED], [k]) for k in OTHER_SEEDS]))
                review = list(pool.map(_seed_scores, [([REVIEW_SEED, k], []) for k in REVIEW_SEEDS]))
    finally:
        _draws = None

    return {
        "all_four_daily_swing_ratio": float(np.std(group_returns[0]) / np.std(group_returns[1])),
        "net_pf_by_all_four_share": {f"{share:.0%}": metrics.profit_factor(_held(draws, mix))
                                     for share, mix in mixes.items()},
        "all_four_share": {"in_sample": float(backtests.ensemble_weights[all_four].sum()),
                           "cpcv_mean": float(average[all_four].sum())},
        "net_pf_of_mean_cpcv_weights": metrics.profit_factor(_held(draws, average)),
        "cpcv_path_net_pf": {"before_anchor": [metrics.profit_factor(p[start:anchor]) for p in backtests.cpcv_paths],
                             "from_anchor": [metrics.profit_factor(p[anchor:]) for p in backtests.cpcv_paths]},
        "eligible_outside_all_four": {"walk_forward_refits": [eligible(counts) for _, counts in walk_training],
                                      "cpcv_splits": [eligible(counts) for _, counts in draws.training]},
        "other_seeds": {"seeds": f"[{settings.SEED}, split number, k] for k = {OTHER_SEEDS[0]} to {OTHER_SEEDS[-1]}",
                        "in_sample_net_pf": [score[0] for score in scores],
                        "cpcv_median_net_pf": [score[1] for score in scores]},
        "reviewer_seeds": {"seeds": f"[{REVIEW_SEED}, k, split number] for k = {REVIEW_SEEDS[0]} to {REVIEW_SEEDS[-1]}",
                           "cpcv_median_net_pf": [score[1] for score in review]},
        "walk_forward_cash_rules": _cash_rules(draws.returns, draws.rate, walk_training, walk_blocks,
                                               backtests.walk_weights),
        "walk_forward_mean_exposure": float(_exposure(sims, walk_blocks, backtests.walk_weights).mean()),
        "price_drift_cost": _drift_scores(sims, panel, draws, weights, walk_blocks, backtests.walk_weights),
    }


def cash_table(diagnostics: dict) -> pd.DataFrame:
    """The walk-forward with and without the cash rules, formatted for display."""
    table = pd.DataFrame(diagnostics["walk_forward_cash_rules"]["results"])
    return pd.DataFrame({"Rule": table["rule"], "Refits in cash": table["cash_refits"],
                         "Net PF": table["net_pf"].map("{:.3f}".format),
                         "Net return": table["net_return"].map("{:+.1%}".format),
                         "PSR": table["psr"].map("{:.3f}".format)})


def seed_table(backtests: Backtests, diagnostics: dict) -> pd.DataFrame:
    """The two scores with the frozen seed and over the other seeds, formatted for display."""
    seeds, limit = diagnostics["other_seeds"], settings.GATES["cpcv_median_pf"]
    rows = []
    for name, row, key in (("In-sample ensemble", "Selected ensemble, in-sample", "in_sample_net_pf"),
                           ("Median CPCV path", "CPCV, median of 9 paths", "cpcv_median_net_pf")):
        other = np.array(seeds[key])
        rows.append((name, backtests.rows.loc[row, "net_pf"], other.min(), np.median(other), other.max(),
                     f"{np.sum(~(other > limit))} of {len(other)}"))
    table = pd.DataFrame(rows, columns=["Net profit factor", "This test", "Lowest", "Median", "Highest",
                                        "Seeds at or below 1"])
    return table.map(lambda v: v if isinstance(v, str) else f"{v:.3f}")


# --- data description --------------------------------------------------------

def members_per_year(panel: Panel) -> pd.DataFrame:
    """Smallest and largest monthly universe of each year."""
    counts = pd.Series(panel.member.sum(axis=1), index=panel.dates)
    monthly = counts[counts.index.day == 1]
    years = monthly.groupby(monthly.index.year).agg(["min", "max"]).rename_axis("Year").reset_index()
    return years.rename(columns={"min": "Fewest coins", "max": "Most coins"})


def data_events(panel: Panel) -> dict[str, pd.DataFrame]:
    """Reused tickers, redenominations and counts of filled bars, from the panel's quality report."""
    report = qa_report(panel)
    report["Date"] = report["date"].dt.strftime("%Y-%m-%d")
    kinds = {kind: rows for kind, rows in report.groupby("kind")}
    empty = report.iloc[:0]
    splits, units = kinds.get("split", empty), kinds.get("redenomination", empty)
    flat = kinds.get("carried", empty)
    return {
        "splits": pd.DataFrame({"Ticker": splits["name"].str.partition("#")[0], "New coin starts": splits["Date"],
                                "Days missing before it": splits["value"].astype(int)}),
        "redenominations": pd.DataFrame({"Coin": units["name"], "Date": units["Date"],
                                         "Earlier prices multiplied by":
                                             [f"{10.0 ** k:g}" for k in units["value"]]}),
        "flat_bars": flat.groupby("name").size().rename("Bars").rename_axis("Coin").reset_index(),
    }


def delisted_count(panel: Panel) -> int:
    """Tickers whose last bar is before the end of the data."""
    last = pd.Series(np.isfinite(panel.close[-1]), index=[name.partition("#")[0] for name in panel.names])
    return int((~last.groupby(level=0).any()).sum())


def return_correlations(panel: Panel, names: list[str], start: int) -> pd.DataFrame:
    """Correlations of daily log close returns after `start`, over the days each pair shares."""
    columns = [panel.names.index(name) for name in names]
    returns = np.diff(np.log(panel.close[start:, columns]), axis=0)
    return pd.DataFrame(returns, columns=names).corr()


def correlation_shift(panel: Panel, shuffled: Panel, year: int) -> tuple[int, float, float]:
    """Coins trading all of `year`, their mean pairwise correlation, and its mean absolute change."""
    rows = np.flatnonzero(panel.dates.year == year)
    rows = np.r_[rows[0] - 1, rows]
    whole = np.isfinite(panel.close[rows]).all(axis=0)
    real, other = (np.corrcoef(np.diff(np.log(p.close[np.ix_(rows, whole)]), axis=0), rowvar=False)
                   for p in (panel, shuffled))
    pairs = np.triu_indices(whole.sum(), 1)
    return int(whole.sum()), float(real[pairs].mean()), float(np.abs(real - other)[pairs].mean())


# --- tables ------------------------------------------------------------------

def _text(value: float, form: str) -> str:
    return "n/a" if pd.isna(value) else format(value, form)


def candidate_table(backtests: Backtests) -> pd.DataFrame:
    """All candidates, best DSR first, formatted for display."""
    table = backtests.candidates.assign(
        in_sample=backtests.ensemble_weights, walk=backtests.walk_weights.mean(axis=0))
    table = table.sort_values("dsr", ascending=False, kind="stable", na_position="last")
    clears = (table["psr"] >= settings.GATES["psr"]) & (table["dsr"] >= settings.GATES["dsr"])
    return pd.DataFrame({
        "#": table.index + 1, "Setups": table["setups"], "Min surge": table["surge_min"].map("{:.0%}".format),
        "Tight days": table["consol_days"], "Min RVOL": table["rvol"], "Trades": table["trades"].map("{:,}".format),
        **_measure_columns(table), "Clears PSR and DSR": np.where(clears, "yes", "no"),
        "Weight, in-sample": table["in_sample"].map("{:.0%}".format),
        "Mean weight, walk-forward": table["walk"].map("{:.0%}".format)})


def _measure_columns(table: pd.DataFrame) -> dict[str, pd.Series]:
    forms = {"psr": ("PSR", ".3f"), "dsr": ("DSR", ".3f"), "net_pf": ("Net PF", ".3f"),
             "gross_pf": ("Gross PF", ".3f"),
             "net_return": ("Net return", "+.1%"), "max_drawdown": ("Max drawdown", ".1%")}
    return {title: table[name].map(lambda v, form=form: _text(v, form)) for name, (title, form) in forms.items()}


def permutation_table(test: PermutationTest) -> pd.DataFrame:
    """Real scores beside the spread of the permuted ones, formatted for display."""
    rows = []
    for column, name, form in (("net_pf", "Net profit factor", ".3f"), ("gross_pf", "Gross profit factor", ".3f"),
                               ("n_trades", "Trades per candidate", ",.0f")):
        low, middle, high = np.nanquantile(test.permuted[column], [0.05, 0.5, 0.95])
        p = "" if column == "n_trades" else f"{test.p(column):.4f}"
        rows.append((name, _text(test.real[column], form), f"{middle:{form}}", f"{low:{form}} to {high:{form}}", p))
    return pd.DataFrame(rows, columns=["", "Real", "Shuffled, median", "Shuffled, middle 90%", "p-value"])


def summary_table(backtests: Backtests) -> pd.DataFrame:
    """The rows below the candidates, formatted for display."""
    return pd.DataFrame({"Result": backtests.rows.index, **_measure_columns(backtests.rows)})


def verdict_table(backtests: Backtests, gates: pd.DataFrame) -> pd.DataFrame:
    """The strategy in one row: the walk-forward with close fills, the grid's PBO and the verdict."""
    row = _measure_columns(backtests.rows.loc[["Walk-forward, close fill"]])
    return pd.DataFrame({"PSR": row["PSR"], "DSR": row["DSR"], "PBO": f"{backtests.pbo:.3f}",
                         "Net PF": row["Net PF"], "Max drawdown": row["Max drawdown"], "Verdict": verdict(gates)})


def gate_table(gates: pd.DataFrame) -> pd.DataFrame:
    """The gates, formatted for display."""
    return pd.DataFrame({
        "Gate": gates["gate"].map(GATE_NAMES), "Value": gates["value"].map(lambda v: _text(v, ".4f")),
        "Needed": [f"{SIGNS[RULES[gate][0]]} {limit:g}" for gate, limit in zip(gates["gate"], gates["threshold"])],
        "Result": np.where(gates["passed"], "pass", "FAIL")})


# --- summary file ------------------------------------------------------------

def _plain(value):
    """`value` with NaN as None and numpy numbers as Python ones."""
    if isinstance(value, dict):
        return {key: _plain(v) for key, v in value.items()}
    if isinstance(value, (list, np.ndarray)):
        return [_plain(v) for v in value]
    if isinstance(value, np.generic):
        value = value.item()
    return None if isinstance(value, float) and np.isnan(value) else value


def write_summary(backtests: Backtests, tests: dict[str, PermutationTest], diagnostics: dict,
                  path: Path = SUMMARY_PATH) -> None:
    """Write the gates, tables and all permuted scores as JSON, one line per top-level key."""
    inputs = gate_inputs(backtests, tests)
    gates = evaluate_gates(inputs)
    summary = {
        "verdict": verdict(gates),
        "gate_inputs": inputs,
        "thresholds": settings.GATES,
        "gates": gates.to_dict("records"),
        "summary_rows": [{"name": name, **row} for name, row in backtests.rows.to_dict("index").items()],
        "candidates": backtests.candidates.to_dict("records"),
        "permutation_tests": {mode: {"real": test.real, "permuted": test.permuted.to_dict("list")}
                              for mode, test in tests.items()},
        "diagnostics_after_result": diagnostics,
    }
    lines = [f"{json.dumps(key)}: {json.dumps(_plain(value), allow_nan=False)}" for key, value in summary.items()]
    path.write_text("{\n" + ",\n".join(lines) + "\n}\n", encoding="utf-8")
