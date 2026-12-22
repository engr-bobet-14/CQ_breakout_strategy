"""Everything the validation notebook shows: real-data backtests, tables and the summary file.

Nothing here is part of a permutation score, so editing it keeps the finished permutations.
"""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from validation import mcpt, metrics, settings, universe
from validation.gates import RULES, evaluate_gates, verdict
from validation.kernel import simulate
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


def write_summary(backtests: Backtests, tests: dict[str, PermutationTest], path: Path = SUMMARY_PATH) -> None:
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
    }
    lines = [f"{json.dumps(key)}: {json.dumps(_plain(value), allow_nan=False)}" for key, value in summary.items()]
    path.write_text("{\n" + ",\n".join(lines) + "\n}\n", encoding="utf-8")
