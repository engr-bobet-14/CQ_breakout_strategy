"""Monte Carlo permutation tests of the whole selection process, in parallel and resumable.

Permutation i shuffles the bars after the first scored day with the generator
`default_rng([SEED, i])`, reruns every candidate and the selection, and scores
the choice as the real data is scored. Each finished permutation is appended to
`<mode>-<key>.jsonl`, where the key hashes everything that can change a score,
so a killed run continues where it stopped and stale rows are never reused.

`python -m validation.mcpt {is,wf} --n 1000` runs one test. It prints progress
only; the real score goes to `<mode>-<key>-real.json`.
"""

import argparse
import ctypes
import hashlib
import json
import multiprocessing
import os
import time
import warnings
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, fields, is_dataclass
from pathlib import Path

import numba
import numpy as np
import pandas as pd

from validation import settings
from validation.metrics import profit_factor
from validation.panel import Panel, load_panel
from validation.permute import apply_orders, draw_orders
from validation.selection import (_cost_rate, _hold, _seed, select_weights, simulate_grid,
                                  training_matrix, walk_forward)

MODES = ("is", "wf")
COLUMNS = ("net_pf", "gross_pf", "n_trades")
ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = settings.CACHE_DIR / "mcpt"
# The validation modules that take part in a score. Modules that only report
# results are left out, so that editing one keeps the finished permutations.
SCORING_MODULES = ("kernel", "mcpt", "metrics", "panel", "permute", "selection", "settings", "universe")
# Settings that cannot change a score: the number of permutations and file locations
UNHASHED_SETTINGS = ("N_PERMUTATIONS", "CACHE_DIR", "KLINES_DIR")

_panel: Panel | None = None         # the real panel, which forked workers inherit


def _first_row(panel: Panel, mode: str) -> int:
    """The first scored bar, which is also where shuffling starts."""
    if mode not in MODES:
        raise ValueError(f"unknown mode {mode!r}")
    day = settings.EVAL_START if mode == "is" else settings.WF_ANCHOR
    return panel.dates.get_loc(pd.Timestamp(day, tz=panel.dates.tz))


def score(panel: Panel, mode: str) -> dict:
    """Run the selection on `panel` and score what it chose.

    "is" selects once and scores on the same days, from EVAL_START on. "wf" walks
    forward from WF_ANCHOR and scores the days from there on. `n_trades` is the
    mean over the candidates of the trades entered in the scored days.
    """
    start = _first_row(panel, mode)
    sims = simulate_grid(panel)
    if mode == "is":
        R, counts = training_matrix(sims, panel, [], start=start)
        weights = select_weights(R, counts, _seed(0))[None]
        blocks = [(start, len(panel.dates) - 1)]
        net, gross = (
            _hold(np.expm1(np.column_stack([getattr(sim, field) for sim in sims])), blocks, weights, rate)
            for field, rate in (("net", _cost_rate(sims)), ("gross", 0.0)))
    else:
        result = walk_forward(sims, panel, start)
        net, gross = result.net, result.gross
    trades = [np.sum(sim.trades["t0"] >= start) for sim in sims]
    return {"net_pf": profit_factor(net), "gross_pf": profit_factor(gross),
            "n_trades": float(np.mean(trades))}


def quasi_p(real: float, permuted: np.ndarray) -> float:
    """(1 + permutations at least as good as the real score) / (1 + permutations).

    An undefined (NaN) real score gives 1, and an undefined permuted score counts
    as beating the real one.
    """
    if np.isnan(real):
        return 1.0
    return float((1 + np.sum(~(np.asarray(permuted) < real))) / (1 + len(permuted)))


# --- cache key ---------------------------------------------------------------

def source_files() -> list[Path]:
    """The code and configuration that a score depends on."""
    return [*(ROOT / "validation" / f"{name}.py" for name in SCORING_MODULES),
            ROOT / "strategies" / "breakout.py", *sorted((ROOT / "indicators").glob("*.py")),
            ROOT / "config.json", ROOT / "config_loader.py"]


def _canonical(value):
    """`value` in a form whose repr is the same in every process."""
    if is_dataclass(value):
        return _canonical(asdict(value))
    if isinstance(value, dict):
        return sorted((key, _canonical(v)) for key, v in value.items())
    if isinstance(value, (set, frozenset)):
        return sorted(repr(_canonical(v)) for v in value)
    if isinstance(value, (list, tuple)):
        return [_canonical(v) for v in value]
    return value


def cache_key(panel: Panel, mode: str) -> str:
    """Hash of the mode, settings, panel, code and configuration, and numerical libraries."""
    digest = hashlib.sha256()

    def add(label: str, data: bytes) -> None:
        digest.update(f"{label}:{len(data)}:".encode())
        digest.update(data)

    add("mode", mode.encode())
    live = {name: value for name, value in vars(settings).items()
            if name.isupper() and name not in UNHASHED_SETTINGS}
    add("settings", repr(_canonical(live)).encode())
    add("libraries", f"{np.__version__} {pd.__version__} {numba.__version__}".encode())
    for field in fields(panel):
        value = getattr(panel, field.name)
        if isinstance(value, np.ndarray):
            add(f"{field.name} {value.dtype} {value.shape}", value.tobytes())
    add(f"dates {panel.dates.dtype}", panel.dates.asi8.tobytes())
    add("names", json.dumps(panel.names).encode())
    for path in source_files():
        add(path.relative_to(ROOT).as_posix(), path.read_bytes())
    return digest.hexdigest()[:16]


# --- workers -----------------------------------------------------------------

def _openblas_functions(action: str) -> list:
    """The `action` ("set" or "get") thread-count function of every loaded OpenBLAS.

    numpy and scipy each bring their own, with their own symbol names.
    """
    maps = Path("/proc/self/maps")
    if not maps.exists():
        return []
    libraries = {line.split()[-1] for line in maps.read_text().splitlines() if "openblas" in line}
    names = [f"{prefix}openblas_{action}_num_threads{suffix}"
             for prefix in ("scipy_", "") for suffix in ("64_", "")]
    return [getattr(library, name) for library in map(ctypes.CDLL, sorted(libraries))
            for name in names if hasattr(library, name)]


def _start_worker(parent: int) -> None:
    for set_threads in _openblas_functions("set"):
        set_threads(1)
    numba.set_num_threads(1)
    # A worker waiting for work would outlive a killed parent, holding its memory
    if hasattr(ctypes.CDLL(None), "prctl"):
        ctypes.CDLL(None).prctl(1, 9)       # PR_SET_PDEATHSIG, SIGKILL
        if os.getppid() != parent:
            os._exit(1)


def _permutation(i: int, mode: str) -> dict:
    start = _first_row(_panel, mode)
    orders = draw_orders(_panel.dates, start, np.random.default_rng([settings.SEED, i]))
    result = score(apply_orders(_panel, *orders, start), mode)
    return {column: float(result[column]) for column in COLUMNS}


# --- runner ------------------------------------------------------------------

def _read_rows(path: Path) -> tuple[dict[int, dict], int]:
    """Finished rows by permutation number, and the length of the file that holds them.

    A kill can cut the last line short. A line counts only once its newline is there.
    """
    data = path.read_bytes() if path.exists() else b""
    end = data.rfind(b"\n") + 1
    rows = [json.loads(line) for line in data[:end].splitlines()]
    return {row.pop("i"): row for row in rows}, end


def run_mcpt(panel: Panel, mode: str, n: int = settings.N_PERMUTATIONS, workers: int = 4,
             out: Path = OUT_DIR, progress: Callable[[int, int], None] | None = None) -> pd.DataFrame:
    """Scores of permutations 1 to `n`, computing those that `out` does not hold yet.

    `progress(done, total)` is called after each permutation computed. An error in a
    worker stops the run; the rows finished before it are kept.
    """
    global _panel
    _first_row(panel, mode)             # fail on a bad mode or date before any work
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{mode}-{cache_key(panel, mode)}.jsonl"
    rows, length = _read_rows(path)
    todo = [i for i in range(1, n + 1) if i not in rows]

    if todo:
        _panel = panel
        pool = ProcessPoolExecutor(min(workers, len(todo)), multiprocessing.get_context("fork"),
                                   initializer=_start_worker, initargs=(os.getpid(),))
        try:
            with path.open("a") as file:
                file.truncate(length)       # drop a cut line, so the next one starts clean
                with warnings.catch_warnings():
                    # The workers are forked here. The parent's other threads are the idle
                    # pools of numerical libraries, which the workers do not wait on.
                    warnings.filterwarnings("ignore", ".*multi-threaded", DeprecationWarning)
                    futures = {pool.submit(_permutation, i, mode): i for i in todo}
                for count, future in enumerate(as_completed(futures), n - len(todo) + 1):
                    i = futures[future]
                    try:
                        rows[i] = future.result()
                    except Exception as error:
                        raise RuntimeError(f"permutation {i} failed: {error!r}") from error
                    file.write(json.dumps({"i": i, **rows[i]}) + "\n")
                    file.flush()
                    if progress:
                        progress(count, n)
        finally:
            pool.shutdown(cancel_futures=True)
            _panel = None

    numbers = pd.Index(range(1, n + 1), name="permutation")
    return pd.DataFrame([rows[i] for i in numbers], index=numbers, columns=list(COLUMNS), dtype=float)


def _store_real(panel: Panel, mode: str, out: Path) -> Path:
    """Write the real data's score beside the permutations, unless it is there."""
    path = out / f"{mode}-{cache_key(panel, mode)}-real.json"
    if not path.exists():
        out.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(".tmp")
        partial.write_text(json.dumps(score(panel, mode)) + "\n")
        partial.replace(path)
    return path


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Monte Carlo permutation test. Prints no scores.")
    parser.add_argument("mode", choices=MODES)
    parser.add_argument("--n", type=int, default=settings.N_PERMUTATIONS)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out", type=Path, default=OUT_DIR)
    args = parser.parse_args(argv)

    began = time.perf_counter()
    panel = load_panel()
    real = _store_real(panel, args.mode, args.out)
    print(f"{args.mode}: panel and real score ready after {time.perf_counter() - began:.0f} s, "
          f"stored in {real}", flush=True)

    started, computed = time.perf_counter(), 0

    def report(done: int, total: int) -> None:
        nonlocal computed
        computed += 1
        if computed % max(total // 100, 1) == 0 or done == total:
            elapsed = time.perf_counter() - started
            print(f"{args.mode}: {done}/{total} done, {elapsed:.0f} s elapsed, "
                  f"{elapsed / computed:.2f} s per permutation, "
                  f"{(total - done) * elapsed / computed / 60:.1f} min left", flush=True)

    run_mcpt(panel, args.mode, args.n, args.workers, args.out, progress=report)
    print(f"{args.mode}: {args.n} permutations complete, {computed} computed now in "
          f"{time.perf_counter() - started:.0f} s", flush=True)


if __name__ == "__main__":
    main()
