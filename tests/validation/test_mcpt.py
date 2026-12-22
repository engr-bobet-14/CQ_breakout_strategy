import json
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import numba
import numpy as np
import pandas as pd
import pytest
from conftest import panel_of

from validation import mcpt, settings
from validation.mcpt import quasi_p, run_mcpt, score
from validation.permute import apply_orders, draw_orders
from validation.selection import simulate_grid

ROOT = Path(__file__).resolve().parents[2]
ANCHOR = 800        # bar of the walk-forward anchor in the small panel


@pytest.fixture(scope="module")
def panel(synth):
    return panel_of(*[synth(i, 1200) for i in range(10)])


@pytest.fixture
def small(panel, monkeypatch):
    """The small panel, with the settings' dates moved inside it."""
    monkeypatch.setattr(settings, "EVAL_START", str(panel.dates[120].date()))
    monkeypatch.setattr(settings, "WF_ANCHOR", str(panel.dates[ANCHOR].date()))
    return panel


def results_file(out):
    [path] = out.glob("*.jsonl")
    return path


def test_quasi_p():
    assert quasi_p(2.0, np.array([1.0, 1.5, 2.0, 3.0])) == pytest.approx(3 / 5)
    assert quasi_p(9.0, np.ones(999)) == pytest.approx(0.001)


def test_nan_scores_do_not_help_the_strategy():
    assert quasi_p(np.nan, np.ones(9)) == 1.0
    assert quasi_p(2.0, np.array([np.nan, 1.0, 1.0])) == pytest.approx(2 / 4)


def test_resume_equals_uninterrupted(small, tmp_path):
    a = run_mcpt(small, "is", n=6, workers=2, out=tmp_path / "a")
    run_mcpt(small, "is", n=3, workers=2, out=tmp_path / "b")
    b = run_mcpt(small, "is", n=6, workers=2, out=tmp_path / "b")
    pd.testing.assert_frame_equal(a, b)


@pytest.mark.parametrize("mode, row", [("is", 120), ("wf", ANCHOR)])
def test_permutation_i_is_scored_from_its_own_seed(small, tmp_path, mode, row):
    rows = run_mcpt(small, mode, n=2, workers=2, out=tmp_path)
    assert list(rows.index) == [1, 2]
    assert list(rows.columns) == ["net_pf", "gross_pf", "n_trades"]
    assert np.isfinite(rows.to_numpy()).all()
    orders = draw_orders(small.dates, row, np.random.default_rng([settings.SEED, 2]))
    assert rows.loc[2].to_dict() == score(apply_orders(small, *orders, row), mode)


@pytest.mark.parametrize("mode, row", [("is", 120), ("wf", ANCHOR)])
def test_score(small, mode, row):
    result = score(small, mode)
    entered = [np.sum(sim.trades["t0"] >= row) for sim in simulate_grid(small)]
    assert result["n_trades"] == np.mean(entered)
    assert 0 < result["net_pf"] < result["gross_pf"]        # costs only take away


def test_unknown_mode(small, tmp_path):
    with pytest.raises(ValueError, match="mode"):
        score(small, "oos")
    with pytest.raises(ValueError, match="mode"):
        run_mcpt(small, "oos", n=1, out=tmp_path)


@pytest.mark.parametrize("cut", [1, 20])
def test_a_line_cut_by_a_kill_is_recomputed(small, tmp_path, cut):
    whole = run_mcpt(small, "is", n=4, workers=2, out=tmp_path)
    path = results_file(tmp_path)
    path.write_bytes(path.read_bytes()[:-cut])
    pd.testing.assert_frame_equal(run_mcpt(small, "is", n=4, workers=2, out=tmp_path), whole)
    lines = path.read_text().splitlines()
    assert sorted(json.loads(line)["i"] for line in lines) == [1, 2, 3, 4]


def test_finished_permutations_are_not_recomputed(small, tmp_path, monkeypatch):
    first = run_mcpt(small, "is", n=3, workers=2, out=tmp_path)
    monkeypatch.setattr(mcpt, "score", lambda *_: pytest.fail("recomputed"))
    pd.testing.assert_frame_equal(run_mcpt(small, "is", n=3, workers=2, out=tmp_path), first)


def test_worker_count_does_not_change_results(small, tmp_path):
    one = run_mcpt(small, "wf", n=4, workers=1, out=tmp_path / "one")
    four = run_mcpt(small, "wf", n=4, workers=4, out=tmp_path / "four")
    pd.testing.assert_frame_equal(one, four)
    assert results_file(tmp_path / "one").name == results_file(tmp_path / "four").name


def test_scores_survive_the_file_exactly(small, tmp_path, monkeypatch):
    values = {"net_pf": float("nan"), "gross_pf": 0.1 + 0.2, "n_trades": np.float64(1 / 3)}
    monkeypatch.setattr(mcpt, "score", lambda *_: values)
    run_mcpt(small, "is", n=1, workers=1, out=tmp_path)
    row = run_mcpt(small, "is", n=1, workers=1, out=tmp_path).loc[1]
    assert np.isnan(row["net_pf"])
    assert (row["gross_pf"], row["n_trades"]) == (0.1 + 0.2, 1 / 3)


def _fail():
    raise ZeroDivisionError("boom")


@pytest.mark.parametrize("failure", [_fail, lambda: os._exit(1)], ids=["raises", "dies"])
def test_a_failing_worker_stops_the_run(small, tmp_path, monkeypatch, failure):
    monkeypatch.setattr(mcpt, "score", lambda *_: failure())
    with pytest.raises(RuntimeError, match=r"permutation \d+ failed"):
        run_mcpt(small, "is", n=3, workers=2, out=tmp_path)
    assert results_file(tmp_path).read_text() == ""


def test_workers_have_one_thread_each(small, tmp_path, monkeypatch):
    def threads(*_):
        blas = [get() for get in mcpt._openblas_functions("get")]
        return {"net_pf": float(numba.get_num_threads()), "gross_pf": float(max(blas)),
                "n_trades": float(len(blas))}
    monkeypatch.setattr(mcpt, "score", threads)
    row = run_mcpt(small, "is", n=1, workers=1, out=tmp_path).loc[1]
    assert (row["net_pf"], row["gross_pf"]) == (1, 1)
    assert row["n_trades"] >= 1


def test_cache_key(small, monkeypatch):
    key = mcpt.cache_key(small, "is")
    assert mcpt.cache_key(replace(small), "is") == key
    assert mcpt.cache_key(small, "wf") != key
    assert mcpt.cache_key(replace(small, names=small.names[::-1]), "is") != key
    assert mcpt.cache_key(replace(small, dates=small.dates + pd.Timedelta("1D")), "is") != key
    for field in ("open", "high", "low", "close", "volume", "quote_volume", "member"):
        values = getattr(small, field).copy()
        values[-1, -1] = 0
        assert mcpt.cache_key(replace(small, **{field: values}), "is") != key, field

    monkeypatch.setattr(settings, "N_PERMUTATIONS", 5)
    assert mcpt.cache_key(small, "is") == key
    monkeypatch.setattr(settings, "MIN_TRADES", settings.MIN_TRADES + 1)
    assert mcpt.cache_key(small, "is") != key


def test_cache_key_is_the_same_in_another_process():
    code = ("from conftest import _synth, panel_of\n"
            "from validation import mcpt\n"
            "print(mcpt.cache_key(panel_of(_synth(0, 50)), 'is'))")
    keys = {subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True,
                           env=dict(os.environ, PYTHONHASHSEED=seed,
                                    PYTHONPATH=f"{ROOT}{os.pathsep}{ROOT / 'tests'}")).stdout
            for seed in ("1", "2", "3")}
    assert len(keys) == 1


def test_cache_key_covers_every_module_that_scoring_imports():
    code = ("import sys, validation.mcpt\n"
            "for m in list(sys.modules.values()):\n"
            "    if getattr(m, '__file__', None): print(m.__file__)")
    loaded = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True,
                            text=True, check=True).stdout.split("\n")
    ours = {Path(f).resolve() for f in loaded if f}
    ours = {f for f in ours if f.is_relative_to(ROOT) and ".venv" not in f.parts}
    ours.discard(ROOT / "validation" / "__init__.py")
    hashed = set(mcpt.source_files())
    assert ours <= hashed, ours - hashed
    assert {ROOT / "config.json", ROOT / "strategies" / "breakout.py",
            ROOT / "indicators" / "volume.py"} <= hashed


def test_cache_key_changes_with_the_source(small, tmp_path, monkeypatch):
    source = tmp_path / "config.json"
    source.write_text("1")
    monkeypatch.setattr(mcpt, "source_files", lambda: [source])
    monkeypatch.setattr(mcpt, "ROOT", tmp_path)
    key = mcpt.cache_key(small, "is")
    source.write_text("2")
    assert mcpt.cache_key(small, "is") != key


def test_cli_stores_the_real_score_and_prints_no_score(small, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(mcpt, "load_panel", lambda: small)
    mcpt.main(["is", "--n", "3", "--workers", "2", "--out", str(tmp_path)])
    printed = capsys.readouterr().out
    [real] = tmp_path.glob("*.json")
    assert real.stem == results_file(tmp_path).stem + "-real"
    assert json.loads(real.read_text()) == score(small, "is")
    assert "3/3" in printed
    rows = run_mcpt(small, "is", n=3, workers=2, out=tmp_path)
    for value in [*score(small, "is").values(), *rows.to_numpy().ravel()]:
        assert f"{value:.3f}"[:5] not in printed
