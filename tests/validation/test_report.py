import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from conftest import panel_of

from validation import mcpt, metrics, report, settings, universe


@pytest.fixture
def small(synth, monkeypatch, tmp_path):
    """A small panel with the settings' dates moved inside it and an empty results cache."""
    panel = panel_of(*[synth(i, 1000) for i in range(6)])
    monkeypatch.setattr(settings, "EVAL_START", str(panel.dates[100].date()))
    monkeypatch.setattr(settings, "WF_ANCHOR", str(panel.dates[840].date()))
    monkeypatch.setattr(settings, "N_PERMUTATIONS", 2)
    monkeypatch.setattr(mcpt, "OUT_DIR", tmp_path)
    return panel


def test_missing_data_names_the_command(monkeypatch):
    monkeypatch.setattr(universe, "read_manifest", dict)
    with pytest.raises(report.MissingCache, match="python -m validation.universe"):
        report.load_data()


def test_missing_permutations_are_not_computed(small, tmp_path):
    mcpt.run_mcpt(small, "is", n=1, workers=1, out=tmp_path)
    with pytest.raises(report.MissingCache, match="1 permutations.*python -m validation.mcpt is"):
        report.load_permutation_test(small, "is")
    [rows] = tmp_path.glob("*.jsonl")
    assert len(rows.read_text().splitlines()) == 1


def test_backtests_agree_with_the_permutation_scores(small, tmp_path):
    result = report.run_backtests(small)
    for mode, net, gross in (("is", result.ensemble_net, result.ensemble_gross),
                             ("wf", result.walk_net, result.walk_gross)):
        real = mcpt.score(small, mode)
        assert metrics.profit_factor(net) == real["net_pf"]
        assert metrics.profit_factor(gross) == real["gross_pf"]
    assert len(result.candidates) == settings.N_TRIALS
    paths = [metrics.profit_factor(path) for path in result.cpcv_paths]
    assert result.rows.loc["CPCV, median of 9 paths", "net_pf"] == np.median(paths)


def test_seed_check_with_the_frozen_seed_gives_the_results(small, monkeypatch):
    monkeypatch.setattr(report, "OTHER_SEEDS", range(1, 3))
    result = report.run_backtests(small)
    checks = report.diagnostics_after_result(small, result, workers=2)
    seeds = checks["other_seeds"]
    assert seeds["in_sample_net_pf"][0] == result.rows.loc["Selected ensemble, in-sample", "net_pf"]
    assert seeds["cpcv_median_net_pf"][0] == result.rows.loc["CPCV, median of 9 paths", "net_pf"]
    assert len(seeds["cpcv_median_net_pf"]) == 2
    paths = checks["cpcv_path_net_pf"]["from_anchor"]
    assert paths == [metrics.profit_factor(p[result.anchor:]) for p in result.cpcv_paths]


@pytest.mark.parametrize("fills, worse", [((1.2, 1.1), 1.1), ((1.1, 1.2), 1.1),
                                          ((np.nan, 1.2), np.nan), ((1.2, np.nan), np.nan)])
def test_walk_forward_gate_uses_the_worse_fill(fills, worse):
    rows = pd.DataFrame({"psr": 0.5, "dsr": 0.4, "net_pf": [1.3, *fills]},
                        index=["CPCV, median of 9 paths", "Walk-forward, close fill",
                               "Walk-forward, next-open fill"])
    test = report.PermutationTest({"net_pf": 2.0}, pd.DataFrame({"net_pf": [1.0, 1.0, 1.0]}))
    inputs = report.gate_inputs(SimpleNamespace(rows=rows, pbo=0.1), {"is": test, "wf": test})
    np.testing.assert_equal(inputs["wf_net_pf"], worse)
    assert (inputs["cpcv_median_pf"], inputs["is_mcpt_p"]) == (1.3, 0.25)


def test_summary_file_is_plain_json(tmp_path):
    row = {"psr": 0.5, "dsr": np.nan, "net_pf": 1.0}
    names = ["CPCV, median of 9 paths", "Walk-forward, close fill", "Walk-forward, next-open fill"]
    backtests = SimpleNamespace(rows=pd.DataFrame([row] * 3, index=names), pbo=0.1,
                                candidates=pd.DataFrame([{"trades": 3, **row}]))
    test = report.PermutationTest({"net_pf": 2.0}, pd.DataFrame({"net_pf": [1.0, np.nan]}))
    report.write_summary(backtests, {"is": test, "wf": test}, {"score": np.nan}, tmp_path / "s.json")
    summary = json.loads((tmp_path / "s.json").read_text(), parse_constant=pytest.fail)
    assert summary["verdict"] == "REJECT"
    assert summary["gate_inputs"]["dsr"] is None
    assert summary["diagnostics_after_result"] == {"score": None}
    assert summary["permutation_tests"]["is"]["permuted"]["net_pf"] == [1.0, None]
