import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from conftest import panel_of

from validation import mcpt, metrics, report, settings, universe
from validation.kernel import TRADE_DTYPE, Sim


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
    monkeypatch.setattr(report, "REVIEW_SEEDS", range(2))
    result = report.run_backtests(small)
    checks = report.diagnostics_after_result(small, result, workers=2)
    seeds = checks["other_seeds"]
    assert seeds["in_sample_net_pf"][0] == result.rows.loc["Selected ensemble, in-sample", "net_pf"]
    assert seeds["cpcv_median_net_pf"][0] == result.rows.loc["CPCV, median of 9 paths", "net_pf"]
    assert len(seeds["cpcv_median_net_pf"]) == 2
    paths = checks["cpcv_path_net_pf"]["from_anchor"]
    assert paths == [metrics.profit_factor(p[result.anchor:]) for p in result.cpcv_paths]
    assert len(checks["reviewer_seeds"]["cpcv_median_net_pf"]) == 2

    # The first cash rule is the reported walk-forward, and charging for drift can only cost money
    reported = checks["walk_forward_cash_rules"]["results"][0]
    walk = result.rows.loc["Walk-forward, close fill"]
    assert [reported[name] for name in ("net_pf", "net_return", "psr")] == list(walk[["net_pf", "net_return", "psr"]])
    drift = checks["price_drift_cost"]
    for name, free in (("walk_forward_net_pf", walk["net_pf"]),
                       ("cpcv_median_net_pf", result.rows.loc["CPCV, median of 9 paths", "net_pf"])):
        assert free > drift["positions_only"][name] > drift["positions_and_candidate_weights"][name]


def test_cash_rules():
    """Refit 1: the losing candidate was chosen. Refit 2: a winning one. Refit 3: every candidate lost."""
    up, down = np.tile([0.02, -0.01], 100), np.tile([0.01, -0.02], 100)
    counts = np.array([99, 99])
    training = [(np.column_stack([up, down]), counts)] * 2 + [(np.column_stack([down, down]), counts)]
    chosen = np.array([[0.0, 1.0], [1.0, 0.0], [1.0, 0.0]])
    returns = np.array([[0.1, -0.1]] * 6)
    out = report._cash_rules(returns, 0.01, training, [(0, 1), (2, 3), (4, 5)], chosen)
    assert out["refits_with_training_loss"] == 2
    np.testing.assert_allclose(out["training_pf_of_chosen_mix"], [0.5, 2, 0.5])
    reported, cash, winners = out["results"]
    assert [r["cash_refits"] for r in out["results"]] == [0, 2, 1]
    # Cash earns nothing, and going into and out of it costs the rate
    assert 1 + cash["net_return"] == pytest.approx((1.1 - 0.01) * 1.1 * (1 - 0.01))
    assert 1 + winners["net_return"] == pytest.approx((1.1 - 0.01) * 1.1 ** 3 * (1 - 0.01))
    assert 1 + reported["net_return"] == pytest.approx((0.9 - 0.01) * 0.9 * (1.1 - 0.02) * 1.1 ** 3)


def test_exposure():
    """A position is 1/20 of the account, up to 20 positions; a refit in cash holds nothing."""
    sims = [SimpleNamespace(n_open=np.array([99, 10, 20, 40, 5])), SimpleNamespace(n_open=np.array([99, 0, 0, 5, 5]))]
    exposure = report._exposure(sims, [(1, 2), (3, 3), (4, 4)], np.array([[1, 0], [0.5, 0.5], [0, 0]]))
    np.testing.assert_allclose(exposure, [0.5, 1, 0.625, 0])


def test_drift_cost_by_hand():
    """Two positions held over days 1 to 3; the first doubles on day 1, then nothing moves."""
    close = np.array([[1.0, 1.0], [2.0, 1.0], [2.0, 1.0], [2.0, 1.0], [2.0, 1.0]])
    trades = np.array([(0, 0, 3, "ema_20_exit"), (1, 0, 3, "ema_20_exit")], dtype=TRADE_DTYPE)
    sim = Sim(trades=trades, gross=np.log1p([0, 0.05, 0, 0, 0]), net=None, n_open=np.array([0, 2, 2, 2, 0]),
              trade_days=None, offsets=np.array([0, 4, 8]), cost_rate=0.002)
    drift = report._drift_cost(sim, SimpleNamespace(close=close, dates=np.arange(5)))
    # Each weight is 1/20 and the portfolio gained 5%
    np.testing.assert_allclose(drift, [0, 0.002 * ((2 / 1.05 - 1) + (1 - 1 / 1.05)) / 20, 0, 0, 0], atol=1e-15)

    # Half the money in a candidate that gains 10%, half in one that is flat: the mix gains 5%
    returns = np.array([[0.1, 0.0]])
    net = report._hold_with_drift(returns, np.zeros((1, 2)), [(0, 0)], np.array([[0.5, 0.5]]), 0.002)
    assert np.expm1(net[0]) == pytest.approx(0.05 - 0.002 - 0.002 * 0.5 * (0.05 / 1.05 + 0.05 / 1.05))


def test_verdict_table():
    row = {"psr": 0.5, "dsr": 0.25, "net_pf": 1.0, "gross_pf": 1.1, "net_return": 0.1, "max_drawdown": -0.3}
    backtests = SimpleNamespace(rows=pd.DataFrame([row], index=["Walk-forward, close fill"]), pbo=0.1)
    table = report.verdict_table(backtests, pd.DataFrame({"passed": [True, False]}))
    assert table.to_dict("records") == [{"PSR": "0.500", "DSR": "0.250", "PBO": "0.100", "Net PF": "1.000",
                                         "Max drawdown": "-30.0%", "Verdict": "REJECT"}]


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
