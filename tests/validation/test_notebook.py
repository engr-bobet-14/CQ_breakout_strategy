import json

import nbformat
import numpy as np
import pytest

from validation import random_entry, settings
from validation.gates import evaluate_gates, verdict
from validation.mcpt import MODES, quasi_p

SUMMARY = "results/cq_validation_summary.json"
NOTEBOOK = "notebooks/cq_breakout_validation.ipynb"
# Every gate exactly at its threshold
AT_THRESHOLD = dict(settings.GATES)
GOOD = dict(psr=.99, dsr=.96, pbo=.1, is_mcpt_p=.005, wf_mcpt_p=.005, cpcv_median_pf=1.2, wf_net_pf=1.1)


@pytest.fixture(scope="module")
def summary():
    with open(SUMMARY, encoding="utf-8") as file:
        return json.load(file)


def test_one_failed_gate_rejects():
    good = dict(psr=.99, dsr=.96, pbo=.1, is_mcpt_p=.005, wf_mcpt_p=.005,
                cpcv_median_pf=1.2, wf_net_pf=1.1)
    assert verdict(evaluate_gates(good)) == "PASS"
    for k, bad in dict(good, psr=.94, dsr=.94, pbo=.21, is_mcpt_p=.01, wf_mcpt_p=.01,
                       cpcv_median_pf=1.0, wf_net_pf=float("nan")).items():
        assert verdict(evaluate_gates({**good, k: bad})) == "REJECT"


def test_a_value_on_the_threshold():
    passed = evaluate_gates(AT_THRESHOLD).set_index("gate")["passed"]
    assert passed.to_dict() == dict(psr=True, dsr=True, pbo=True, is_mcpt_p=False, wf_mcpt_p=False,
                                    cpcv_median_pf=False, wf_net_pf=False)


@pytest.mark.parametrize("gate", settings.GATES)
def test_nan_fails_every_gate(gate):
    gates = evaluate_gates({**GOOD, gate: np.nan}).set_index("gate")
    assert not gates.loc[gate, "passed"]
    assert gates["passed"].sum() == len(settings.GATES) - 1


def test_gate_table_columns_and_missing_input():
    gates = evaluate_gates(GOOD)
    assert list(gates.columns) == ["gate", "value", "threshold", "passed"]
    assert dict(zip(gates["gate"], gates["threshold"])) == settings.GATES
    with pytest.raises(KeyError):
        evaluate_gates({k: v for k, v in GOOD.items() if k != "pbo"})


def test_notebook_is_executed_and_complete():
    nb = nbformat.read("notebooks/cq_breakout_validation.ipynb", 4)
    code = [c for c in nb.cells if c.cell_type == "code"]
    assert all(c.execution_count for c in code)
    assert not any(o.output_type == "error" for c in code for o in c.outputs)
    text = "\n".join(c.source for c in nb.cells if c.cell_type == "markdown")
    for h in ("Spec vs engine", "Universe", "Costs", "Equity curves", "Price path overlays",
              "In-sample permutation test", "Walk-forward permutation test",
              "Candidate selection summary", "Code audit", "Verdict", "Follow-up: random-entry test"):
        assert f"## {h}" in text


def test_summary_is_consistent(summary):
    inputs = {k: np.nan if v is None else v for k, v in summary["gate_inputs"].items()}
    assert summary["thresholds"] == settings.GATES
    assert summary["verdict"] == verdict(evaluate_gates(inputs))
    for mode in MODES:
        test = summary["permutation_tests"][mode]
        permuted = np.array(test["permuted"]["net_pf"], dtype=float)
        assert len(permuted) == settings.N_PERMUTATIONS
        assert quasi_p(test["real"]["net_pf"], permuted) == inputs[f"{mode}_mcpt_p"]
    assert len(summary["candidates"]) == settings.N_TRIALS


def test_random_entry_results_are_consistent():
    with open("results/random_entry_test.json", encoding="utf-8") as file:
        results = json.load(file)
    assert list(results) == [name for name, *_ in random_entry.VERSIONS]
    for result in results.values():
        assert len(result["random"]) == settings.N_PERMUTATIONS
        assert quasi_p(result["real"], np.array(result["random"])) == result["p"]
    with open("README.md", encoding="utf-8") as file:
        assert f"p = {results['matched']['p']:.2f}" in file.read()


def test_notebook_states_the_summary_verdict(summary):
    nb = nbformat.read(NOTEBOOK, 4)
    assert f"**{summary['verdict']}**" in nb.cells[0].source
    # "/root" alone would match prose such as "engine/root"
    assert not any(path in nbformat.writes(nb) for path in ("/home/", "/root/", "/tmp/"))
