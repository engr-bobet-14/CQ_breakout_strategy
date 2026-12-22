"""The pass/fail gates: how each measured value is compared with its frozen threshold."""

import operator

import pandas as pd

from validation import settings

# How each gate compares its value with the threshold. NaN fails every comparison.
RULES = {
    "psr": ("at least", operator.ge),
    "dsr": ("at least", operator.ge),
    "pbo": ("at most", operator.le),
    "is_mcpt_p": ("below", operator.lt),
    "wf_mcpt_p": ("below", operator.lt),
    "cpcv_median_pf": ("above", operator.gt),
    "wf_net_pf": ("above", operator.gt),
}


def evaluate_gates(metrics: dict) -> pd.DataFrame:
    """One row per gate: gate, value, threshold, passed. A missing metric raises."""
    rows = [(gate, float(metrics[gate]), threshold, bool(RULES[gate][1](metrics[gate], threshold)))
            for gate, threshold in settings.GATES.items()]
    return pd.DataFrame(rows, columns=["gate", "value", "threshold", "passed"])


def verdict(gates: pd.DataFrame) -> str:
    """PASS if every gate passed, otherwise REJECT."""
    return "PASS" if len(gates) and gates["passed"].all() else "REJECT"
