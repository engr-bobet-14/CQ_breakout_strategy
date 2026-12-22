"""Shared pytest fixtures."""

import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _synth(seed: int, n: int = 540) -> pd.DataFrame:
    """Random daily OHLCV whose volatility cycles, so all four setups fire."""
    rng = np.random.default_rng(seed)
    vol = 0.012 * np.exp(0.8 * np.sin(np.arange(n) / 12 + seed))
    close = np.exp(np.cumsum(0.0015 + vol * rng.standard_normal(n)))
    open_ = close * np.exp(-0.5 * vol * rng.standard_normal(n))
    return pd.DataFrame(
        {
            "open": open_,
            "high": np.maximum(open_, close) * (1 + 0.4 * vol),
            "low": np.minimum(open_, close) * (1 - 0.4 * vol),
            "close": close,
            "volume": 1e6 * rng.lognormal(0, 0.5, n),
        },
        index=pd.date_range("2024-01-01", periods=n, freq="D"),
    )


@pytest.fixture
def synth():
    return _synth
