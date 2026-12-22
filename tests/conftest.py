"""Shared pytest fixtures."""

import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config_loader import BREAKOUT_CONFIG  # noqa: E402
from validation import settings  # noqa: E402
from validation.panel import Panel  # noqa: E402

# The candidate that matches config.json
DEFAULT = settings.Candidate(setups=settings.ALL_SETUPS,
                             surge_min=BREAKOUT_CONFIG["prior_surge_min_pct"],
                             consol_days=BREAKOUT_CONFIG["consolidation_min_days"],
                             rvol=BREAKOUT_CONFIG["rvol_threshold"])


def panel_of(*frames: pd.DataFrame) -> Panel:
    """Panel over all the frames' days in which every coin is a member while it has bars."""
    dates = pd.date_range(min(f.index[0] for f in frames), max(f.index[-1] for f in frames), freq="D")
    aligned = [f.reindex(dates) for f in frames]
    arrays = {field: np.column_stack([f[field].to_numpy(dtype=float) for f in aligned])
              for field in ("open", "high", "low", "close", "volume")}
    return Panel(dates=dates, names=[f"C{i}" for i in range(len(frames))],
                 quote_volume=arrays["close"] * arrays["volume"],
                 member=np.isfinite(arrays["close"]), **arrays)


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


@pytest.fixture(scope="session")
def synth():
    return _synth
