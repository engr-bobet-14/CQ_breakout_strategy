import json
from collections import Counter
from pathlib import Path

import pandas as pd

from backtest.engine import BacktestEngine
from config_loader import EXIT_CONFIG
from risk.risk_manager import RiskManager
from strategies.breakout import EnhancedBreakoutStrategy

D = pd.Timestamp
SWITCHES = ("scale_out_enabled", "time_exit_enabled",
            "ema10_exit_after_scale_enabled")


def make(**flags):
    rm = RiskManager(100_000, exit_config={**EXIT_CONFIG, **flags})
    return rm, rm.open_trade("X", "breakout", D("2024-01-01"), 100.0, 10, 90.0, 5.0)


def test_time_exit_switch():
    rm, t = make(time_exit_enabled=False)
    assert rm.check_time_based_exit(t, D("2024-03-01")) == (False, "")
    rm, t = make(time_exit_enabled=True)
    assert rm.check_time_based_exit(t, D("2024-01-21"))[0]


def test_scale_out_switch():
    rm, t = make(scale_out_enabled=False)
    assert rm.check_scale_out(t, D("2024-01-10"), 150.0) == (False, 0)
    rm, t = make(scale_out_enabled=True)
    assert rm.check_scale_out(t, D("2024-01-10"), 150.0) == (True, 5)


def test_ema10_switch_keeps_ema20():
    rm, t = make(ema10_exit_after_scale_enabled=False)
    t.scaled_out = True
    assert rm.check_ema_exit(t, 100, 101, 99) == (False, "")
    assert rm.check_ema_exit(t, 98, 101, 99) == (True, "ema_20_exit")


def test_switches_default_on_when_absent():
    legacy = {k: v for k, v in EXIT_CONFIG.items() if k not in SWITCHES}
    rm = RiskManager(100_000, exit_config=legacy)
    t = rm.open_trade("X", "breakout", D("2024-01-01"), 100.0, 10, 90.0, 5.0)
    assert rm.check_time_based_exit(t, D("2024-03-01"))[0]
    assert rm.check_scale_out(t, D("2024-01-10"), 150.0) == (True, 5)
    t.scaled_out = True
    assert rm.check_ema_exit(t, 100, 101, 99) == (True, "ema_10_exit")


def test_repo_config_disables_all_three():
    assert not any(EXIT_CONFIG[k] for k in SWITCHES)


def test_repo_config_has_no_duplicate_keys():
    def unique(pairs):
        repeated = [k for k, n in Counter(k for k, _ in pairs).items() if n > 1]
        assert not repeated, f"duplicate keys in config.json: {repeated}"
        return dict(pairs)

    path = Path(__file__).resolve().parents[1] / "config.json"
    json.loads(path.read_text(), object_pairs_hook=unique)


def test_classic_breakout_fires(synth):
    kinds = {s.signal_type for i in range(20)
             for s in EnhancedBreakoutStrategy().generate_signals(synth(i), "X")}
    assert "breakout" in kinds


def test_equity_does_not_drop_by_position_cost(synth):
    eq = BacktestEngine(100_000, fill_reliability=1.0).run_backtest(
        "X", synth(0), "crypto", "breakout").equity_curve
    assert eq.pct_change().min() > -0.10   # a 25% position used to show as about -25%
