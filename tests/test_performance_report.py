import re
from types import SimpleNamespace

import pandas as pd

from backtest.engine import BacktestEngine
from backtest.performance import PerformanceAnalyzer


def _result(equity, pnls, start="2024-01-01"):
    curve = pd.Series(equity, index=pd.date_range(start, periods=len(equity)), dtype=float)
    trades = [{"pnl": pnl, "pnl_pct": pnl / 1000, "days_held": 3} for pnl in pnls]
    engine = BacktestEngine(initial_capital=equity[0])
    return SimpleNamespace(equity_curve=curve, trades=trades, asset_class="ETF",
                           metrics=engine._calculate_metrics(curve, trades))


def _report(tmp_path, results):
    text = PerformanceAnalyzer(results).generate_simple_report(str(tmp_path / "output"))
    assert (tmp_path / "reports" / "backtest_results.txt").read_text() == text
    return dict(re.findall(r"^\s*(?:- )?([^:\n]+):\s+(.+)$", text, re.MULTILINE))


def test_report_shows_the_results_of_the_run(tmp_path):
    # Combined curve: 200, 150, 180 (thousands). Drawdown 25%, return -10%.
    fields = _report(tmp_path, {
        "A_breakout": _result([100_000, 80_000, 90_000], [-500.0, 200.0]),
        "B_ep": _result([100_000, 70_000, 90_000], [-300.0]),
    })
    assert fields["Backtests"] == "2 (each run on its own $100,000.00)"
    assert fields["Period"] == "2024-01-01 to 2024-01-03"
    assert fields["Initial Balance"] == "$200,000.00"
    assert fields["Final Equity"] == "$180,000.00"
    assert fields["Net Return"] == "-10.00%"
    assert fields["Total Trades"] == "3"
    assert fields["Win Rate"] == "33.33% (1/3)"
    assert fields["Max Drawdown"] == "-25.00%"
    assert fields["Avg Trade P&L"] == "$-200.00 (before commission)"


def test_backtests_over_different_dates_are_combined(tmp_path):
    # A is flat before B starts, and stays at its last value: 200, 220, 160, 200
    fields = _report(tmp_path, {
        "A": _result([100_000, 120_000], [1.0]),
        "B": _result([100_000, 40_000, 80_000], [-1.0], start="2024-01-02"),
    })
    assert fields["Period"] == "2024-01-01 to 2024-01-04"
    assert fields["Final Equity"] == "$200,000.00"
    assert fields["Max Drawdown"] == "-27.27%"


def test_no_trades_and_too_little_data(tmp_path):
    fields = _report(tmp_path, {"A": _result([100_000, 100_000], []),
                                "B": SimpleNamespace(equity_curve=pd.Series(dtype=float), trades=[], metrics={},
                                                     asset_class="ETF")})
    assert fields["Backtests"].startswith("1 ")
    assert fields["Net Return"] == "+0.00%"
    assert fields["Win Rate"] == "n/a (0 trades)"
    assert fields["Avg Trade P&L"] == "n/a"


def test_nothing_to_report(tmp_path):
    text = PerformanceAnalyzer({}).generate_simple_report(str(tmp_path / "output"))
    assert "No backtest produced a result." in text
    assert "$" not in text
