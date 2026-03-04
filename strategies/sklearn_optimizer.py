"""
scikit-learn Grid Search Optimizer for Christian Qullamaggie Strategy
=======================================================================
Optimizes Enhanced Breakout Strategy parameters using sklearn's ParameterGrid
with walk-forward validation.

Supports 4 signal types:
1. Classic Breakout - surge + consolidation + breakout
2. Trend Pullback - enter on pullbacks to EMA in strong uptrend
3. Volume Surge - enter on volume spike with price momentum
4. Momentum Continuation - enter after brief pause in strong trend

Author: QuantaAlpha System
"""

import os
import sys
import json
import argparse
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Any, Tuple

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.gridspec import GridSpec

from sklearn.base import BaseEstimator
from sklearn.model_selection import ParameterGrid

from data.data_fetcher import DataFetcher
from backtest.trade_log import TradeLog
from risk.risk_manager import Trade
from strategies.breakout import EnhancedBreakoutStrategy, BreakoutSignal


@dataclass
class OptimizationConfig:
    """Configuration for parameter optimization."""

    start_date: str = "2025-01-01"
    end_date: str = "2026-01-01"

    ema_fast: List[int] = field(default_factory=lambda: [10, 20])
    ema_mid: List[int] = field(default_factory=lambda: [20, 50])
    ema_slow: List[int] = field(default_factory=lambda: [50])

    prior_surge_min_pct: List[float] = field(default_factory=lambda: [0.10])
    prior_surge_max_pct: List[float] = field(default_factory=lambda: [1.5])
    consolidation_min_days: List[int] = field(default_factory=lambda: [5, 10])
    rvol_threshold: List[float] = field(default_factory=lambda: [1.5])
    stop_atr_mult: List[float] = field(default_factory=lambda: [2.0])

    enable_breakout: List[bool] = field(default_factory=lambda: [True])
    enable_pullback: List[bool] = field(default_factory=lambda: [True])
    enable_volume: List[bool] = field(default_factory=lambda: [True])
    enable_momentum: List[bool] = field(default_factory=lambda: [True])

    initial_balance: float = 25000.0
    position_size: float = 0.95

    commission: float = 0.001
    slippage: float = 0.0002

    test_size: float = 0.30


@dataclass
class BacktestResult:
    """Stores results from a single backtest run."""

    ema_fast: int = 20
    ema_mid: int = 20
    ema_slow: int = 50

    prior_surge_min_pct: float = 0.10
    consolidation_min_days: int = 5
    rvol_threshold: float = 1.2
    stop_atr_mult: float = 2.0

    net_return_pct: float = 0.0
    total_trades: int = 0
    win_rate: float = 0.0
    max_drawdown_pct: float = 0.0
    sharpe_ratio: float = 0.0
    calmar_ratio: float = 0.0

    winning_trades: int = 0
    losing_trades: int = 0
    avg_trade_pnl: float = 0.0
    avg_winning_trade: float = 0.0
    avg_losing_trade: float = 0.0
    profit_factor: float = 0.0

    breakout_trades: int = 0
    pullback_trades: int = 0
    volume_trades: int = 0
    momentum_trades: int = 0

    equity_curve: pd.Series = field(default_factory=lambda: pd.Series(dtype=float))
    trade_log: TradeLog = field(default_factory=TradeLog)

    in_sample_return: float = 0.0
    out_sample_return: float = 0.0

    @property
    def score(self) -> float:
        """Calculate composite score based on Guiding Principles Section 8.2."""
        return_score = max(self.net_return_pct, 0)
        sharpe_score = max(self.sharpe_ratio, 0)
        drawdown_score = 100 + self.max_drawdown_pct

        score = (
            0.40 * return_score
            + 0.30 * sharpe_score * 20
            + 0.20 * drawdown_score
            + 0.10 * self.win_rate
        )
        return score

    def to_dict(self) -> Dict[str, Any]:
        return {
            "ema_fast": self.ema_fast,
            "ema_mid": self.ema_mid,
            "ema_slow": self.ema_slow,
            "prior_surge_min_pct": self.prior_surge_min_pct,
            "consolidation_min_days": self.consolidation_min_days,
            "rvol_threshold": self.rvol_threshold,
            "stop_atr_mult": self.stop_atr_mult,
            "net_return_pct": self.net_return_pct,
            "total_trades": self.total_trades,
            "win_rate": self.win_rate,
            "max_drawdown_pct": self.max_drawdown_pct,
            "sharpe_ratio": self.sharpe_ratio,
            "calmar_ratio": self.calmar_ratio,
            "profit_factor": self.profit_factor,
            "breakout_trades": self.breakout_trades,
            "pullback_trades": self.pullback_trades,
            "volume_trades": self.volume_trades,
            "momentum_trades": self.momentum_trades,
            "score": self.score,
            "in_sample_return": self.in_sample_return,
            "out_sample_return": self.out_sample_return,
        }


class QuantQullamaggieEstimator(BaseEstimator):
    """
    sklearn-compatible estimator for Christian Qullamaggie Breakout Strategy.

    Wraps the EnhancedBreakoutStrategy backtest logic to work with sklearn's ParameterGrid.
    """

    def __init__(
        self,
        ema_fast: int = 10,
        ema_mid: int = 20,
        ema_slow: int = 50,
        prior_surge_min_pct: float = 0.10,
        prior_surge_max_pct: float = 1.50,
        consolidation_min_days: int = 5,
        rvol_threshold: float = 1.2,
        stop_atr_mult: float = 2.0,
        ema_fan_required: bool = False,
        enable_breakout: bool = True,
        enable_pullback: bool = True,
        enable_volume: bool = True,
        enable_momentum: bool = True,
        initial_balance: float = 25000.0,
        position_size: float = 0.95,
        commission: float = 0.001,
        slippage: float = 0.0002,
    ):
        self.ema_fast = ema_fast
        self.ema_mid = ema_mid
        self.ema_slow = ema_slow
        self.prior_surge_min_pct = prior_surge_min_pct
        self.prior_surge_max_pct = prior_surge_max_pct
        self.consolidation_min_days = consolidation_min_days
        self.rvol_threshold = rvol_threshold
        self.stop_atr_mult = stop_atr_mult
        self.ema_fan_required = ema_fan_required
        self.enable_breakout = enable_breakout
        self.enable_pullback = enable_pullback
        self.enable_volume = enable_volume
        self.enable_momentum = enable_momentum
        self.initial_balance = initial_balance
        self.position_size = position_size
        self.commission = commission
        self.slippage = slippage

        self._data = None
        self._result = None

    def fit(self, data: pd.DataFrame, y=None):
        """Fit the strategy - runs backtest on provided data."""
        self._data = data.copy()
        self._result = self._run_backtest(data)
        return self

    def predict(self, X):
        """Predict method required by sklearn - not used for strategy optimization."""
        return np.zeros(len(X))

    def score(self, X, y=None):
        """Return the composite score for ParameterGrid."""
        if self._result is None:
            self.fit(X)
        return self._result.score

    def get_backtest_result(self) -> Optional[BacktestResult]:
        """Get the full backtest result."""
        return self._result

    def _run_backtest(self, data: pd.DataFrame) -> BacktestResult:
        """Run the Christian Qullamaggie Breakout strategy backtest."""
        data = data.copy()

        breakout_config = {
            "ema_fast": self.ema_fast,
            "ema_mid": self.ema_mid,
            "ema_slow": self.ema_slow,
            "prior_surge_min_pct": self.prior_surge_min_pct,
            "prior_surge_max_pct": self.prior_surge_max_pct,
            "consolidation_min_days": self.consolidation_min_days,
            "rvol_threshold": self.rvol_threshold,
            "ema_fan_required": self.ema_fan_required,
        }

        strategy = EnhancedBreakoutStrategy(config=breakout_config)

        if self.enable_pullback:
            strategy.momentum_config = {"enabled": True}
        else:
            strategy.momentum_config = {"enabled": False}

        if self.enable_volume:
            strategy.pullback_config = {"enabled": True}
        else:
            strategy.pullback_config = {"enabled": False}

        if self.enable_momentum:
            strategy.volume_config = {"enabled": True}
        else:
            strategy.volume_config = {"enabled": False}

        breakout_enabled = self.enable_breakout
        if not breakout_enabled:
            breakout_config["ema_fan_required"] = False
            breakout_config["prior_surge_min_pct"] = 100  # Effectively disable

        signals = strategy.generate_signals(data, ticker="STRATEGY")

        trade_log = TradeLog()
        balance = self.initial_balance
        position_open = False
        entry_price = 0.0
        stop_loss_price = 0.0
        shares_held = 0.0
        current_signal: Optional[BreakoutSignal] = None

        equity_curve = []
        dates = []

        breakout_trades = 0
        pullback_trades = 0
        volume_trades = 0
        momentum_trades = 0

        signal_dict = {sig.date: sig for sig in signals}

        for date, row in data.iloc[50:].iterrows():
            close = row["Close"]

            if position_open:
                position_value = shares_held * close
            else:
                position_value = 0.0

            total_equity = balance + position_value
            equity_curve.append(total_equity)
            dates.append(date)

            current_signal = signal_dict.get(date)

            if not position_open and current_signal is not None:
                position_value = balance * self.position_size
                exec_price = close * (1 + self.slippage)
                shares_held = np.floor((position_value / exec_price) * 100) / 100

                if shares_held > 0:
                    cost = shares_held * exec_price * (1 + self.commission)

                    if cost <= balance:
                        trade = trade_log.log_trade(
                            timestamp=date.to_pydatetime()
                            if hasattr(date, "to_pydatetime")
                            else date,
                            symbol="STRATEGY",
                            side="BUY",
                            quantity=shares_held,
                            exec_price=exec_price,
                            indicators={
                                "signal_type": current_signal.signal_type,
                                "confidence": current_signal.confidence,
                                "atr": current_signal.atr,
                                "rvol": current_signal.rvol,
                            },
                            remark=f"{current_signal.signal_type} Entry (${close:.2f})",
                        )

                        balance -= cost
                        position_open = True
                        entry_price = exec_price
                        stop_loss_price = current_signal.stop_loss

                        if current_signal.signal_type == "breakout":
                            breakout_trades += 1
                        elif current_signal.signal_type == "trend_pullback":
                            pullback_trades += 1
                        elif current_signal.signal_type == "volume_surge":
                            volume_trades += 1
                        elif current_signal.signal_type == "momentum_continuation":
                            momentum_trades += 1

            elif position_open:
                if close <= stop_loss_price:
                    exec_price = stop_loss_price * (1 - self.slippage)

                    trade = trade_log.log_trade(
                        timestamp=date.to_pydatetime()
                        if hasattr(date, "to_pydatetime")
                        else date,
                        symbol="STRATEGY",
                        side="SELL",
                        quantity=shares_held,
                        exec_price=exec_price,
                        indicators={"exit_reason": "stop_loss"},
                        remark=f"Stop-Loss at ${stop_loss_price:.2f}",
                    )

                    proceeds = shares_held * exec_price * (1 - self.commission)
                    balance += proceeds

                    position_open = False
                    shares_held = 0.0
                    entry_price = 0.0
                    stop_loss_price = 0.0
                    current_signal = None

                elif current_signal is None and len(signal_dict) > 0:
                    prior_signals = [d for d in signal_dict.keys() if d < date]
                    if prior_signals:
                        last_signal_date = max(prior_signals)
                        last_signal = signal_dict[last_signal_date]
                        days_since_entry = (date - last_signal_date).days

                        if days_since_entry >= 20:
                            exec_price = close * (1 - self.slippage)

                            trade = trade_log.log_trade(
                                timestamp=date.to_pydatetime()
                                if hasattr(date, "to_pydatetime")
                                else date,
                                symbol="STRATEGY",
                                side="SELL",
                                quantity=shares_held,
                                exec_price=exec_price,
                                indicators={"exit_reason": "time_exit"},
                                remark=f"Time Exit (20 days)",
                            )

                            proceeds = shares_held * exec_price * (1 - self.commission)
                            balance += proceeds

                            position_open = False
                            shares_held = 0.0
                            entry_price = 0.0
                            stop_loss_price = 0.0
                            current_signal = None

        if position_open:
            last_close = data["Close"].iloc[-1]
            exec_price = last_close * (1 - self.slippage)

            last_date = data.index[-1]
            trade = trade_log.log_trade(
                timestamp=last_date.to_pydatetime()
                if hasattr(last_date, "to_pydatetime")
                else last_date,
                symbol="STRATEGY",
                side="SELL",
                quantity=shares_held,
                exec_price=exec_price,
                indicators={"exit_reason": "end_of_period"},
                remark="End of period - Force close",
            )

            proceeds = shares_held * exec_price * (1 - self.commission)
            balance += proceeds

        return self._calculate_metrics(
            data,
            trade_log,
            balance,
            equity_curve,
            dates,
            breakout_trades,
            pullback_trades,
            volume_trades,
            momentum_trades,
        )

    def _calculate_metrics(
        self,
        data: pd.DataFrame,
        trade_log: TradeLog,
        balance: float,
        equity_curve: List[float],
        dates: List[datetime],
        breakout_trades: int,
        pullback_trades: int,
        volume_trades: int,
        momentum_trades: int,
    ) -> BacktestResult:
        """Calculate performance metrics from backtest results."""
        final_equity = balance
        net_return_pct = (
            (final_equity - self.initial_balance) / self.initial_balance
        ) * 100

        sell_entries = [t for t in trade_log.entries if t.side == "SELL"]
        total_trades = len(sell_entries)
        winning_trades = [t for t in sell_entries if t.pnl > 0]
        losing_trades = [t for t in sell_entries if t.pnl <= 0]

        win_rate = (
            (len(winning_trades) / total_trades * 100) if total_trades > 0 else 0.0
        )

        avg_win = np.mean([t.pnl for t in winning_trades]) if winning_trades else 0.0
        avg_loss = np.mean([t.pnl for t in losing_trades]) if losing_trades else 0.0

        total_wins = sum([t.pnl for t in winning_trades])
        total_losses = abs(sum([t.pnl for t in losing_trades]))
        profit_factor = total_wins / total_losses if total_losses > 0 else float("inf")

        avg_trade_pnl = trade_log.accum_pnl / total_trades if total_trades > 0 else 0.0

        equity_series = pd.Series(equity_curve, index=dates)
        if len(equity_series) > 0:
            rolling_max = equity_series.cummax()
            drawdown = (equity_series - rolling_max) / rolling_max * 100
            max_drawdown_pct = drawdown.min()
        else:
            max_drawdown_pct = 0.0

        if len(equity_series) > 1:
            returns = equity_series.pct_change().dropna()
            if len(returns) > 0 and returns.std() > 0:
                sharpe_ratio = (returns.mean() / returns.std()) * np.sqrt(252)
            else:
                sharpe_ratio = 0.0
        else:
            sharpe_ratio = 0.0

        if abs(max_drawdown_pct) > 0:
            calmar_ratio = net_return_pct / abs(max_drawdown_pct)
        else:
            calmar_ratio = net_return_pct if net_return_pct > 0 else 0.0

        return BacktestResult(
            ema_fast=self.ema_fast,
            ema_mid=self.ema_mid,
            ema_slow=self.ema_slow,
            prior_surge_min_pct=self.prior_surge_min_pct,
            consolidation_min_days=self.consolidation_min_days,
            rvol_threshold=self.rvol_threshold,
            stop_atr_mult=self.stop_atr_mult,
            net_return_pct=net_return_pct,
            total_trades=total_trades,
            win_rate=win_rate,
            max_drawdown_pct=max_drawdown_pct,
            sharpe_ratio=sharpe_ratio,
            calmar_ratio=calmar_ratio,
            winning_trades=len(winning_trades),
            losing_trades=len(losing_trades),
            avg_trade_pnl=avg_trade_pnl,
            avg_winning_trade=avg_win,
            avg_losing_trade=avg_loss,
            profit_factor=profit_factor,
            breakout_trades=breakout_trades,
            pullback_trades=pullback_trades,
            volume_trades=volume_trades,
            momentum_trades=momentum_trades,
            equity_curve=equity_series,
            trade_log=trade_log,
        )


def composite_scorer(y_true, y_pred):
    """
    Custom scorer based on Guiding Principles Section 8.2.

    Composite scoring:
    - Primary: Net Return % (40% weight)
    - Secondary: Sharpe Ratio (30% weight)
    - Tertiary: Max Drawdown (20% weight)
    - Quaternary: Win Rate (10% weight)
    """
    estimator = y_pred
    result = estimator._result

    if result is None:
        return -999.0

    return result.score


class SklearnGridSearchOptimizer:
    """
    Grid Search Optimizer using scikit-learn for Christian Qullamaggie strategy.

    Uses:
    - DataFetcher for data loading
    - sklearn ParameterGrid for parameter combinations
    - TimeSeriesSplit for walk-forward validation
    """

    SUPPORTED_ASSETS = {
        "VTI": "Vanguard Total Stock Market ETF",
        "VXUS": "Vanguard Total International Stock ETF",
        "VOOG": "Vanguard S&P 500 Growth ETF",
        "VONG": "Vanguard Russell 1000 Growth ETF",
        "XAR": "Vanguard Aerospace & Defense ETF",
        "VDE": "Vanguard Energy ETF",
        "QQQ": "Invesco QQQ Trust",
        "GOOGL": "Alphabet Inc Class A",
        "TSLA": "Tesla Inc",
        "NVDA": "NVIDIA Corp",
        "ETH-USD": "Ethereum",
        "XRP-USD": "XRP",
        "GC=F": "Gold Futures",
    }

    def __init__(
        self, symbol: str = "VTI", config: Optional[OptimizationConfig] = None
    ):
        self.symbol = symbol.upper()
        self.config = config or OptimizationConfig()

        if self.symbol not in self.SUPPORTED_ASSETS:
            raise ValueError(
                f"Unsupported symbol: {symbol}. Supported: {list(self.SUPPORTED_ASSETS.keys())}"
            )

        self.data_fetcher = DataFetcher(
            start_date=self.config.start_date, end_date=self.config.end_date
        )
        self.data: Optional[pd.DataFrame] = None
        self.results: List[BacktestResult] = []
        self.best_result: Optional[BacktestResult] = None

        self.param_grid = {
            "ema_fast": self.config.ema_fast,
            "ema_mid": self.config.ema_mid,
            "ema_slow": self.config.ema_slow,
            "prior_surge_min_pct": self.config.prior_surge_min_pct,
            "prior_surge_max_pct": self.config.prior_surge_max_pct,
            "consolidation_min_days": self.config.consolidation_min_days,
            "rvol_threshold": self.config.rvol_threshold,
            "stop_atr_mult": self.config.stop_atr_mult,
            "enable_breakout": self.config.enable_breakout,
            "enable_pullback": self.config.enable_pullback,
            "enable_volume": self.config.enable_volume,
            "enable_momentum": self.config.enable_momentum,
        }

    def load_data(self, force_refresh: bool = False) -> pd.DataFrame:
        """Load data using DataFetcher."""
        print(f"\n[1/6] Loading {self.symbol} data using DataFetcher...")

        data_dict = self.data_fetcher.fetch_daily_data(
            [self.symbol], force_refresh=force_refresh
        )
        df = data_dict.get(self.symbol)

        if df is None or df.empty:
            raise ValueError(f"No data loaded for {self.symbol}")

        if df is None or df.empty:
            raise ValueError(f"No data loaded for {self.symbol}")

        df = df.sort_index()

        if df.index.dtype != "datetime64[ns]":
            df.index = pd.to_datetime(df.index)

        if "close" in df.columns:
            df["Close"] = df["close"]
        elif "Close" not in df.columns and "close" not in df.columns:
            raise ValueError(f"No close price column found in data")

        self.data = df

        print(f"  Total records: {len(df)}")
        print(
            f"  Date range: {df.index[0].strftime('%Y-%m-%d')} to {df.index[-1].strftime('%Y-%m-%d')}"
        )
        print(f"  Price range: ${df['Close'].min():.2f} - ${df['Close'].max():.2f}")

        return df

    def _prepare_data_split(self) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Split data into in-sample (optimization) and out-of-sample (validation)."""
        split_idx = int(len(self.data) * (1 - self.config.test_size))

        train_data = self.data.iloc[:split_idx].copy()
        test_data = self.data.iloc[split_idx:].copy()

        print(
            f"  In-sample: {len(train_data)} bars ({train_data.index[0].strftime('%Y-%m-%d')} to {train_data.index[-1].strftime('%Y-%m-%d')})"
        )
        print(
            f"  Out-of-sample: {len(test_data)} bars ({test_data.index[0].strftime('%Y-%m-%d')} to {test_data.index[-1].strftime('%Y-%m-%d')})"
        )

        return train_data, test_data

    def optimize(self) -> BacktestResult:
        """Run grid search optimization with walk-forward validation."""
        print("\n" + "=" * 60)
        print(f"{self.symbol} PARAMETER OPTIMIZATION (Christian Qullamaggie)")
        print("=" * 60)

        train_data, test_data = self._prepare_data_split()

        print(f"\n[2/6] Running ParameterGrid Search...")
        print(f"  Parameter Grid: {self.param_grid}")

        param_combinations = list(ParameterGrid(self.param_grid))
        total_combos = len(param_combinations)

        signal_types = []
        if self.config.enable_breakout[0]:
            signal_types.append("Breakout")
        if self.config.enable_pullback[0]:
            signal_types.append("Pullback")
        if self.config.enable_volume[0]:
            signal_types.append("Volume")
        if self.config.enable_momentum[0]:
            signal_types.append("Momentum")

        print(f"  Signal Types: {', '.join(signal_types)}")
        print(f"  Total combinations: {total_combos}")

        print(f"\n[3/6] Running backtests on all parameter combinations...")
        self._run_all_backtests(train_data, param_combinations)

        self.results.sort(key=lambda x: x.score, reverse=True)
        self.best_result = self.results[0]

        print(f"\n[4/6] Validating on out-of-sample data...")
        self._validate_on_test_set(test_data)

        return self.best_result

    def _run_all_backtests(self, data: pd.DataFrame, param_combinations: list):
        """Run backtest for all parameter combinations using sklearn ParameterGrid."""
        total = len(param_combinations)
        completed = 0

        for params in param_combinations:
            completed += 1
            if completed % 10 == 0 or completed == 1:
                print(f"  Progress: {completed}/{total} ({completed * 100 // total}%)")

            estimator = QuantQullamaggieEstimator(
                ema_fast=params["ema_fast"],
                ema_mid=params["ema_mid"],
                ema_slow=params["ema_slow"],
                prior_surge_min_pct=params["prior_surge_min_pct"],
                prior_surge_max_pct=params["prior_surge_max_pct"],
                consolidation_min_days=params["consolidation_min_days"],
                rvol_threshold=params["rvol_threshold"],
                stop_atr_mult=params["stop_atr_mult"],
                enable_breakout=params["enable_breakout"],
                enable_pullback=params["enable_pullback"],
                enable_volume=params["enable_volume"],
                enable_momentum=params["enable_momentum"],
                initial_balance=self.config.initial_balance,
                position_size=self.config.position_size,
                commission=self.config.commission,
                slippage=self.config.slippage,
            )

            estimator.fit(data)
            result = estimator.get_backtest_result()
            self.results.append(result)

        print(
            f"  [{completed:3d}/{total:3d}] Complete - Best Return: {max(r.net_return_pct for r in self.results):+.2f}%"
        )

    def _validate_on_test_set(self, test_data: pd.DataFrame):
        """Validate optimized parameters on out-of-sample data."""
        estimator = QuantQullamaggieEstimator(
            ema_fast=self.best_result.ema_fast,
            ema_mid=self.best_result.ema_mid,
            ema_slow=self.best_result.ema_slow,
            prior_surge_min_pct=self.best_result.prior_surge_min_pct,
            prior_surge_max_pct=1.5,
            consolidation_min_days=self.best_result.consolidation_min_days,
            rvol_threshold=self.best_result.rvol_threshold,
            stop_atr_mult=self.best_result.stop_atr_mult,
            enable_breakout=True,
            enable_pullback=True,
            enable_volume=True,
            enable_momentum=True,
            initial_balance=self.config.initial_balance,
            position_size=self.config.position_size,
            commission=self.config.commission,
            slippage=self.config.slippage,
        )

        estimator.fit(test_data)
        result = estimator.get_backtest_result()

        self.best_result.in_sample_return = self.best_result.net_return_pct
        self.best_result.out_sample_return = result.net_return_pct

        print(f"  In-sample return: {self.best_result.in_sample_return:+.2f}%")
        print(f"  Out-of-sample return: {self.best_result.out_sample_return:+.2f}%")

        for r in self.results:
            if (
                r.ema_fast == self.best_result.ema_fast
                and r.ema_mid == self.best_result.ema_mid
                and r.ema_slow == self.best_result.ema_slow
                and r.prior_surge_min_pct == self.best_result.prior_surge_min_pct
                and r.consolidation_min_days == self.best_result.consolidation_min_days
                and r.rvol_threshold == self.best_result.rvol_threshold
                and r.stop_atr_mult == self.best_result.stop_atr_mult
            ):
                r.in_sample_return = r.net_return_pct
                r.out_sample_return = result.net_return_pct
                break

    def plot_results(self, save_path: Optional[str] = None):
        """Create visualization of optimization results."""
        print("\n[5/6] Generating visualizations...")

        fig = plt.figure(figsize=(16, 12))
        gs = GridSpec(3, 2, figure=fig, height_ratios=[1, 1, 1])

        ax1 = fig.add_subplot(gs[0, 0])
        self._plot_heatmap(ax1, metric="return", title="Net Return % by Parameters")

        ax2 = fig.add_subplot(gs[0, 1])
        self._plot_heatmap(ax2, metric="sharpe", title="Sharpe Ratio by Parameters")

        ax3 = fig.add_subplot(gs[1, :])
        self._plot_equity_curves(ax3)

        ax4 = fig.add_subplot(gs[2, 0])
        self._plot_signal_distribution(ax4)

        ax5 = fig.add_subplot(gs[2, 1])
        self._plot_risk_return(ax5)

        plt.suptitle(
            f"{self.symbol} Parameter Optimization (Christian Qullamaggie)\n"
            f"Period: {self.config.start_date} to {self.config.end_date}",
            fontsize=14,
            fontweight="bold",
        )
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches="tight")
            print(f"  Saved to: {save_path}")

        plt.close()

    def _plot_heatmap(self, ax, metric: str, title: str):
        """Plot parameter heatmap."""
        data_list = []
        for r in self.results:
            data_list.append(
                {
                    "EMA": f"MA{r.ema_mid}",
                    "SL": f"{r.stop_atr_mult}x",
                    "Value": r.net_return_pct if metric == "return" else r.sharpe_ratio,
                }
            )

        if not data_list:
            ax.text(0.5, 0.5, "No data", ha="center", va="center")
            return

        df = pd.DataFrame(data_list)
        pivot = df.pivot(index="SL", columns="EMA", values="Value")

        cmap = "RdYlGn" if metric == "return" else "YlGn"
        im = ax.imshow(pivot.values, cmap=cmap, aspect="auto")

        ax.set_xticks(range(len(pivot.columns)))
        ax.set_xticklabels(pivot.columns)
        ax.set_yticks(range(len(pivot.index)))
        ax.set_yticklabels(pivot.index)
        ax.set_xlabel("EMA Period")
        ax.set_ylabel("ATR Multiplier")
        ax.set_title(title)

        for i in range(len(pivot.index)):
            for j in range(len(pivot.columns)):
                val = pivot.values[i, j]
                if not np.isnan(val):
                    text = f"{val:.1f}" if metric == "return" else f"{val:.2f}"
                    color = "white" if abs(val) > pivot.values.max() * 0.5 else "black"
                    ax.text(
                        j, i, text, ha="center", va="center", fontsize=9, color=color
                    )

        plt.colorbar(im, ax=ax)

    def _plot_equity_curves(self, ax):
        """Plot equity curves for top 3 configurations."""
        colors = ["#2ecc71", "#3498db", "#e74c3c"]

        buy_hold = (
            self.data["Close"]
            / self.data["Close"].iloc[0]
            * self.config.initial_balance
        )
        ax.plot(
            buy_hold.index,
            buy_hold.values,
            "k--",
            alpha=0.5,
            label="Buy & Hold",
            linewidth=1.5,
        )

        for i, result in enumerate(self.results[:3]):
            label = f"#{i + 1} MA{result.ema_mid}/{result.ema_slow} ({result.net_return_pct:+.1f}%)"
            ax.plot(
                result.equity_curve.index,
                result.equity_curve.values,
                color=colors[i],
                label=label,
                linewidth=2,
            )

        ax.set_title("Equity Curves - Top 3 Configurations vs Buy & Hold")
        ax.set_xlabel("Date")
        ax.set_ylabel("Portfolio Value ($)")
        ax.legend(loc="upper left")
        ax.grid(True, alpha=0.3)
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f"${x:,.0f}"))

    def _plot_signal_distribution(self, ax):
        """Plot signal type distribution for best configuration."""
        if not self.best_result:
            ax.text(0.5, 0.5, "No trades to display", ha="center", va="center")
            return

        signal_types = ["Breakout", "Pullback", "Volume", "Momentum"]
        signal_counts = [
            self.best_result.breakout_trades,
            self.best_result.pullback_trades,
            self.best_result.volume_trades,
            self.best_result.momentum_trades,
        ]

        colors = ["#3498db", "#2ecc71", "#e74c3c", "#f39c12"]
        bars = ax.bar(signal_types, signal_counts, color=colors, edgecolor="black")

        for bar, count in zip(bars, signal_counts):
            height = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                height,
                f"{int(count)}",
                ha="center",
                va="bottom",
                fontsize=10,
            )

        ax.set_title(f"Signal Type Distribution - Best Config")
        ax.set_xlabel("Signal Type")
        ax.set_ylabel("Trade Count")
        ax.grid(True, alpha=0.3, axis="y")

    def _plot_risk_return(self, ax):
        """Plot risk vs return scatter."""
        returns = [r.net_return_pct for r in self.results]
        drawdowns = [abs(r.max_drawdown_pct) for r in self.results]
        sharpe = [r.sharpe_ratio for r in self.results]

        scatter = ax.scatter(
            drawdowns,
            returns,
            c=sharpe,
            s=100,
            cmap="RdYlGn",
            edgecolors="black",
            alpha=0.7,
        )

        best = self.best_result
        ax.annotate(
            f"Best\nMA{best.ema_mid}/{best.ema_slow}",
            xy=(abs(best.max_drawdown_pct), best.net_return_pct),
            xytext=(10, 10),
            textcoords="offset points",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="yellow", alpha=0.7),
            arrowprops=dict(arrowstyle="->", connectionstyle="arc3,rad=0"),
        )

        ax.set_xlabel("Max Drawdown (%)")
        ax.set_ylabel("Net Return (%)")
        ax.set_title("Risk vs Return (Color = Sharpe Ratio)")
        ax.grid(True, alpha=0.3)
        plt.colorbar(scatter, ax=ax, label="Sharpe Ratio")

    def generate_report(self) -> str:
        """Generate comprehensive optimization report."""
        print("\n[6/6] Generating report...")

        if not self.results or not self.best_result:
            return "No results available. Run optimize() first."

        best = self.best_result
        buy_hold_return = self._calculate_buy_hold_return()

        signal_types = []
        if best.breakout_trades > 0:
            signal_types.append(f"Breakout: {best.breakout_trades}")
        if best.pullback_trades > 0:
            signal_types.append(f"Pullback: {best.pullback_trades}")
        if best.volume_trades > 0:
            signal_types.append(f"Volume: {best.volume_trades}")
        if best.momentum_trades > 0:
            signal_types.append(f"Momentum: {best.momentum_trades}")

        report = f"""
================================================================
{self.symbol} PARAMETER OPTIMIZATION REPORT (Christian Qullamaggie)
================================================================
Period: {self.config.start_date} to {self.config.end_date}
Initial Balance: ${self.config.initial_balance:,.2f}

OPTIMAL PARAMETERS:
  EMA Fast: {best.ema_fast} days
  EMA Mid: {best.ema_mid} days
  EMA Slow: {best.ema_slow} days
  Prior Surge Min: {best.prior_surge_min_pct * 100:.0f}%
  Consolidation Days: {best.consolidation_min_days}
  RVOL Threshold: {best.rvol_threshold:.1f}x
  Stop ATR Multiplier: {best.stop_atr_mult}x

PERFORMANCE METRICS (In-Sample):
  Net Return: {best.net_return_pct:+.2f}%
  Total Trades: {best.total_trades}
  Win Rate: {best.win_rate:.1f}%
  Max Drawdown: {best.max_drawdown_pct:.2f}%
  Sharpe Ratio: {best.sharpe_ratio:.3f}
  Calmar Ratio: {best.calmar_ratio:.3f}
  Profit Factor: {best.profit_factor:.2f}

SIGNAL DISTRIBUTION:
  {", ".join(signal_types) if signal_types else "No signals"}

VALIDATION RESULTS:
  In-Sample Return: {best.in_sample_return:+.2f}%
  Out-of-Sample Return: {best.out_sample_return:+.2f}%
  {"PASS" if abs(best.out_sample_return - best.in_sample_return) < 20 else "WARNING"} - Deviation: {abs(best.out_sample_return - best.in_sample_return):.1f}%

COMPARISON:
  Buy & Hold: {buy_hold_return:+.2f}%
  Optimized Strategy: {best.net_return_pct:+.2f}%

TOP 5 PARAMETER COMBINATIONS:
"""

        for i, r in enumerate(self.results[:5], 1):
            report += f"  {i}. EMA{r.ema_mid}/{r.ema_slow}, PriorSurge:{r.prior_surge_min_pct * 100:.0f}%, Consolid:{r.consolidation_min_days}d, RVOL:{r.rvol_threshold:.1f}x -> Return: {r.net_return_pct:+.2f}%, Sharpe: {r.sharpe_ratio:.3f}, DD: {r.max_drawdown_pct:.2f}%\n"

        report += """
================================================================
PARAMETER GRID RESULTS TABLE
================================================================

"""

        report += f"{'EMA-F':<6} {'EMA-M':<6} {'EMA-S':<6} {'Surge':<6} {'Consol':<6} {'RVOL':<6} {'Return':<10} {'Trades':<7} {'Win%':<7} {'Sharpe':<8} {'MaxDD':<8}\n"
        report += "-" * 85 + "\n"

        for r in self.results[:20]:
            report += f"{r.ema_fast:<6} {r.ema_mid:<6} {r.ema_slow:<6} {r.prior_surge_min_pct * 100:.0f}%{'':<3} {r.consolidation_min_days:<6} {r.rvol_threshold:.1f}x{'':<3} {r.net_return_pct:>+8.2f}%{'':<2} {r.total_trades:<7} {r.win_rate:>5.1f}%{'':<2} {r.sharpe_ratio:>6.3f}{'':<2} {r.max_drawdown_pct:>6.2f}%\n"

        report += "\n" + "=" * 60 + "\n"

        return report

    def _calculate_buy_hold_return(self) -> float:
        """Calculate buy and hold return for comparison."""
        if self.data is None or len(self.data) == 0:
            return 0.0

        start_price = self.data["Close"].iloc[0]
        end_price = self.data["Close"].iloc[-1]
        return ((end_price - start_price) / start_price) * 100

    def export_results(self, filepath: str):
        """Export all results to CSV."""
        data = []
        for r in self.results:
            data.append(r.to_dict())

        df = pd.DataFrame(data)
        df.to_csv(filepath, index=False)
        print(f"\nResults exported to: {filepath}")


TICKER_MAP = {
    "ETH": "ETH-USD",
    "XRP": "XRP-USD",
    "GOLD": "GC=F",
    "GOOG": "GOOGL",
    "GOOGL": "GOOGL",
    "TSLA": "TSLA",
    "VDE": "VDE",
    "XAR": "XAR",
    "VONG": "VONG",
    "VOOG": "VOOG",
    "VTI": "VTI",
    "VXUS": "VXUS",
    "QQQ": "QQQ",
    "NVDA": "NVDA",
}


def main():
    """Main entry point for CLI."""
    parser = argparse.ArgumentParser(
        description="scikit-learn Grid Search Optimizer for Christian Qullamaggie Strategy"
    )
    parser.add_argument(
        "--symbols",
        type=str,
        default="VTI",
        help="Comma-separated list of symbols to optimize (e.g., ETH,XRP,GOOGL,TSLA,VDE,XAR,VONG,VOOG,VTI,VXUS,GOLD)",
    )
    parser.add_argument("--start", default="2025-01-01", help="Start date (YYYY-MM-DD)")
    parser.add_argument("--end", default="2026-01-01", help="End date (YYYY-MM-DD)")
    parser.add_argument(
        "--balance", type=float, default=25000.0, help="Initial balance"
    )
    parser.add_argument("--output", default="./output", help="Output directory")

    args = parser.parse_args()

    symbols_input = [s.strip().upper() for s in args.symbols.split(",")]
    symbols = [TICKER_MAP.get(s, s) for s in symbols_input]

    all_results = []

    for symbol in symbols:
        print("\n" + "=" * 60)
        print(f"{symbol} PARAMETER OPTIMIZATION")
        print("Christian Qullamaggie Strategy - 4 Signal Types")
        print("=" * 60)

        config = OptimizationConfig(
            start_date=args.start, end_date=args.end, initial_balance=args.balance
        )

        optimizer = SklearnGridSearchOptimizer(symbol=symbol, config=config)

        try:
            optimizer.load_data()
            best_result = optimizer.optimize()

            print("\n" + "=" * 60)
            print("PARAMETER GRID RESULTS TABLE")
            print("=" * 60)
            print(
                f"{'EMA-F':<6} {'EMA-M':<6} {'EMA-S':<6} {'Surge':<6} {'Consol':<6} {'Return':<10} {'Trades':<6} {'Win%':<7} {'Sharpe':<8}"
            )
            print("-" * 70)
            for r in optimizer.results[:15]:
                print(
                    f"{r.ema_fast:<6} {r.ema_mid:<6} {r.ema_slow:<6} {r.prior_surge_min_pct * 100:.0f}%{'':<3} {r.consolidation_min_days:<6} "
                    f"{r.net_return_pct:>+8.2f}%{'':<2} "
                    f"{r.total_trades:<6} "
                    f"{r.win_rate:>5.1f}%{'':<2} "
                    f"{r.sharpe_ratio:>6.3f}"
                )

            report = optimizer.generate_report()
            print(report)

            os.makedirs(args.output, exist_ok=True)
            base_name = f"{symbol.lower()}_qullamaggie_optimization"

            optimizer.plot_results(
                save_path=os.path.join(args.output, f"{base_name}.png")
            )
            optimizer.export_results(os.path.join(args.output, f"{base_name}.csv"))

            print("\n" + "=" * 60)
            print("OPTIMIZATION COMPLETE")
            print("=" * 60)
            print(
                f"\nOptimal Parameters: EMA {best_result.ema_fast}/{best_result.ema_mid}/{best_result.ema_slow}, "
                f"PriorSurge {best_result.prior_surge_min_pct * 100:.0f}%, Consolid {best_result.consolidation_min_days}d"
            )
            print(f"In-Sample Return: {best_result.in_sample_return:+.2f}%")
            print(f"Out-of-Sample Return: {best_result.out_sample_return:+.2f}%")
            print(f"\nFiles generated:")
            print(f"  - {args.output}/{base_name}.png")
            print(f"  - {args.output}/{base_name}.csv")

            all_results.append((symbol, best_result))

        except Exception as e:
            print(f"\nError optimizing {symbol}: {e}")
            import traceback

            traceback.print_exc()
            continue

    print("\n" + "=" * 60)
    print("MULTI-ASSET OPTIMIZATION SUMMARY")
    print("=" * 60)
    print(f"{'Symbol':<10} {'Return':<12} {'Sharpe':<10} {'Trades':<8} {'Win%':<8}")
    print("-" * 50)
    for sym, result in all_results:
        print(
            f"{sym:<10} {result.net_return_pct:>+8.2f}%{'':<3} {result.sharpe_ratio:>8.3f} {result.total_trades:<8} {result.win_rate:>6.1f}%"
        )

    combined_csv = os.path.join(args.output, "multi_asset_optimization_summary.csv")
    import csv

    with open(combined_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "Symbol",
                "EMA_Fast",
                "EMA_Mid",
                "EMA_Slow",
                "PriorSurge",
                "Consolidation",
                "Return%",
                "Sharpe",
                "Trades",
                "WinRate",
            ]
        )
        for sym, result in all_results:
            writer.writerow(
                [
                    sym,
                    result.ema_fast,
                    result.ema_mid,
                    result.ema_slow,
                    result.prior_surge_min_pct,
                    result.consolidation_min_days,
                    result.net_return_pct,
                    result.sharpe_ratio,
                    result.total_trades,
                    result.win_rate,
                ]
            )
    print(f"\nCombined results saved to: {combined_csv}")


if __name__ == "__main__":
    main()
