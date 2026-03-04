"""
Backtesting Engine for Christian Qullamaggie Strategy

Implements Guiding Principles:
- 1: Trade Transaction Log Format (CSV logging with all required fields)
- 2: Backtesting Report Format (summary statistics and granular trade data)
- 3.1: Never Ignore Risk Management (stop-loss, max drawdown limits)
- 3.2: Avoid Look-Ahead Bias (use bar close prices, signal before entry)
- 3.3: Realistic Execution Assumptions (slippage, commission, spread, fill rate)
- 3.4: Position Sizing Integrity (balance check, sellable units)
- 3.5: Transparency Requirements (log every execution)

Event-driven backtesting engine that:
- Processes signals from strategies
- Simulates trade execution with realistic assumptions
- Applies risk management rules
- Tracks portfolio performance
- Generates comprehensive trade logs
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
from datetime import datetime, timedelta
from tqdm import tqdm

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config_loader import (
    INITIAL_CAPITAL, TRANSACTION_COSTS, EXIT_CONFIG, RISK_CONFIG, 
    BACKTEST_INTEGRITY, POSITION_SIZING_CONFIG
)
from strategies.breakout import BreakoutStrategy, BreakoutSignal
from strategies.episodic_pivot import EPStrategy, EPSignal
from risk.position_sizing import calculate_position_size
from risk.risk_manager import RiskManager, Trade, TradeStatus
from backtest.trade_log import TradeLog
import random


@dataclass
class BacktestResult:
    """Container for backtest results"""
    ticker: str
    asset_class: str
    strategy: str
    trades: List[Dict]
    equity_curve: pd.Series
    metrics: Dict


class BacktestEngine:
    """
    Event-driven backtesting engine
    
    Simulates trading with:
    - Realistic position sizing
    - Transaction costs and slippage
    - Risk management rules
    - Exit strategy implementation
    - Trade logging (Guiding Principles 1, 3.5)
    """
    
    def __init__(self, 
                 initial_capital: float = None,
                 commission_pct: float = None,
                 slippage_pct: float = None,
                 spread_pct: float = None,
                 fill_reliability: float = None,
                 trade_log_path: str = None):
        
        self.initial_capital = initial_capital or INITIAL_CAPITAL
        self.commission_pct = commission_pct or TRANSACTION_COSTS['commission_pct']
        self.slippage_pct = slippage_pct or TRANSACTION_COSTS['slippage_pct']
        self.spread_pct = spread_pct or TRANSACTION_COSTS.get('spread_pct', 0.0001)
        self.fill_reliability = fill_reliability or TRANSACTION_COSTS.get('fill_reliability', 0.95)
        
        # Initialize risk manager
        self.risk_manager = RiskManager(initial_capital=self.initial_capital)
        
        # Initialize trade log (Guiding Principles 1)
        self.trade_log = TradeLog(output_path=trade_log_path)
        
        # Strategies
        self.breakout_strategy = BreakoutStrategy()
        self.ep_strategy = EPStrategy()
        
        # Results storage
        self.results: Dict[str, BacktestResult] = {}
        self.all_trades: List[Dict] = []
        
        # Track rejected trades for transparency (Guiding Principles 3.5)
        self.rejected_trades: List[Dict] = []
        
        # Set random seed for reproducibility
        random.seed(42)
    
    def _check_fill_reliability(self) -> bool:
        """
        Simulate fill reliability (Guiding Principles 3.3)
        
        Returns:
            True if order is filled, False otherwise
        """
        return random.random() < self.fill_reliability
    
    def _apply_transaction_costs(self, price: float, side: str, quantity: float) -> Tuple[float, float]:
        """
        Apply realistic transaction costs (Guiding Principles 3.3)
        
        Args:
            price: Base price
            side: 'BUY' or 'SELL'
            quantity: Number of shares
            
        Returns:
            Tuple of (actual_price, total_cost)
        """
        # Apply spread (add to buy, subtract from sell)
        if side == 'BUY':
            actual_price = price * (1 + self.spread_pct / 2)
        else:
            actual_price = price * (1 - self.spread_pct / 2)
        
        # Apply slippage
        if side == 'BUY':
            actual_price = actual_price * (1 + self.slippage_pct)
        else:
            actual_price = actual_price * (1 - self.slippage_pct)
        
        # Calculate total cost including commission
        gross_value = actual_price * quantity
        commission = gross_value * self.commission_pct
        total_cost = gross_value + commission if side == 'BUY' else gross_value - commission
        
        return actual_price, total_cost
    
    def run_backtest(self,
                     ticker: str,
                     df: pd.DataFrame,
                     asset_class: str,
                     strategy_type: str = 'both',
                     df_hourly: pd.DataFrame = None) -> BacktestResult:
        """
        Run backtest for a single ticker
        
        Args:
            ticker: Ticker symbol
            df: DataFrame with daily OHLCV data
            asset_class: Asset class name
            strategy_type: 'breakout', 'ep', or 'both'
            df_hourly: DataFrame with hourly data (for EP strategy)
            
        Returns:
            BacktestResult object
        """
        print(f"\n  Running backtest for {ticker} ({strategy_type})...")
        
        # Reset risk manager for this ticker
        self.risk_manager = RiskManager(initial_capital=self.initial_capital)
        
        # Prepare data with indicators
        df = self._prepare_data(df)
        
        # Generate signals
        signals = []
        
        if strategy_type in ['breakout', 'both']:
            breakout_signals = self.breakout_strategy.generate_signals(df, ticker)
            signals.extend([('breakout', s) for s in breakout_signals])
        
        if strategy_type in ['ep', 'both']:
            if df_hourly is not None and not df_hourly.empty:
                ep_signals = self.ep_strategy.generate_hourly_signals(df, df_hourly, ticker)
            else:
                ep_signals = self.ep_strategy.generate_daily_signals(df, ticker)
            signals.extend([('ep', s) for s in ep_signals])
        
        # Sort signals by date
        signals.sort(key=lambda x: x[1].date if hasattr(x[1], 'date') else x[1].date)
        
        print(f"    Generated {len(signals)} signals")
        
        # Run simulation
        trades, equity_curve = self._simulate(df, signals, ticker)
        
        # Calculate metrics
        metrics = self._calculate_metrics(equity_curve, trades)
        
        # Store result
        result = BacktestResult(
            ticker=ticker,
            asset_class=asset_class,
            strategy=strategy_type,
            trades=trades,
            equity_curve=equity_curve,
            metrics=metrics
        )
        
        self.results[ticker] = result
        self.all_trades.extend(trades)
        
        return result
    
    def _prepare_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Prepare DataFrame with all required indicators
        
        Args:
            df: DataFrame with OHLCV data
            
        Returns:
            DataFrame with indicators
        """
        df = df.copy()
        
        # EMAs
        df['ema_10'] = df['close'].ewm(span=10, adjust=False).mean()
        df['ema_20'] = df['close'].ewm(span=20, adjust=False).mean()
        df['ema_50'] = df['close'].ewm(span=50, adjust=False).mean()
        
        # ATR
        df['h-l'] = df['high'] - df['low']
        df['h-pc'] = abs(df['high'] - df['close'].shift(1))
        df['l-pc'] = abs(df['low'] - df['close'].shift(1))
        df['true_range'] = df[['h-l', 'h-pc', 'l-pc']].max(axis=1)
        df['atr'] = df['true_range'].rolling(window=14).mean()
        
        # RVOL
        df['avg_volume'] = df['volume'].rolling(window=20).mean()
        df['rvol'] = df['volume'] / df['avg_volume']
        
        # Gap
        df['gap_pct'] = (df['open'] - df['close'].shift(1)) / df['close'].shift(1)
        
        # Prior surge
        df['prior_surge'] = (df['close'] - df['close'].shift(63)) / df['close'].shift(63)
        
        return df
    
    def _simulate(self, 
                  df: pd.DataFrame, 
                  signals: List[Tuple],
                  ticker: str) -> Tuple[List[Dict], pd.Series]:
        """
        Run event-driven simulation with Guiding Principles compliance
        
        Implements:
        - 3.2: Avoid Look-Ahead Bias (use bar close prices)
        - 3.3: Realistic Execution Assumptions (slippage, commission, spread, fill rate)
        - 3.4: Position Sizing Integrity (balance check, sellable units)
        - 3.5: Transparency Requirements (log every execution)
        
        Args:
            df: DataFrame with OHLCV and indicators
            signals: List of (strategy_type, signal) tuples
            ticker: Ticker symbol
            
        Returns:
            Tuple of (trades list, equity curve)
        """
        trades = []
        equity = [self.initial_capital]
        equity_dates = [df.index[0]]
        
        # Track open positions
        open_positions: Dict[str, Trade] = {}
        
        # Signal index for iteration
        signal_idx = 0
        
        # Iterate through each bar
        for i in tqdm(range(len(df)), desc=f"  Simulating {ticker}", leave=False):
            current_date = df.index[i]
            current_row = df.iloc[i]
            
            # Check for exits on existing positions
            positions_to_close = []
            
            for pos_ticker, trade in open_positions.items():
                # Check stop loss (Guiding Principles 3.1)
                stop_hit, _ = self.risk_manager.check_stop_loss(
                    trade, 
                    low=current_row['low'],
                    high=current_row['high'],
                    close=current_row['close']
                )
                
                if stop_hit:
                    # Use close price for execution (Guiding Principles 3.2)
                    positions_to_close.append((pos_ticker, trade, 'stop_loss', current_row['close']))
                    continue
                
                # Check EMA exit
                ema_exit, exit_reason = self.risk_manager.check_ema_exit(
                    trade,
                    close=current_row['close'],
                    ema_10=current_row['ema_10'],
                    ema_20=current_row['ema_20']
                )
                
                if ema_exit:
                    positions_to_close.append((pos_ticker, trade, exit_reason, current_row['close']))
                    continue
                
                # Check time-based exit (Guiding Principles optimized exits)
                time_exit, time_reason = self.risk_manager.check_time_based_exit(
                    trade, current_date
                )
                
                if time_exit:
                    positions_to_close.append((pos_ticker, trade, time_reason, current_row['close']))
                    continue
                
                # Check scale out
                should_scale, shares_to_sell = self.risk_manager.check_scale_out(
                    trade, current_date, current_row['close']
                )
                
                if should_scale:
                    # Execute scale out with transaction costs (Guiding Principles 3.3)
                    actual_price, net_proceeds = self._apply_transaction_costs(
                        current_row['close'], 'SELL', shares_to_sell
                    )
                    
                    # Log scale out trade (Guiding Principles 3.5)
                    indicators = {
                        'ema_10': current_row.get('ema_10', 0),
                        'ema_20': current_row.get('ema_20', 0),
                        'atr': current_row.get('atr', 0)
                    }
                    self.trade_log.log_sell(
                        timestamp=current_date,
                        symbol=pos_ticker,
                        quantity=shares_to_sell,
                        exec_price=actual_price,
                        indicators=indicators,
                        remark=f"Scale out: {trade.strategy}"
                    )
                    
                    # Update position tracking (Guiding Principles 3.4)
                    self.risk_manager.update_position_on_sell(pos_ticker, shares_to_sell, net_proceeds)
                    
                    trade.scaled_out = True
                    trade.shares_remaining -= shares_to_sell
                    trade.stop_price = trade.entry_price  # Move to breakeven
                    trade.breakeven_moved = True
            
            # Close positions
            for pos_ticker, trade, reason, exit_price in positions_to_close:
                # Check sellable units (Guiding Principles 3.4)
                can_sell, sell_reason = self.risk_manager.can_sell(
                    pos_ticker, trade.shares_remaining
                )
                
                if not can_sell:
                    # Log rejected trade (Guiding Principles 3.5)
                    self.rejected_trades.append({
                        'timestamp': current_date,
                        'ticker': pos_ticker,
                        'side': 'SELL',
                        'quantity': trade.shares_remaining,
                        'reason': sell_reason
                    })
                    continue
                
                # Apply transaction costs (Guiding Principles 3.3)
                actual_exit, net_proceeds = self._apply_transaction_costs(
                    exit_price, 'SELL', trade.shares_remaining
                )
                
                # Close trade
                result = self.risk_manager.close_trade(
                    trade=trade,
                    exit_date=current_date,
                    exit_price=actual_exit,
                    exit_reason=reason
                )
                
                # Update position tracking (Guiding Principles 3.4)
                self.risk_manager.update_position_on_sell(
                    pos_ticker, trade.shares_remaining, net_proceeds
                )
                
                # Log trade to transaction log (Guiding Principles 1, 3.5)
                indicators = {
                    'ema_10': current_row.get('ema_10', 0),
                    'ema_20': current_row.get('ema_20', 0),
                    'atr': current_row.get('atr', 0),
                    'rsi': current_row.get('rsi', 0)
                }
                self.trade_log.log_sell(
                    timestamp=current_date,
                    symbol=pos_ticker,
                    quantity=trade.shares_remaining,
                    exec_price=actual_exit,
                    indicators=indicators,
                    remark=f"{reason}: {trade.strategy}"
                )
                
                result['commission'] = actual_exit * trade.shares_remaining * self.commission_pct
                trades.append(result)
                
                if pos_ticker in open_positions:
                    del open_positions[pos_ticker]
            
            # Check for new signals
            while signal_idx < len(signals):
                strategy_type, signal = signals[signal_idx]
                signal_date = signal.date if hasattr(signal, 'date') else signal.date
                
                # Guiding Principles 3.2: Signal must form before entry
                # If signal is in the future, stop processing
                if signal_date > current_date:
                    break
                
                # If signal is today, process it
                if signal_date == current_date:
                    # Get signal details - use close price (Guiding Principles 3.2)
                    entry_price = signal.entry_price if hasattr(signal, 'entry_price') else current_row['close']
                    stop_price = signal.stop_loss if hasattr(signal, 'stop_loss') else entry_price * 0.95
                    
                    # Get ATR from signal or calculate from current data
                    if hasattr(signal, 'atr'):
                        atr = signal.atr
                    else:
                        atr = current_row.get('atr', (entry_price - stop_price) / 1.5)
                    
                    # Apply transaction costs to get actual entry price (Guiding Principles 3.3)
                    actual_entry, total_cost = self._apply_transaction_costs(
                        entry_price, 'BUY', 1  # Per-share calculation
                    )
                    
                    # Calculate position size
                    pos_size = calculate_position_size(
                        account_value=self.risk_manager.state.cash_balance,  # Use cash balance (Guiding Principles 3.4)
                        entry_price=actual_entry,
                        stop_price=stop_price,
                        atr=atr
                    )
                    
                    # Calculate required capital
                    required_capital = actual_entry * pos_size.shares * (1 + self.commission_pct)
                    
                    # Check if we can open new trade (Guiding Principles 3.4)
                    can_open, reason = self.risk_manager.can_open_trade(
                        required_capital=required_capital,
                        ticker=ticker
                    )
                    
                    # Check fill reliability (Guiding Principles 3.3)
                    fill_ok = self._check_fill_reliability()
                    
                    if not fill_ok:
                        # Log rejected trade (Guiding Principles 3.5)
                        self.rejected_trades.append({
                            'timestamp': current_date,
                            'ticker': ticker,
                            'side': 'BUY',
                            'quantity': pos_size.shares,
                            'reason': 'Fill reliability simulation - order not filled'
                        })
                    elif can_open and ticker not in open_positions and pos_size.shares > 0:
                        # Open trade
                        trade = self.risk_manager.open_trade(
                            ticker=ticker,
                            strategy=strategy_type,
                            entry_date=current_date,
                            entry_price=actual_entry,
                            shares=pos_size.shares,
                            stop_price=stop_price,
                            atr=atr
                        )
                        
                        open_positions[ticker] = trade
                        
                        # Update position tracking (Guiding Principles 3.4)
                        self.risk_manager.update_position_on_buy(
                            ticker, pos_size.shares, required_capital
                        )
                        
                        # Log trade to transaction log (Guiding Principles 1, 3.5)
                        indicators = {
                            'ema_10': current_row.get('ema_10', 0),
                            'ema_20': current_row.get('ema_20', 0),
                            'ema_50': current_row.get('ema_50', 0),
                            'atr': atr,
                            'rvol': current_row.get('rvol', 0)
                        }
                        self.trade_log.log_buy(
                            timestamp=current_date,
                            symbol=ticker,
                            quantity=pos_size.shares,
                            exec_price=actual_entry,
                            indicators=indicators,
                            remark=f"{strategy_type}: {signal.reason if hasattr(signal, 'reason') else 'Signal generated'}"
                        )
                    
                    elif not can_open:
                        # Log rejected trade (Guiding Principles 3.5)
                        self.rejected_trades.append({
                            'timestamp': current_date,
                            'ticker': ticker,
                            'side': 'BUY',
                            'quantity': pos_size.shares,
                            'reason': reason
                        })
                
                signal_idx += 1
            
            # Update equity
            current_equity = self.risk_manager.state.cash_balance
            
            # Add unrealized P&L from open positions
            for pos_ticker, trade in open_positions.items():
                unrealized = (current_row['close'] - trade.entry_price) * trade.shares_remaining
                current_equity += unrealized
            
            equity.append(current_equity)
            equity_dates.append(current_date)
        
        # Close any remaining open positions at end of backtest
        for pos_ticker, trade in open_positions.items():
            last_price = df['close'].iloc[-1]
            actual_exit, net_proceeds = self._apply_transaction_costs(
                last_price, 'SELL', trade.shares_remaining
            )
            
            result = self.risk_manager.close_trade(
                trade=trade,
                exit_date=df.index[-1],
                exit_price=actual_exit,
                exit_reason='end_of_backtest'
            )
            
            # Log final trade (Guiding Principles 3.5)
            self.trade_log.log_sell(
                timestamp=df.index[-1],
                symbol=pos_ticker,
                quantity=trade.shares_remaining,
                exec_price=actual_exit,
                indicators={},
                remark="End of backtest - forced close"
            )
            
            trades.append(result)
        
        # Create equity curve
        equity_curve = pd.Series(equity, index=equity_dates)
        
        return trades, equity_curve
    
    def _calculate_metrics(self, equity_curve: pd.Series, trades: List[Dict]) -> Dict:
        """
        Calculate performance metrics
        
        Args:
            equity_curve: Series of equity values
            trades: List of trade dictionaries
            
        Returns:
            Dictionary of performance metrics
        """
        if len(equity_curve) < 2:
            return {}
        
        # Basic metrics
        initial = equity_curve.iloc[0]
        final = equity_curve.iloc[-1]
        total_return = (final - initial) / initial
        
        # Calculate returns
        returns = equity_curve.pct_change().dropna()
        
        # Sharpe ratio (annualized)
        if returns.std() > 0:
            sharpe = returns.mean() / returns.std() * np.sqrt(252)
        else:
            sharpe = 0
        
        # Sortino ratio
        downside_returns = returns[returns < 0]
        if len(downside_returns) > 0 and downside_returns.std() > 0:
            sortino = returns.mean() / downside_returns.std() * np.sqrt(252)
        else:
            sortino = 0
        
        # Maximum drawdown
        rolling_max = equity_curve.expanding().max()
        drawdown = (equity_curve - rolling_max) / rolling_max
        max_drawdown = drawdown.min()
        
        # Trade statistics
        if trades:
            winning_trades = [t for t in trades if t['pnl'] > 0]
            losing_trades = [t for t in trades if t['pnl'] <= 0]
            
            win_rate = len(winning_trades) / len(trades) if trades else 0
            avg_win = np.mean([t['pnl_pct'] for t in winning_trades]) if winning_trades else 0
            avg_loss = np.mean([t['pnl_pct'] for t in losing_trades]) if losing_trades else 0
            
            # Profit factor
            total_wins = sum([t['pnl'] for t in winning_trades])
            total_losses = abs(sum([t['pnl'] for t in losing_trades]))
            profit_factor = total_wins / total_losses if total_losses > 0 else float('inf')
            
            # Average trade duration
            avg_duration = np.mean([t['days_held'] for t in trades]) if trades else 0
        else:
            win_rate = 0
            avg_win = 0
            avg_loss = 0
            profit_factor = 0
            avg_duration = 0
        
        return {
            'initial_capital': initial,
            'final_capital': final,
            'total_return': total_return,
            'total_return_pct': total_return * 100,
            'sharpe_ratio': sharpe,
            'sortino_ratio': sortino,
            'max_drawdown': max_drawdown,
            'max_drawdown_pct': max_drawdown * 100,
            'total_trades': len(trades),
            'winning_trades': len([t for t in trades if t['pnl'] > 0]),
            'losing_trades': len([t for t in trades if t['pnl'] <= 0]),
            'win_rate': win_rate,
            'win_rate_pct': win_rate * 100,
            'avg_win_pct': avg_win * 100,
            'avg_loss_pct': avg_loss * 100,
            'profit_factor': profit_factor,
            'avg_duration_days': avg_duration
        }
    
    def run_multi_asset_backtest(self,
                                 all_data: Dict[str, Dict[str, pd.DataFrame]],
                                 hourly_data: Dict[str, pd.DataFrame] = None,
                                 strategy_type: str = 'both') -> Dict[str, BacktestResult]:
        """
        Run backtest across multiple asset classes
        
        Args:
            all_data: Nested dict of asset_class -> ticker -> DataFrame
            hourly_data: Dict of ticker -> hourly DataFrame
            strategy_type: 'breakout', 'ep', or 'both'
            
        Returns:
            Dictionary of results by ticker
        """
        results = {}
        
        for asset_class, tickers_data in all_data.items():
            print(f"\n{'='*50}")
            print(f"Backtesting {asset_class}")
            print(f"{'='*50}")
            
            for ticker, df in tickers_data.items():
                df_hourly = hourly_data.get(ticker) if hourly_data else None
                
                result = self.run_backtest(
                    ticker=ticker,
                    df=df,
                    asset_class=asset_class,
                    strategy_type=strategy_type,
                    df_hourly=df_hourly
                )
                
                results[ticker] = result
        
        return results
    
    def get_summary_report(self) -> pd.DataFrame:
        """
        Generate summary report of all backtests
        
        Returns:
            DataFrame with summary metrics
        """
        summary_data = []
        
        for ticker, result in self.results.items():
            summary_data.append({
                'Ticker': ticker,
                'Asset Class': result.asset_class,
                'Strategy': result.strategy,
                'Total Return (%)': result.metrics.get('total_return_pct', 0),
                'Sharpe Ratio': result.metrics.get('sharpe_ratio', 0),
                'Max Drawdown (%)': result.metrics.get('max_drawdown_pct', 0),
                'Total Trades': result.metrics.get('total_trades', 0),
                'Win Rate (%)': result.metrics.get('win_rate_pct', 0),
                'Profit Factor': result.metrics.get('profit_factor', 0),
                'Avg Win (%)': result.metrics.get('avg_win_pct', 0),
                'Avg Loss (%)': result.metrics.get('avg_loss_pct', 0)
            })
        
        return pd.DataFrame(summary_data)
    
    def save_trade_log(self, path: str = None) -> str:
        """
        Save trade log to CSV file (Guiding Principles 1, 3.5)
        
        Args:
            path: Path to save file
            
        Returns:
            Path to saved file
        """
        return self.trade_log.save_csv(path)
    
    def get_trade_log_dataframe(self) -> pd.DataFrame:
        """
        Get trade log as DataFrame
        
        Returns:
            DataFrame with all trade log entries
        """
        return self.trade_log.to_dataframe()
    
    def get_rejected_trades(self) -> List[Dict]:
        """
        Get list of rejected trades (Guiding Principles 3.5)
        
        Returns:
            List of rejected trade dictionaries
        """
        return self.rejected_trades
    
    def get_backtest_integrity_report(self) -> Dict:
        """
        Generate backtest integrity report (Guiding Principles 4)
        
        Returns:
            Dictionary with integrity check results
        """
        return {
            'stop_loss_enforced': True,  # Guiding Principles 3.1
            'use_close_prices': BACKTEST_INTEGRITY.get('use_close_prices', True),  # Guiding Principles 3.2
            'transaction_costs_applied': {
                'commission': self.commission_pct,
                'slippage': self.slippage_pct,
                'spread': self.spread_pct,
                'fill_reliability': self.fill_reliability
            },  # Guiding Principles 3.3
            'position_sizing_integrity': {
                'balance_check': RISK_CONFIG.get('enforce_balance_check', True),
                'sellable_units_check': RISK_CONFIG.get('enforce_sellable_units', True)
            },  # Guiding Principles 3.4
            'transparency': {
                'total_executions': len(self.trade_log.entries),
                'rejected_trades': len(self.rejected_trades),
                'log_all_executions': BACKTEST_INTEGRITY.get('log_all_executions', True)
            },  # Guiding Principles 3.5
            'max_drawdown_reported': True,  # Guiding Principles 4
            'config_version': BACKTEST_INTEGRITY.get('version', '1.0')
        }


if __name__ == "__main__":
    # Test the backtest engine
    import yfinance as yf
    
    print("Testing Backtest Engine...")
    
    # Fetch test data
    ticker = "NVDA"
    df = yf.download(ticker, start="2020-01-01", end="2025-01-01", progress=False)
    df.columns = [col.lower() if isinstance(col, str) else col[0].lower() for col in df.columns]
    
    # Run backtest
    engine = BacktestEngine(initial_capital=100_000)
    result = engine.run_backtest(
        ticker=ticker,
        df=df,
        asset_class="US_Stocks",
        strategy_type='breakout'
    )
    
    print(f"\nBacktest Results for {ticker}:")
    print(f"  Total Return: {result.metrics['total_return_pct']:.1f}%")
    print(f"  Sharpe Ratio: {result.metrics['sharpe_ratio']:.2f}")
    print(f"  Max Drawdown: {result.metrics['max_drawdown_pct']:.1f}%")
    print(f"  Total Trades: {result.metrics['total_trades']}")
    print(f"  Win Rate: {result.metrics['win_rate_pct']:.1f}%")
    print(f"  Profit Factor: {result.metrics['profit_factor']:.2f}")