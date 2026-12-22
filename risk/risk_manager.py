"""
Risk Manager Module for Christian Qullamaggie Strategy

Implements Guiding Principles:
- 3.1: Never Ignore Risk Management (stop-loss, max drawdown limits)
- 3.4: Position Sizing Integrity (balance check, sellable units)
- 3.5: Transparency Requirements (log every execution)

Features:
- Stop loss management (ATR-based, trailing)
- Circuit breakers (halt after consecutive losses)
- Position tracking with sellable units enforcement
- Drawdown monitoring with max limit
- Balance verification before trades
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config_loader import RISK_CONFIG, EXIT_CONFIG
from indicators.moving_averages import calculate_ema


class TradeStatus(Enum):
    OPEN = "open"
    CLOSED = "closed"
    STOPPED = "stopped"
    SCALED = "scaled"


@dataclass
class Trade:
    """Data class for tracking individual trades"""
    trade_id: int
    ticker: str
    strategy: str  # 'breakout' or 'ep'
    entry_date: datetime
    entry_price: float
    shares: int
    stop_price: float
    atr: float
    status: TradeStatus = TradeStatus.OPEN
    
    # Exit tracking
    exit_date: Optional[datetime] = None
    exit_price: Optional[float] = None
    exit_reason: Optional[str] = None
    
    # Scale-out tracking
    shares_remaining: int = field(init=False)
    scaled_out: bool = False
    breakeven_moved: bool = False
    
    # P&L tracking
    pnl: float = 0.0
    pnl_pct: float = 0.0
    max_favorable: float = 0.0  # Maximum favorable excursion
    max_adverse: float = 0.0    # Maximum adverse excursion
    
    def __post_init__(self):
        self.shares_remaining = self.shares


@dataclass
class RiskState:
    """Track overall risk state"""
    account_value: float
    peak_value: float
    current_drawdown: float
    max_drawdown: float
    consecutive_losses: int
    total_trades: int
    winning_trades: int
    losing_trades: int
    is_halted: bool
    halt_reason: str
    # Position sizing integrity (Guiding Principles 3.4)
    sellable_units: Dict  # symbol -> quantity available to sell
    cash_balance: float   # Available cash for new positions


class RiskManager:
    """
    Risk Manager for Qullamaggie Strategy
    
    Implements:
    - Dynamic stop loss management
    - Trailing stops using EMA
    - Circuit breakers
    - Position tracking
    """
    
    def __init__(self, 
                 initial_capital: float,
                 config: Dict = None,
                 exit_config: Dict = None):
        self.initial_capital = initial_capital
        self.config = config or RISK_CONFIG
        self.exit_config = exit_config or EXIT_CONFIG
        
        # Trade tracking
        self.trades: Dict[int, Trade] = {}
        self.open_trades: List[int] = []
        self.trade_counter = 0
        
        # Risk state
        self.state = RiskState(
            account_value=initial_capital,
            peak_value=initial_capital,
            current_drawdown=0.0,
            max_drawdown=0.0,
            consecutive_losses=0,
            total_trades=0,
            winning_trades=0,
            losing_trades=0,
            is_halted=False,
            halt_reason="",
            # Position sizing integrity (Guiding Principles 3.4)
            sellable_units={},  # symbol -> quantity available to sell
            cash_balance=initial_capital  # Available cash for new positions
        )
        
        # Circuit breaker
        self.daily_pnl = {}
        self.daily_trades = {}
    
    def open_trade(self,
                   ticker: str,
                   strategy: str,
                   entry_date: datetime,
                   entry_price: float,
                   shares: int,
                   stop_price: float,
                   atr: float) -> Trade:
        """
        Open a new trade
        
        Args:
            ticker: Ticker symbol
            strategy: Strategy name ('breakout' or 'ep')
            entry_date: Entry date/time
            entry_price: Entry price
            shares: Number of shares
            stop_price: Initial stop loss price
            atr: ATR at entry
            
        Returns:
            Trade object
        """
        self.trade_counter += 1
        
        trade = Trade(
            trade_id=self.trade_counter,
            ticker=ticker,
            strategy=strategy,
            entry_date=entry_date,
            entry_price=entry_price,
            shares=shares,
            stop_price=stop_price,
            atr=atr
        )
        
        self.trades[self.trade_counter] = trade
        self.open_trades.append(self.trade_counter)
        self.state.total_trades += 1
        
        return trade
    
    def check_stop_loss(self, trade: Trade, low: float, high: float, close: float) -> Tuple[bool, str]:
        """
        Check if stop loss is hit
        
        Args:
            trade: Trade object
            low: Current bar low
            high: Current bar high
            close: Current bar close
            
        Returns:
            Tuple of (stop_hit, reason)
        """
        if trade.status != TradeStatus.OPEN:
            return False, ""
        
        # Check if price hit stop
        if low <= trade.stop_price:
            return True, "stop_loss"
        
        return False, ""
    
    def update_trailing_stop(self, trade: Trade, df: pd.DataFrame, current_idx: int) -> float:
        """
        Update trailing stop based on EMA
        
        Not used: the engine never calls this. Its exits are the check_* methods.
        
        Qullamaggie's exit rules:
        - After 5 days, scale out 1/3 and move stop to breakeven
        - Trail remaining using EMA10
        - Final exit when price closes below EMA20
        
        Args:
            trade: Trade object
            df: DataFrame with price and EMA data
            current_idx: Current index position
            
        Returns:
            Updated stop price
        """
        if trade.status != TradeStatus.OPEN:
            return trade.stop_price
        
        days_held = (current_idx - trade.entry_date).days if hasattr(current_idx, 'days') else 0
        
        # Get current prices
        current_close = df['close'].iloc[current_idx] if isinstance(current_idx, int) else df.loc[current_idx, 'close']
        ema_10 = df['ema_10'].iloc[current_idx] if isinstance(current_idx, int) else df.loc[current_idx, 'ema_10']
        ema_20 = df['ema_20'].iloc[current_idx] if isinstance(current_idx, int) else df.loc[current_idx, 'ema_20']
        
        # Update max favorable excursion
        if current_close > trade.entry_price:
            mfe = (current_close - trade.entry_price) / trade.entry_price
            trade.max_favorable = max(trade.max_favorable, mfe)
        
        # Update max adverse excursion
        if current_close < trade.entry_price:
            mae = (trade.entry_price - current_close) / trade.entry_price
            trade.max_adverse = max(trade.max_adverse, mae)
        
        # After scale-out days, move stop to breakeven
        if days_held >= self.exit_config['scale_out_days'] and not trade.breakeven_moved:
            trade.stop_price = trade.entry_price
            trade.breakeven_moved = True
        
        # Trail using EMA10 (for remaining position after scale-out)
        if trade.scaled_out and trade.breakeven_moved:
            # Use EMA10 as trailing stop
            new_stop = min(ema_10, ema_20 * 0.98)  # Slightly below EMA
            if new_stop > trade.stop_price:
                trade.stop_price = new_stop
        
        return trade.stop_price
    
    def check_scale_out(self, trade: Trade, current_date: datetime, current_price: float) -> Tuple[bool, int]:
        """
        Check if it's time to scale out of position
        
        Enhanced exit strategy:
        - Scale out 50% at day 3 (profit)
        - Scale out 25% more at day 5 (if still profitable)
        
        Args:
            trade: Trade object
            current_date: Current date
            current_price: Current price
            
        Returns:
            Tuple of (should_scale, shares_to_sell)
        """
        if not self.exit_config.get('scale_out_enabled', True):
            return False, 0
        
        if trade.scaled_out or trade.status != TradeStatus.OPEN:
            return False, 0
        
        days_held = (current_date - trade.entry_date).days
        
        # First scale out: 50% at day 3 if profitable
        if not hasattr(trade, 'first_scale_done') or not trade.first_scale_done:
            if days_held >= self.exit_config.get('scale_out_days', 3):
                if current_price > trade.entry_price:
                    trade.first_scale_done = True
                    shares_to_sell = int(trade.shares_remaining * self.exit_config.get('scale_out_pct', 0.50))
                    return True, shares_to_sell
        
        # Second scale out: 25% at day 5 if still profitable
        if hasattr(trade, 'first_scale_done') and trade.first_scale_done:
            if not hasattr(trade, 'second_scale_done') or not trade.second_scale_done:
                if days_held >= self.exit_config.get('scale_out_2_days', 5):
                    if current_price > trade.entry_price:
                        trade.second_scale_done = True
                        shares_to_sell = int(trade.shares_remaining * self.exit_config.get('scale_out_2_pct', 0.25))
                        return True, shares_to_sell
        
        return False, 0
    
    def check_time_based_exit(self, trade: Trade, current_date: datetime) -> Tuple[bool, str]:
        """
        Check if time-based exit should trigger (exit after N days)
        
        Args:
            trade: Trade object
            current_date: Current date
            
        Returns:
            Tuple of (should_exit, reason)
        """
        if not self.exit_config.get('time_exit_enabled', True):
            return False, ""
        
        if trade.status != TradeStatus.OPEN:
            return False, ""
        
        days_held = (current_date - trade.entry_date).days
        max_days = self.exit_config.get('time_based_exit_days', 20)
        
        if days_held >= max_days:
            return True, f"time_exit_{max_days}days"
        
        return False, ""
    
    def check_ema_exit(self, trade: Trade, close: float, ema_10: float, ema_20: float) -> Tuple[bool, str]:
        """
        Check EMA-based exit conditions
        
        Args:
            trade: Trade object
            close: Current close price
            ema_10: EMA10 value
            ema_20: EMA20 value
            
        Returns:
            Tuple of (should_exit, reason)
        """
        if trade.status != TradeStatus.OPEN:
            return False, ""
        
        # If scaled out, check EMA10 exit
        if trade.scaled_out and self.exit_config.get('ema10_exit_after_scale_enabled', True):
            if close < ema_10:
                return True, "ema_10_exit"
        
        # Final exit: close below EMA20
        if close < ema_20:
            return True, "ema_20_exit"
        
        return False, ""
    
    def close_trade(self,
                    trade: Trade,
                    exit_date: datetime,
                    exit_price: float,
                    exit_reason: str) -> Dict:
        """
        Close a trade and update risk state
        
        Args:
            trade: Trade object
            exit_date: Exit date
            exit_price: Exit price
            exit_reason: Reason for exit
            
        Returns:
            Dictionary with trade results
        """
        trade.exit_date = exit_date
        trade.exit_price = exit_price
        trade.exit_reason = exit_reason
        trade.status = TradeStatus.CLOSED
        
        # Calculate P&L
        trade.pnl = (exit_price - trade.entry_price) * trade.shares_remaining
        trade.pnl_pct = (exit_price - trade.entry_price) / trade.entry_price
        
        # Update risk state
        self.state.account_value += trade.pnl
        
        if trade.pnl > 0:
            self.state.winning_trades += 1
            self.state.consecutive_losses = 0
        else:
            self.state.losing_trades += 1
            self.state.consecutive_losses += 1
        
        # Update peak and drawdown
        if self.state.account_value > self.state.peak_value:
            self.state.peak_value = self.state.account_value
        
        self.state.current_drawdown = (self.state.peak_value - self.state.account_value) / self.state.peak_value
        self.state.max_drawdown = max(self.state.max_drawdown, self.state.current_drawdown)
        
        # Remove from open trades
        if trade.trade_id in self.open_trades:
            self.open_trades.remove(trade.trade_id)
        
        # Check circuit breaker
        self._check_circuit_breaker()
        
        return {
            'trade_id': trade.trade_id,
            'ticker': trade.ticker,
            'pnl': trade.pnl,
            'pnl_pct': trade.pnl_pct,
            'exit_reason': exit_reason,
            'days_held': (exit_date - trade.entry_date).days if isinstance(exit_date, datetime) else 0
        }
    
    def _check_circuit_breaker(self):
        """
        Check if circuit breaker should be triggered
        
        Halt trading after N consecutive losses
        """
        if self.state.consecutive_losses >= self.config['circuit_breaker_losses']:
            self.state.is_halted = True
            self.state.halt_reason = f"Circuit breaker: {self.state.consecutive_losses} consecutive losses"
    
    def reset_circuit_breaker(self):
        """Reset circuit breaker after a cooling period"""
        self.state.is_halted = False
        self.state.halt_reason = ""
        self.state.consecutive_losses = 0
    
    def can_open_trade(self, required_capital: float = None, ticker: str = None) -> Tuple[bool, str]:
        """
        Check if new trades can be opened (Guiding Principles 3.4)
        
        Args:
            required_capital: Capital required for the trade
            ticker: Ticker symbol to check for existing positions
            
        Returns:
            Tuple of (can_open, reason)
        """
        if self.state.is_halted:
            return False, self.state.halt_reason
        
        # Check drawdown limit (Guiding Principles 3.1)
        max_dd_limit = self.config.get('max_drawdown_limit', 0.20)
        if self.state.current_drawdown > max_dd_limit:
            return False, f"Max drawdown exceeded ({self.state.current_drawdown*100:.1f}% > {max_dd_limit*100:.0f}%)"
        
        # Check balance before buying (Guiding Principles 3.4)
        if required_capital is not None:
            if self.config.get('enforce_balance_check', True):
                if self.state.cash_balance < required_capital:
                    return False, f"Insufficient capital (${self.state.cash_balance:.2f} < ${required_capital:.2f})"
        
        return True, "OK"
    
    def can_sell(self, ticker: str, quantity: float) -> Tuple[bool, str]:
        """
        Check if we can sell the requested quantity (Guiding Principles 3.4)
        
        Args:
            ticker: Ticker symbol
            quantity: Quantity to sell
            
        Returns:
            Tuple of (can_sell, reason)
        """
        if not self.config.get('enforce_sellable_units', True):
            return True, "OK"
        
        available = self.state.sellable_units.get(ticker, 0.0)
        if available < quantity:
            return False, f"Insufficient sellable units ({available:.2f} < {quantity:.2f})"
        
        return True, "OK"
    
    def update_position_on_buy(self, ticker: str, quantity: float, cost: float):
        """
        Update position tracking after a BUY (Guiding Principles 3.4)
        
        Args:
            ticker: Ticker symbol
            quantity: Quantity bought
            cost: Total cost (including commission and slippage)
        """
        # Update sellable units
        if ticker not in self.state.sellable_units:
            self.state.sellable_units[ticker] = 0.0
        self.state.sellable_units[ticker] += quantity
        
        # Update cash balance
        self.state.cash_balance -= cost
    
    def update_position_on_sell(self, ticker: str, quantity: float, proceeds: float):
        """
        Update position tracking after a SELL (Guiding Principles 3.4)
        
        Args:
            ticker: Ticker symbol
            quantity: Quantity sold
            proceeds: Total proceeds (after commission and slippage)
        """
        # Update sellable units
        if ticker in self.state.sellable_units:
            self.state.sellable_units[ticker] = max(0.0, self.state.sellable_units[ticker] - quantity)
        
        # Update cash balance
        self.state.cash_balance += proceeds
    
    def get_sellable_units(self, ticker: str) -> float:
        """
        Get current sellable units for a ticker
        
        Args:
            ticker: Ticker symbol
            
        Returns:
            Available quantity to sell
        """
        return self.state.sellable_units.get(ticker, 0.0)
    
    def get_cash_balance(self) -> float:
        """
        Get current cash balance
        
        Returns:
            Available cash
        """
        return self.state.cash_balance
    
    def get_risk_report(self) -> Dict:
        """
        Generate risk report
        
        Returns:
            Dictionary with risk metrics
        """
        win_rate = self.state.winning_trades / self.state.total_trades if self.state.total_trades > 0 else 0
        
        return {
            'account_value': self.state.account_value,
            'peak_value': self.state.peak_value,
            'current_drawdown': self.state.current_drawdown,
            'max_drawdown': self.state.max_drawdown,
            'total_trades': self.state.total_trades,
            'winning_trades': self.state.winning_trades,
            'losing_trades': self.state.losing_trades,
            'win_rate': win_rate,
            'consecutive_losses': self.state.consecutive_losses,
            'open_trades': len(self.open_trades),
            'is_halted': self.state.is_halted,
            'halt_reason': self.state.halt_reason
        }
    
    def calculate_daily_pnl(self, date: datetime, positions: Dict) -> float:
        """
        Calculate daily P&L for all open positions
        
        Args:
            date: Current date
            positions: Dictionary of current positions
            
        Returns:
            Daily P&L
        """
        daily_pnl = 0.0
        
        for trade_id in self.open_trades:
            trade = self.trades[trade_id]
            if trade.ticker in positions:
                current_price = positions[trade.ticker]
                unrealized = (current_price - trade.entry_price) * trade.shares_remaining
                daily_pnl += unrealized
        
        return daily_pnl


if __name__ == "__main__":
    # Test the risk manager
    print("Testing Risk Manager...")
    
    rm = RiskManager(initial_capital=100_000)
    
    # Open a trade
    trade = rm.open_trade(
        ticker="NVDA",
        strategy="breakout",
        entry_date=datetime(2024, 1, 15),
        entry_price=500.0,
        shares=40,
        stop_price=480.0,
        atr=15.0
    )
    
    print(f"\nOpened trade: {trade.trade_id}")
    print(f"  Ticker: {trade.ticker}")
    print(f"  Entry: ${trade.entry_price:.2f}")
    print(f"  Shares: {trade.shares}")
    print(f"  Stop: ${trade.stop_price:.2f}")
    
    # Check if can open another trade
    can_open, reason = rm.can_open_trade()
    print(f"\nCan open new trade: {can_open} ({reason})")
    
    # Simulate price movement and check stop
    stop_hit, stop_reason = rm.check_stop_loss(trade, low=475, high=495, close=490)
    print(f"\nStop hit: {stop_hit} ({stop_reason})")
    
    # Close the trade
    result = rm.close_trade(
        trade=trade,
        exit_date=datetime(2024, 1, 20),
        exit_price=520.0,
        exit_reason="profit_target"
    )
    
    print(f"\nClosed trade:")
    print(f"  P&L: ${result['pnl']:.2f}")
    print(f"  P&L %: {result['pnl_pct']*100:.1f}%")
    print(f"  Days held: {result['days_held']}")
    
    # Get risk report
    report = rm.get_risk_report()
    print(f"\nRisk Report:")
    for key, value in report.items():
        if isinstance(value, float):
            print(f"  {key}: {value:.4f}")
        else:
            print(f"  {key}: {value}")