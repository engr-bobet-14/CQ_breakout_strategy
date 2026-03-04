"""
Position Sizing Module for Christian Qullamaggie Strategy

Implements Qullamaggie's risk management rules:
- Position size: 10-20% of account
- Max risk per trade: 0.25-1% of account
- Stop loss distance: max 1-1.5x ATR
"""

import pandas as pd
import numpy as np
from typing import Dict, Optional, Tuple
from dataclasses import dataclass

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config_loader import RISK_CONFIG


@dataclass
class PositionSize:
    """Data class for position sizing results"""
    shares: int
    position_value: float
    risk_amount: float
    risk_pct: float
    position_pct: float
    stop_price: float
    stop_distance_pct: float


def calculate_position_size(
    account_value: float,
    entry_price: float,
    stop_price: float,
    atr: float = None,
    max_position_pct: float = None,
    max_risk_pct: float = None,
    max_stop_atr_multiplier: float = None
) -> PositionSize:
    """
    Calculate position size based on Qullamaggie's risk rules
    
    The position size is determined by:
    1. Maximum position as % of account (10-20%)
    2. Maximum risk as % of account (0.25-1%)
    3. Stop loss distance (max 1-1.5x ATR)
    
    Args:
        account_value: Total account value
        entry_price: Entry price
        stop_price: Stop loss price
        atr: Average True Range (optional, for validation)
        max_position_pct: Maximum position as % of account
        max_risk_pct: Maximum risk as % of account
        max_stop_atr_multiplier: Maximum stop distance as ATR multiplier
        
    Returns:
        PositionSize object with sizing details
    """
    # Use config defaults if not provided
    max_position_pct = max_position_pct or RISK_CONFIG['max_position_pct']
    max_risk_pct = max_risk_pct or RISK_CONFIG['max_risk_per_trade']
    max_stop_atr_multiplier = max_stop_atr_multiplier or RISK_CONFIG['stop_atr_multiplier']
    
    # Calculate stop distance
    stop_distance = abs(entry_price - stop_price)
    stop_distance_pct = stop_distance / entry_price
    
    # Validate stop distance against ATR
    if atr is not None:
        max_stop_distance = atr * max_stop_atr_multiplier
        if stop_distance > max_stop_distance:
            # Adjust stop to max allowed
            stop_price = entry_price - max_stop_distance
            stop_distance = max_stop_distance
            stop_distance_pct = stop_distance / entry_price
    
    # Calculate max position value (20% of account)
    max_position_value = account_value * max_position_pct
    
    # Calculate max risk amount (1% of account)
    max_risk_amount = account_value * max_risk_pct
    
    # Calculate shares based on risk
    # Risk per share = entry_price - stop_price
    risk_per_share = stop_distance
    shares_by_risk = int(max_risk_amount / risk_per_share) if risk_per_share > 0 else 0
    
    # Calculate shares based on max position
    shares_by_position = int(max_position_value / entry_price)
    
    # Use the smaller of the two (more conservative)
    shares = min(shares_by_risk, shares_by_position)
    
    # Calculate actual position value and risk
    position_value = shares * entry_price
    risk_amount = shares * risk_per_share
    actual_risk_pct = risk_amount / account_value
    actual_position_pct = position_value / account_value
    
    return PositionSize(
        shares=shares,
        position_value=position_value,
        risk_amount=risk_amount,
        risk_pct=actual_risk_pct,
        position_pct=actual_position_pct,
        stop_price=stop_price,
        stop_distance_pct=stop_distance_pct
    )


def calculate_max_shares(
    account_value: float,
    entry_price: float,
    stop_price: float,
    max_risk_pct: float = None
) -> int:
    """
    Calculate maximum number of shares based on risk limit
    
    Args:
        account_value: Total account value
        entry_price: Entry price
        stop_price: Stop loss price
        max_risk_pct: Maximum risk as % of account
        
    Returns:
        Maximum number of shares
    """
    max_risk_pct = max_risk_pct or RISK_CONFIG['max_risk_per_trade']
    
    risk_per_share = abs(entry_price - stop_price)
    max_risk_amount = account_value * max_risk_pct
    
    if risk_per_share <= 0:
        return 0
    
    return int(max_risk_amount / risk_per_share)


def calculate_stop_price(
    entry_price: float,
    atr: float,
    method: str = 'atr',
    low_of_day: float = None,
    atr_multiplier: float = 1.5
) -> float:
    """
    Calculate stop loss price using various methods
    
    Methods:
    - 'atr': Stop at ATR * multiplier below entry
    - 'low_of_day': Stop at low of day
    - 'percentage': Stop at fixed percentage below entry
    
    Args:
        entry_price: Entry price
        atr: Average True Range
        method: Stop calculation method
        low_of_day: Low price of the day (for 'low_of_day' method)
        atr_multiplier: ATR multiplier for stop
        
    Returns:
        Stop loss price
    """
    if method == 'atr':
        return entry_price - (atr * atr_multiplier)
    elif method == 'low_of_day' and low_of_day is not None:
        return low_of_day
    elif method == 'percentage':
        return entry_price * 0.95  # 5% stop
    else:
        return entry_price - (atr * atr_multiplier)


def validate_position_size(
    position_size: PositionSize,
    account_value: float,
    config: Dict = None
) -> Tuple[bool, str]:
    """
    Validate position size against risk rules
    
    Args:
        position_size: PositionSize object to validate
        account_value: Total account value
        config: Risk configuration dict
        
    Returns:
        Tuple of (is_valid, message)
    """
    config = config or RISK_CONFIG
    
    # Check position size limit
    if position_size.position_pct > config['max_position_pct']:
        return False, f"Position size {position_size.position_pct*100:.1f}% exceeds max {config['max_position_pct']*100:.1f}%"
    
    # Check risk limit
    if position_size.risk_pct > config['max_risk_per_trade']:
        return False, f"Risk {position_size.risk_pct*100:.2f}% exceeds max {config['max_risk_per_trade']*100:.2f}%"
    
    # Check stop distance
    if position_size.stop_distance_pct > 0.10:  # 10% max stop
        return False, f"Stop distance {position_size.stop_distance_pct*100:.1f}% is too wide"
    
    return True, "Position size valid"


def calculate_kelly_criterion(
    win_rate: float,
    avg_win: float,
    avg_loss: float
) -> float:
    """
    Calculate Kelly Criterion optimal position size
    
    Kelly % = W - (1-W)/R
    where W = win rate, R = avg win / avg loss
    
    Note: Qullamaggie's strategy has ~35% win rate but high R,
    so Kelly may still give positive results.
    
    Args:
        win_rate: Historical win rate (0-1)
        avg_win: Average winning trade return
        avg_loss: Average losing trade return
        
    Returns:
        Kelly fraction (0-1)
    """
    if avg_loss == 0:
        return 0
    
    r = avg_win / avg_loss
    kelly = win_rate - (1 - win_rate) / r
    
    # Cap at 1 and floor at 0
    kelly = max(0, min(1, kelly))
    
    # Use half Kelly for safety
    return kelly * 0.5


def adjust_for_volatility(
    base_position_size: int,
    current_atr: float,
    historical_atr: float,
    max_adjustment: float = 0.5
) -> int:
    """
    Adjust position size based on volatility regime
    
    In high volatility, reduce position size.
    In low volatility, can increase slightly.
    
    Args:
        base_position_size: Base number of shares
        current_atr: Current ATR
        historical_atr: Historical average ATR
        max_adjustment: Maximum adjustment factor
        
    Returns:
        Adjusted number of shares
    """
    if historical_atr == 0:
        return base_position_size
    
    volatility_ratio = current_atr / historical_atr
    
    # If volatility is higher, reduce position
    if volatility_ratio > 1:
        adjustment = 1 - min((volatility_ratio - 1) * 0.5, max_adjustment)
    else:
        # If volatility is lower, can increase slightly
        adjustment = 1 + min((1 - volatility_ratio) * 0.25, max_adjustment * 0.5)
    
    return int(base_position_size * adjustment)


if __name__ == "__main__":
    # Test position sizing
    print("Testing Position Sizing...")
    
    # Example: $100,000 account, buying at $50, stop at $48
    account = 100_000
    entry = 50.0
    stop = 48.0
    atr = 2.0
    
    size = calculate_position_size(account, entry, stop, atr)
    
    print(f"\nAccount Value: ${account:,.0f}")
    print(f"Entry Price: ${entry:.2f}")
    print(f"Stop Price: ${stop:.2f}")
    print(f"ATR: ${atr:.2f}")
    print(f"\nPosition Size: {size.shares} shares")
    print(f"Position Value: ${size.position_value:,.2f}")
    print(f"Position %: {size.position_pct*100:.1f}%")
    print(f"Risk Amount: ${size.risk_amount:,.2f}")
    print(f"Risk %: {size.risk_pct*100:.2f}%")
    print(f"Stop Distance: {size.stop_distance_pct*100:.1f}%")
    
    # Validate
    is_valid, msg = validate_position_size(size, account)
    print(f"\nValidation: {msg}")
    
    # Test Kelly Criterion
    print("\n--- Kelly Criterion Test ---")
    win_rate = 0.35  # Qullamaggie's expected win rate
    avg_win = 0.25   # 25% average win
    avg_loss = 0.08  # 8% average loss
    
    kelly = calculate_kelly_criterion(win_rate, avg_win, avg_loss)
    print(f"Win Rate: {win_rate*100:.0f}%")
    print(f"Avg Win: {avg_win*100:.0f}%")
    print(f"Avg Loss: {avg_loss*100:.0f}%")
    print(f"Kelly Fraction (half): {kelly*100:.1f}%")