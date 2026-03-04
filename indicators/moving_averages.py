"""
Moving Average Indicators for Christian Qullamaggie Strategy
"""

import pandas as pd
import numpy as np
from typing import Tuple


def calculate_ema(data: pd.Series, period: int) -> pd.Series:
    """
    Calculate Exponential Moving Average
    
    Args:
        data: Price series (typically close prices)
        period: EMA period
        
    Returns:
        EMA series
    """
    return data.ewm(span=period, adjust=False).mean()


def calculate_sma(data: pd.Series, period: int) -> pd.Series:
    """
    Calculate Simple Moving Average
    
    Args:
        data: Price series
        period: SMA period
        
    Returns:
        SMA series
    """
    return data.rolling(window=period).mean()


def ema_fan_out(df: pd.DataFrame, 
                fast_period: int = 10, 
                mid_period: int = 20, 
                slow_period: int = 50) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Calculate EMA fan-out pattern (bullish when EMA10 > EMA20 > EMA50)
    
    Args:
        df: DataFrame with 'close' column
        fast_period: Fast EMA period (default 10)
        mid_period: Mid EMA period (default 20)
        slow_period: Slow EMA period (default 50)
        
    Returns:
        Tuple of (DataFrame with EMA columns, boolean Series for fan-out signal)
    """
    df = df.copy()
    
    df['ema_10'] = calculate_ema(df['close'], fast_period)
    df['ema_20'] = calculate_ema(df['close'], mid_period)
    df['ema_50'] = calculate_ema(df['close'], slow_period)
    
    # Bullish fan-out: EMA10 > EMA20 > EMA50
    df['ema_fan_out_bullish'] = (
        (df['ema_10'] > df['ema_20']) & 
        (df['ema_20'] > df['ema_50'])
    )
    
    # Bearish fan-out: EMA10 < EMA20 < EMA50
    df['ema_fan_out_bearish'] = (
        (df['ema_10'] < df['ema_20']) & 
        (df['ema_20'] < df['ema_50'])
    )
    
    # Rate of change of EMAs (how fast they're spreading)
    df['ema_spread'] = (df['ema_10'] - df['ema_50']) / df['ema_50']
    
    return df, df['ema_fan_out_bullish']


def calculate_ema_slope(df: pd.DataFrame, ema_col: str, lookback: int = 5) -> pd.Series:
    """
    Calculate the slope of an EMA line
    
    Args:
        df: DataFrame with EMA column
        ema_col: Name of EMA column
        lookback: Number of periods to calculate slope
        
    Returns:
        Series with slope values
    """
    slope = (df[ema_col] - df[ema_col].shift(lookback)) / lookback
    return slope


def price_above_ema(df: pd.DataFrame, ema_period: int = 20) -> pd.Series:
    """
    Check if price is above specified EMA
    
    Args:
        df: DataFrame with 'close' column
        ema_period: EMA period
        
    Returns:
        Boolean series
    """
    ema = calculate_ema(df['close'], ema_period)
    return df['close'] > ema


def ema_crossover_signal(df: pd.DataFrame, 
                         fast_period: int = 10, 
                         slow_period: int = 20) -> pd.DataFrame:
    """
    Generate EMA crossover signals
    
    Args:
        df: DataFrame with 'close' column
        fast_period: Fast EMA period
        slow_period: Slow EMA period
        
    Returns:
        DataFrame with crossover signals
    """
    df = df.copy()
    
    df['ema_fast'] = calculate_ema(df['close'], fast_period)
    df['ema_slow'] = calculate_ema(df['close'], slow_period)
    
    # Bullish crossover: fast crosses above slow
    df['ema_cross_bull'] = (
        (df['ema_fast'] > df['ema_slow']) & 
        (df['ema_fast'].shift(1) <= df['ema_slow'].shift(1))
    )
    
    # Bearish crossover: fast crosses below slow
    df['ema_cross_bear'] = (
        (df['ema_fast'] < df['ema_slow']) & 
        (df['ema_fast'].shift(1) >= df['ema_slow'].shift(1))
    )
    
    return df


if __name__ == "__main__":
    # Test with sample data
    import numpy as np
    dates = pd.date_range('2020-01-01', periods=100, freq='D')
    prices = 100 + np.cumsum(np.random.randn(100) * 2)
    df = pd.DataFrame({'close': prices}, index=dates)
    
    df, fan_out = ema_fan_out(df)
    print(df[['close', 'ema_10', 'ema_20', 'ema_50', 'ema_fan_out_bullish']].tail(10))