"""
Volatility Indicators for Christian Qullamaggie Strategy
ATR (Average True Range) and ADR (Average Daily Range)
"""

import pandas as pd
import numpy as np


def calculate_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """
    Calculate Average True Range (ATR)
    
    ATR measures market volatility by decomposing the entire range
    of an asset price for that period.
    
    Args:
        df: DataFrame with 'high', 'low', 'close' columns
        period: ATR period (default 14)
        
    Returns:
        ATR series
    """
    df = df.copy()
    
    # Calculate True Range
    # TR = max(high - low, abs(high - prev_close), abs(low - prev_close))
    df['h-l'] = df['high'] - df['low']
    df['h-pc'] = abs(df['high'] - df['close'].shift(1))
    df['l-pc'] = abs(df['low'] - df['close'].shift(1))
    
    df['true_range'] = df[['h-l', 'h-pc', 'l-pc']].max(axis=1)
    
    # ATR is the moving average of True Range
    atr = df['true_range'].rolling(window=period).mean()
    
    return atr


def calculate_atr_pct(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """
    Calculate ATR as a percentage of price
    
    Args:
        df: DataFrame with OHLC data
        period: ATR period
        
    Returns:
        ATR percentage series
    """
    atr = calculate_atr(df, period)
    atr_pct = atr / df['close']
    return atr_pct


def calculate_adr(df: pd.DataFrame, period: int = 20) -> pd.Series:
    """
    Calculate Average Daily Range (ADR)
    
    ADR is the average of (High - Low) over a period,
    simpler than ATR but useful for gap analysis.
    
    Args:
        df: DataFrame with 'high', 'low' columns
        period: ADR period (default 20)
        
    Returns:
        ADR series
    """
    daily_range = df['high'] - df['low']
    adr = daily_range.rolling(window=period).mean()
    return adr


def calculate_adr_pct(df: pd.DataFrame, period: int = 20) -> pd.Series:
    """
    Calculate ADR as a percentage of price
    
    Args:
        df: DataFrame with OHLC data
        period: ADR period
        
    Returns:
        ADR percentage series
    """
    adr = calculate_adr(df, period)
    adr_pct = adr / df['close']
    return adr_pct


def calculate_daily_range(df: pd.DataFrame) -> pd.Series:
    """
    Calculate daily range (High - Low)
    
    Args:
        df: DataFrame with 'high', 'low' columns
        
    Returns:
        Daily range series
    """
    return df['high'] - df['low']


def calculate_range_contraction(df: pd.DataFrame, 
                                lookback: int = 10, 
                                threshold: float = 0.5) -> pd.Series:
    """
    Identify range contraction (tightening price action)
    
    This is key for Qullamaggie's consolidation detection.
    When the range is contracting relative to recent history,
    it indicates seller exhaustion.
    
    Args:
        df: DataFrame with OHLC data
        lookback: Period to compare against
        threshold: Fraction of average range to consider "tight"
        
    Returns:
        Boolean series indicating contraction
    """
    daily_range = df['high'] - df['low']
    avg_range = daily_range.rolling(window=lookback).mean()
    
    # Current range is less than threshold * average range
    contraction = daily_range < (avg_range * threshold)
    
    return contraction


def calculate_volatility_regime(df: pd.DataFrame, 
                                period: int = 20,
                                low_threshold: float = 0.25,
                                high_threshold: float = 0.75) -> pd.Series:
    """
    Classify volatility regime (low, normal, high)
    
    Args:
        df: DataFrame with OHLC data
        period: Lookback period
        low_threshold: Percentile for low volatility
        high_threshold: Percentile for high volatility
        
    Returns:
        Series with regime classification (0=low, 1=normal, 2=high)
    """
    atr_pct = calculate_atr_pct(df, period)
    
    # Rolling percentiles
    rolling_low = atr_pct.rolling(window=period*2).quantile(low_threshold)
    rolling_high = atr_pct.rolling(window=period*2).quantile(high_threshold)
    
    regime = pd.Series(1, index=df.index)  # Default normal
    
    regime[atr_pct < rolling_low] = 0  # Low volatility
    regime[atr_pct > rolling_high] = 2  # High volatility
    
    return regime


def calculate_stop_distance(df: pd.DataFrame, 
                           atr_multiplier: float = 1.5,
                           period: int = 14) -> pd.DataFrame:
    """
    Calculate stop loss distance based on ATR
    
    Args:
        df: DataFrame with OHLC data
        atr_multiplier: Multiplier for ATR
        period: ATR period
        
    Returns:
        DataFrame with stop distance columns
    """
    df = df.copy()
    df['atr'] = calculate_atr(df, period)
    df['stop_distance'] = df['atr'] * atr_multiplier
    df['stop_distance_pct'] = df['stop_distance'] / df['close']
    
    return df


if __name__ == "__main__":
    # Test with sample data
    import numpy as np
    
    np.random.seed(42)
    dates = pd.date_range('2020-01-01', periods=100, freq='D')
    
    # Generate realistic OHLC data
    close = 100 + np.cumsum(np.random.randn(100) * 2)
    high = close + np.random.rand(100) * 3
    low = close - np.random.rand(100) * 3
    
    df = pd.DataFrame({
        'high': high,
        'low': low,
        'close': close
    }, index=dates)
    
    df['atr'] = calculate_atr(df)
    df['adr'] = calculate_adr(df)
    df['atr_pct'] = calculate_atr_pct(df)
    
    print(df[['close', 'atr', 'adr', 'atr_pct']].tail(10))