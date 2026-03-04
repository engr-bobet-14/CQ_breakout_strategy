"""
Volume Indicators for Christian Qullamaggie Strategy
RVOL (Relative Volume) and Volume Analysis
"""

import pandas as pd
import numpy as np
from typing import Optional


def calculate_rvol(df: pd.DataFrame, period: int = 20) -> pd.Series:
    """
    Calculate Relative Volume (RVOL)
    
    RVOL = Current Volume / Average Volume over period
    
    For EP strategy, RVOL > 3.0 indicates massive volume spike.
    
    Args:
        df: DataFrame with 'volume' column
        period: Average volume period (default 20)
        
    Returns:
        RVOL series
    """
    avg_volume = df['volume'].rolling(window=period).mean()
    rvol = df['volume'] / avg_volume
    return rvol


def calculate_intraday_rvol(df: pd.DataFrame, 
                            period: int = 20,
                            time_col: str = None) -> pd.DataFrame:
    """
    Calculate intraday RVOL comparing volume at same time each day
    
    This is more accurate for EP strategy as it compares
    morning volume to historical morning volume.
    
    Args:
        df: DataFrame with 'volume' and datetime index
        period: Number of days to average
        time_col: Column name for time (if not using index)
        
    Returns:
        DataFrame with intraday RVOL
    """
    df = df.copy()
    
    # Extract time from index
    if time_col is None:
        df['time'] = df.index.time
    else:
        df['time'] = df[time_col].dt.time
    
    df['date'] = df.index.date
    
    # Calculate average volume for each time slot
    time_volumes = df.groupby('time')['volume'].transform(
        lambda x: x.rolling(window=period, min_periods=1).mean()
    )
    
    df['intraday_rvol'] = df['volume'] / time_volumes.shift(period)
    
    return df


def calculate_volume_ratio(df: pd.DataFrame, period: int = 20) -> pd.Series:
    """
    Calculate Volume Ratio (same as RVOL, different name)
    
    Args:
        df: DataFrame with 'volume' column
        period: Average volume period
        
    Returns:
        Volume ratio series
    """
    return calculate_rvol(df, period)


def calculate_cumulative_volume(df: pd.DataFrame, group_by_date: bool = True) -> pd.Series:
    """
    Calculate cumulative volume within each day
    
    Useful for checking if volume is front-loaded (EP characteristic).
    
    Args:
        df: DataFrame with 'volume' column and datetime index
        group_by_date: Whether to reset cumulative sum each day
        
    Returns:
        Cumulative volume series
    """
    df = df.copy()
    
    if group_by_date:
        df['date'] = df.index.date
        cumvol = df.groupby('date')['volume'].cumsum()
    else:
        cumvol = df['volume'].cumsum()
    
    return cumvol


def calculate_volume_spike(df: pd.DataFrame, 
                          threshold: float = 2.0,
                          period: int = 20) -> pd.Series:
    """
    Identify volume spikes (volume > threshold * average)
    
    Args:
        df: DataFrame with 'volume' column
        threshold: Multiplier for average volume
        period: Average volume period
        
    Returns:
        Boolean series indicating volume spikes
    """
    rvol = calculate_rvol(df, period)
    return rvol > threshold


def calculate_volume_trend(df: pd.DataFrame, period: int = 10) -> pd.Series:
    """
    Calculate volume trend (increasing or decreasing)
    
    Positive values indicate increasing volume, negative = decreasing.
    
    Args:
        df: DataFrame with 'volume' column
        period: Lookback period for trend calculation
        
    Returns:
        Volume trend series
    """
    vol_sma = df['volume'].rolling(window=period).mean()
    vol_sma_prev = vol_sma.shift(period)
    
    trend = (vol_sma - vol_sma_prev) / vol_sma_prev
    return trend


def calculate_volume_profile(df: pd.DataFrame, 
                            price_bins: int = 20,
                            period: int = 20) -> pd.DataFrame:
    """
    Calculate volume profile (volume at each price level)
    
    Useful for identifying support/resistance levels.
    
    Args:
        df: DataFrame with 'close' and 'volume' columns
        price_bins: Number of price bins
        period: Lookback period
        
    Returns:
        DataFrame with price levels and volumes
    """
    df = df.copy()
    
    # Create price bins
    price_min = df['close'].rolling(window=period).min()
    price_max = df['close'].rolling(window=period).max()
    
    bin_size = (price_max - price_min) / price_bins
    df['price_bin'] = ((df['close'] - price_min) / bin_size).fillna(0).astype(int)
    df['price_bin'] = df['price_bin'].clip(0, price_bins - 1)
    
    # Aggregate volume by price bin
    profile = df.groupby('price_bin')['volume'].sum()
    
    return profile


def check_ep_volume_criteria(df: pd.DataFrame, 
                             rvol_threshold: float = 3.0,
                             period: int = 20) -> pd.Series:
    """
    Check if volume meets EP criteria
    
    EP requires massive volume - typically 3-4x normal volume.
    
    Args:
        df: DataFrame with 'volume' column
        rvol_threshold: Minimum RVOL for EP
        period: Average volume period
        
    Returns:
        Boolean series indicating EP volume criteria met
    """
    rvol = calculate_rvol(df, period)
    return rvol >= rvol_threshold


def calculate_volume_weighted_price(df: pd.DataFrame, period: int = 20) -> pd.Series:
    """
    Calculate Volume Weighted Average Price (VWAP-like)
    
    Note: This is a simplified VWAP using rolling window,
    not true session VWAP.
    
    Args:
        df: DataFrame with 'close' and 'volume' columns
        period: Rolling window period
        
    Returns:
        Volume weighted price series
    """
    df = df.copy()
    df['vol_price'] = df['close'] * df['volume']
    
    vwap = df['vol_price'].rolling(window=period).sum() / df['volume'].rolling(window=period).sum()
    
    return vwap


def calculate_rolling_vwap(df: pd.DataFrame, period: int = 20) -> pd.Series:
    """
    Calculate rolling VWAP
    
    Args:
        df: DataFrame with 'high', 'low', 'close', 'volume' columns
        period: Rolling window
        
    Returns:
        Rolling VWAP series
    """
    df = df.copy()
    
    # Typical price
    df['typical_price'] = (df['high'] + df['low'] + df['close']) / 3
    df['vol_tp'] = df['typical_price'] * df['volume']
    
    vwap = df['vol_tp'].rolling(window=period).sum() / df['volume'].rolling(window=period).sum()
    
    return vwap


if __name__ == "__main__":
    # Test with sample data
    import numpy as np
    
    np.random.seed(42)
    dates = pd.date_range('2020-01-01', periods=100, freq='D')
    
    close = 100 + np.cumsum(np.random.randn(100) * 2)
    volume = np.random.randint(1000000, 5000000, 100)
    volume[50] = 15000000  # Volume spike
    
    df = pd.DataFrame({
        'close': close,
        'volume': volume,
        'high': close + np.random.rand(100) * 3,
        'low': close - np.random.rand(100) * 3
    }, index=dates)
    
    df['rvol'] = calculate_rvol(df)
    df['volume_spike'] = calculate_volume_spike(df, threshold=2.0)
    df['vwap'] = calculate_rolling_vwap(df)
    
    print(df[['close', 'volume', 'rvol', 'volume_spike', 'vwap']].tail(10))
    print(f"\nVolume spikes detected: {df['volume_spike'].sum()}")