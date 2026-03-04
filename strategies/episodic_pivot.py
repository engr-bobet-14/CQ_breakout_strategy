"""
Episodic Pivot (EP) Gap Strategy for Christian Qullamaggie Algorithm

This strategy identifies stocks that:
1. Gap up 10% or more with massive volume
2. Have RVOL > 3.0 in the first 15-30 minutes
3. Are driven by catalysts (earnings, FDA, regulation, etc.)
4. Break out of the opening range on 1H timeframe
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
from datetime import datetime, time

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from indicators.moving_averages import calculate_ema
from indicators.volatility import calculate_atr
from indicators.volume import calculate_rvol, check_ep_volume_criteria
from config_loader import EP_CONFIG


@dataclass
class EPSignal:
    """Data class for EP signals"""
    date: datetime
    ticker: str
    signal_type: str  # 'ep_long', 'ep_short'
    entry_price: float
    stop_loss: float
    gap_pct: float
    rvol: float
    orb_high: float
    orb_low: float
    catalyst_type: str  # 'earnings', 'fda', 'regulation', 'sector_momentum', 'unknown'
    atr: float = 0.0  # ATR at signal time


class EPStrategy:
    """
    Episodic Pivot Strategy Implementation
    
    EPs are driven by unexpected news that forces the market to instantly
    re-evaluate the company. They offer fewer setups but massive returns.
    """
    
    def __init__(self, config: Dict = None):
        self.config = config or EP_CONFIG
        
    def detect_gap(self, df: pd.DataFrame) -> Tuple[pd.Series, pd.Series]:
        """
        Detect gap up patterns
        
        Gap = (Open - Previous Close) / Previous Close
        
        Args:
            df: DataFrame with OHLCV data
            
        Returns:
            Tuple of (gap_detected, gap_percentage)
        """
        min_gap = self.config['min_gap_pct']
        
        # Calculate gap percentage
        gap_pct = (df['open'] - df['close'].shift(1)) / df['close'].shift(1)
        
        # Detect gap up
        gap_detected = gap_pct >= min_gap
        
        return gap_detected, gap_pct
    
    def detect_gap_daily(self, df: pd.DataFrame) -> Tuple[pd.Series, pd.Series]:
        """
        Detect gap on daily timeframe (for daily data)
        
        Args:
            df: DataFrame with daily OHLCV data
            
        Returns:
            Tuple of (gap_detected, gap_percentage)
        """
        return self.detect_gap(df)
    
    def detect_gap_intraday(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Detect gap using hourly data
        
        Compares first hour open to previous day's close
        
        Args:
            df: DataFrame with hourly OHLCV data
            
        Returns:
            DataFrame with gap information
        """
        df = df.copy()
        
        # Get daily close (last bar of each day)
        df['date'] = df.index.date
        df['prev_close'] = df.groupby('date')['close'].transform('last').shift(1)
        
        # Get daily open (first bar of each day)
        df['day_open'] = df.groupby('date')['open'].transform('first')
        
        # Calculate gap
        df['gap_pct'] = (df['day_open'] - df['prev_close']) / df['prev_close']
        
        # Mark first bar of each day
        df['is_first_bar'] = ~df['date'].duplicated()
        
        return df
    
    def calculate_intraday_rvol(self, df: pd.DataFrame, period: int = 20) -> pd.DataFrame:
        """
        Calculate intraday relative volume
        
        Compares volume at same time each day
        
        Args:
            df: DataFrame with hourly data
            period: Number of days for average
            
        Returns:
            DataFrame with intraday RVOL
        """
        df = df.copy()
        df['time'] = df.index.time
        df['date'] = df.index.date
        
        # Calculate average volume for each time slot across period days
        df['avg_vol_time'] = df.groupby('time')['volume'].transform(
            lambda x: x.rolling(window=period, min_periods=5).mean()
        )
        
        df['intraday_rvol'] = df['volume'] / df['avg_vol_time']
        
        return df
    
    def detect_opening_range_breakout(self, df: pd.DataFrame, 
                                       period_minutes: int = 30) -> pd.DataFrame:
        """
        Detect Opening Range Breakout (ORB)
        
        For 1H bars, period_minutes=60 means first hour range
        
        Args:
            df: DataFrame with hourly data
            period_minutes: Opening range period (30 or 60 minutes)
            
        Returns:
            DataFrame with ORB signals
        """
        df = df.copy()
        df['date'] = df.index.date
        
        # For 1H bars, first bar is the opening range
        df['bar_num'] = df.groupby('date').cumcount()
        
        # Get opening range high/low (first bar of day)
        df['orb_high'] = df.groupby('date')['high'].transform('first')
        df['orb_low'] = df.groupby('date')['low'].transform('first')
        
        # Detect breakout above ORB high
        df['orb_breakout_up'] = (
            (df['bar_num'] > 0) &  # Not the first bar
            (df['close'] > df['orb_high'])  # Close above ORB high
        )
        
        # Detect breakdown below ORB low
        df['orb_breakout_down'] = (
            (df['bar_num'] > 0) &
            (df['close'] < df['orb_low'])
        )
        
        return df
    
    def check_pre_ep_consolidation(self, df: pd.DataFrame, 
                                    lookback: int = 126) -> pd.Series:
        """
        Check if stock was consolidating before EP
        
        EPs work best on stocks that have been consolidating for 3-6 months
        
        Args:
            df: DataFrame with daily OHLCV data
            lookback: Lookback period in days
            
        Returns:
            Boolean series indicating consolidation
        """
        if len(df) < lookback:
            return pd.Series(False, index=df.index)
        
        # Calculate price range over lookback period
        rolling_high = df['high'].rolling(window=lookback).max()
        rolling_low = df['low'].rolling(window=lookback).min()
        
        # Range as percentage of current price
        range_pct = (rolling_high - rolling_low) / df['close']
        
        # Consolidation: range is less than 30% of price
        # (relatively tight trading range)
        consolidation = range_pct < 0.30
        
        return consolidation
    
    def generate_daily_signals(self, df: pd.DataFrame, 
                               ticker: str = 'UNKNOWN') -> List[EPSignal]:
        """
        Generate EP signals from daily data
        
        This is a simplified version for daily data when hourly data
        is not available.
        
        Args:
            df: DataFrame with daily OHLCV data
            ticker: Ticker symbol
            
        Returns:
            List of EPSignal objects
        """
        signals = []
        
        if len(df) < 150:  # Need enough data
            return signals
        
        df = df.copy()
        
        # Calculate indicators
        df['atr'] = calculate_atr(df, period=14)
        df['rvol'] = calculate_rvol(df, period=20)
        
        # Detect gap
        gap_detected, gap_pct = self.detect_gap_daily(df)
        
        # Check volume criteria
        volume_spike = check_ep_volume_criteria(
            df, 
            rvol_threshold=self.config['rvol_threshold'],
            period=20
        )
        
        # Check pre-EP consolidation
        pre_consolidation = self.check_pre_ep_consolidation(
            df, 
            lookback=self.config['consolidation_lookback']
        )
        
        # EP signal conditions
        df['ep_signal'] = (
            gap_detected &           # Gap up >= 10%
            volume_spike &           # RVOL >= threshold
            pre_consolidation        # Was consolidating before
        )
        
        # Generate signals
        ep_indices = df[df['ep_signal']].index
        
        for idx in ep_indices:
            row = df.loc[idx]
            
            # Entry: at the high of the gap day (breakout confirmation)
            entry_price = row['high']
            
            # Stop loss: below the low of the day or 1.5x ATR
            stop_loss = min(row['low'], row['close'] - row['atr'] * 1.5)
            
            signal = EPSignal(
                date=idx,
                ticker=ticker,
                signal_type='ep_long',
                entry_price=entry_price,
                stop_loss=stop_loss,
                gap_pct=gap_pct.loc[idx],
                rvol=row['rvol'],
                orb_high=row['high'],
                orb_low=row['low'],
                catalyst_type='unknown',  # Would need news data
                atr=row['atr']
            )
            
            signals.append(signal)
        
        return signals
    
    def generate_hourly_signals(self, df_daily: pd.DataFrame, 
                                df_hourly: pd.DataFrame,
                                ticker: str = 'UNKNOWN') -> List[EPSignal]:
        """
        Generate EP signals using hourly data for entry timing
        
        Args:
            df_daily: DataFrame with daily OHLCV data
            df_hourly: DataFrame with hourly OHLCV data
            ticker: Ticker symbol
            
        Returns:
            List of EPSignal objects
        """
        signals = []
        
        if df_hourly is None or df_hourly.empty:
            return self.generate_daily_signals(df_daily, ticker)
        
        df_daily = df_daily.copy()
        df_hourly = df_hourly.copy()
        
        # Calculate daily indicators
        df_daily['atr'] = calculate_atr(df_daily, period=14)
        df_daily['rvol'] = calculate_rvol(df_daily, period=20)
        
        # Detect gap on daily
        gap_detected, gap_pct = self.detect_gap_daily(df_daily)
        
        # Check pre-EP consolidation
        pre_consolidation = self.check_pre_ep_consolidation(df_daily)
        
        # Get EP days
        ep_days = df_daily[gap_detected & pre_consolidation].index
        
        for day in ep_days:
            day_date = day.date()
            
            # Get hourly data for this day
            day_hourly = df_hourly[df_hourly.index.date == day_date]
            
            if len(day_hourly) == 0:
                continue
            
            # Calculate intraday RVOL
            day_hourly = self.calculate_intraday_rvol(day_hourly)
            
            # Get opening range (first hour)
            first_hour = day_hourly.iloc[0] if len(day_hourly) > 0 else None
            
            if first_hour is None:
                continue
            
            # Check if first hour RVOL is high enough
            first_hour_rvol = first_hour.get('intraday_rvol', 0)
            if pd.isna(first_hour_rvol):
                first_hour_rvol = 0
            
            # Get daily data
            daily_row = df_daily.loc[day]
            
            # Look for ORB breakout in subsequent hours
            orb_high = first_hour['high']
            orb_low = first_hour['low']
            
            for i in range(1, len(day_hourly)):
                hour_bar = day_hourly.iloc[i]
                
                # Check for breakout above ORB high
                if hour_bar['close'] > orb_high:
                    # Check volume
                    hour_rvol = hour_bar.get('intraday_rvol', 0)
                    if pd.isna(hour_rvol):
                        hour_rvol = first_hour_rvol
                    
                    # Entry signal
                    entry_price = hour_bar['close']
                    stop_loss = orb_low  # Stop below opening range low
                    
                    signal = EPSignal(
                        date=hour_bar.name,
                        ticker=ticker,
                        signal_type='ep_long',
                        entry_price=entry_price,
                        stop_loss=stop_loss,
                        gap_pct=gap_pct.loc[day],
                        rvol=max(first_hour_rvol, hour_rvol),
                        orb_high=orb_high,
                        orb_low=orb_low,
                        catalyst_type='unknown'
                    )
                    
                    signals.append(signal)
                    break  # Only one signal per day
        
        return signals
    
    def generate_all_signals(self, 
                            daily_data: Dict[str, pd.DataFrame],
                            hourly_data: Dict[str, pd.DataFrame] = None) -> Dict[str, List[EPSignal]]:
        """
        Generate EP signals for multiple tickers
        
        Args:
            daily_data: Dictionary mapping ticker to daily DataFrame
            hourly_data: Dictionary mapping ticker to hourly DataFrame (optional)
            
        Returns:
            Dictionary mapping ticker to list of signals
        """
        all_signals = {}
        
        for ticker, df_daily in daily_data.items():
            print(f"  Generating EP signals for {ticker}...")
            
            df_hourly = None
            if hourly_data and ticker in hourly_data:
                df_hourly = hourly_data[ticker]
            
            if df_hourly is not None and not df_hourly.empty:
                signals = self.generate_hourly_signals(df_daily, df_hourly, ticker)
            else:
                signals = self.generate_daily_signals(df_daily, ticker)
            
            all_signals[ticker] = signals
            print(f"    Found {len(signals)} EP signals")
        
        return all_signals


def prepare_ep_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Prepare DataFrame with all indicators needed for EP strategy
    
    Args:
        df: DataFrame with OHLCV data
        
    Returns:
        DataFrame with additional indicator columns
    """
    df = df.copy()
    
    # Gap calculation
    df['gap_pct'] = (df['open'] - df['close'].shift(1)) / df['close'].shift(1)
    df['gap_up'] = df['gap_pct'] >= 0.10
    
    # Volume
    df['rvol'] = calculate_rvol(df, 20)
    df['volume_spike'] = df['rvol'] >= 3.0
    
    # Volatility
    df['atr'] = calculate_atr(df, 14)
    
    # Pre-EP consolidation
    rolling_high = df['high'].rolling(window=126).max()
    rolling_low = df['low'].rolling(window=126).min()
    df['range_6m'] = (rolling_high - rolling_low) / df['close']
    df['consolidating'] = df['range_6m'] < 0.30
    
    # EP signal
    df['ep_signal'] = df['gap_up'] & df['volume_spike'] & df['consolidating']
    
    return df


if __name__ == "__main__":
    # Test the strategy
    import yfinance as yf
    
    print("Testing EP Strategy...")
    
    # Fetch test data
    ticker = "NVDA"
    df_daily = yf.download(ticker, start="2020-01-01", end="2025-01-01", progress=False)
    df_daily.columns = [col.lower() if isinstance(col, str) else col[0].lower() for col in df_daily.columns]
    
    # Try to fetch hourly data
    try:
        df_hourly = yf.download(ticker, period="730d", interval="1h", progress=False)
        df_hourly.columns = [col.lower() if isinstance(col, str) else col[0].lower() for col in df_hourly.columns]
    except:
        df_hourly = None
    
    # Generate signals
    strategy = EPStrategy()
    
    if df_hourly is not None and not df_hourly.empty:
        signals = strategy.generate_hourly_signals(df_daily, df_hourly, ticker)
    else:
        signals = strategy.generate_daily_signals(df_daily, ticker)
    
    print(f"\nFound {len(signals)} EP signals for {ticker}")
    
    if signals:
        print("\nFirst 5 signals:")
        for sig in signals[:5]:
            print(f"  {sig.date}: Entry ${sig.entry_price:.2f}, "
                  f"Stop ${sig.stop_loss:.2f}, Gap: {sig.gap_pct*100:.1f}%, "
                  f"RVOL: {sig.rvol:.1f}x")