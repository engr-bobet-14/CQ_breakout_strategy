"""
Enhanced Breakout Strategy for Christian Qullamaggie Algorithm

This strategy identifies multiple types of opportunities:
1. Classic Breakout - surge + consolidation + breakout
2. Trend Pullback - enter on pullbacks to EMA in strong uptrend
3. Volume Surge - enter on volume spike with price momentum
4. Momentum Continuation - enter after brief pause in strong trend

Optimized for >10% yearly yield with relaxed parameters
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
from datetime import datetime

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from indicators.moving_averages import calculate_ema, ema_fan_out
from indicators.volatility import calculate_atr, calculate_adr, calculate_range_contraction
from indicators.volume import calculate_rvol, calculate_volume_spike
from config_loader import (
    BREAKOUT_CONFIG, MOMENTUM_CONTINUATION_CONFIG, 
    TREND_PULLBACK_CONFIG, VOLUME_SURGE_CONFIG
)


@dataclass
class BreakoutSignal:
    """Data class for breakout signals"""
    date: datetime
    ticker: str
    signal_type: str  # 'breakout', 'trend_pullback', 'volume_surge', 'momentum_continuation'
    entry_price: float
    stop_loss: float
    atr: float
    rvol: float
    prior_surge_pct: float
    consolidation_days: int
    pattern_type: str
    confidence: float  # 0-1 confidence score


class EnhancedBreakoutStrategy:
    """
    Enhanced Breakout Strategy with multiple signal types
    
    Optimizations for >10% yearly yield:
    - Relaxed entry criteria
    - Multiple signal types
    - 4H timeframe support
    """
    
    def __init__(self, config: Dict = None):
        self.config = config or BREAKOUT_CONFIG
        self.momentum_config = MOMENTUM_CONTINUATION_CONFIG
        self.pullback_config = TREND_PULLBACK_CONFIG
        self.volume_config = VOLUME_SURGE_CONFIG
        
    def calculate_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """Calculate all indicators needed for signals"""
        df = df.copy()
        
        # EMAs
        ema_fast = self.config.get('ema_fast', 10)
        ema_mid = self.config.get('ema_mid', 20)
        ema_slow = self.config.get('ema_slow', 50)
        
        df['ema_fast'] = calculate_ema(df['close'], ema_fast)
        df['ema_mid'] = calculate_ema(df['close'], ema_mid)
        df['ema_slow'] = calculate_ema(df['close'], ema_slow)
        
        # ATR
        df['atr'] = calculate_atr(df, period=14)
        
        # RVOL
        vol_period = self.config.get('volume_avg_period', 20)
        df['rvol'] = calculate_rvol(df, period=vol_period)
        
        # EMA Fan-out (optional)
        df['ema_fan_out'] = (
            (df['ema_fast'] > df['ema_mid']) & 
            (df['ema_mid'] > df['ema_slow'])
        )
        
        # Price momentum
        df['price_momentum_5d'] = df['close'].pct_change(5)
        df['price_momentum_10d'] = df['close'].pct_change(10)
        
        # Trend strength (above EMA50 = bullish)
        df['above_ema50'] = df['close'] > df['ema_slow']
        df['above_ema20'] = df['close'] > df['ema_mid']
        
        # Range metrics
        df['range_pct'] = (df['high'] - df['low']) / df['close']
        df['adr_pct'] = (df['high'] - df['low']).rolling(20).mean() / df['close']
        
        # Prior surge
        lookback = self.config.get('prior_surge_lookback_days', 63)
        df['prior_surge'] = (df['close'] - df['close'].shift(lookback)) / df['close'].shift(lookback)
        
        return df
    
    def detect_classic_breakout(self, df: pd.DataFrame) -> Tuple[pd.Series, pd.Series]:
        """
        Detect classic breakout pattern (relaxed criteria)
        
        Relaxed from:
        - 20-100% prior surge -> 10-150% prior surge
        - 10+ consolidation days -> 5+ consolidation days
        - Required EMA fan-out -> Optional EMA fan-out
        - 1.5x RVOL -> 1.2x RVOL
        """
        df = df.copy()
        
        # Prior surge detection
        min_surge = self.config.get('prior_surge_min_pct', 0.10)
        max_surge = self.config.get('prior_surge_max_pct', 1.50)
        df['prior_surge_valid'] = (df['prior_surge'] >= min_surge) & (df['prior_surge'] <= max_surge)
        
        # Consolidation detection (simplified)
        min_consol = self.config.get('consolidation_min_days', 5)
        df['atr_ma'] = df['atr'].rolling(20).mean()
        df['tight_atr'] = df['atr'] < df['atr_ma'] * 0.8
        
        # Count consolidation days
        df['consolidation_days'] = 0
        consol_count = 0
        for i in range(len(df)):
            if df['tight_atr'].iloc[i]:
                consol_count += 1
            else:
                consol_count = 0
            df['consolidation_days'].iloc[i] = consol_count
        
        df['consolidation_valid'] = df['consolidation_days'] >= min_consol
        
        # Breakout: price breaks 20-day high
        df['breakout_high'] = df['high'].rolling(20).max().shift(1)
        df['breakout'] = df['close'] > df['breakout_high']
        
        # Volume requirement (relaxed)
        rvol_thresh = self.config.get('rvol_threshold', 1.2)
        df['volume_ok'] = df['rvol'] > rvol_thresh
        
        # EMA fan-out (optional)
        fan_required = self.config.get('ema_fan_required', False)
        if fan_required:
            df['ema_ok'] = df['ema_fan_out']
        else:
            df['ema_ok'] = True  # Always true if not required
        
        # Combined signal
        df['breakout_signal'] = (
            df['breakout'] &
            df['prior_surge_valid'] &
            df['consolidation_valid'] &
            df['volume_ok'] &
            df['ema_ok']
        )
        
        return df['breakout_signal'], df['consolidation_days']
    
    def detect_trend_pullback(self, df: pd.DataFrame) -> pd.Series:
        """
        Detect trend pullback signals
        
        Enter when:
        - Strong uptrend (price > EMA50)
        - Pullback to EMA20 (within 8%)
        - RVOL > 1.2
        """
        df = df.copy()
        
        config = self.pullback_config
        if not config.get('enabled', True):
            return pd.Series(False, index=df.index)
        
        ema_period = config.get('ema_period', 20)
        max_pullback = config.get('max_pullback_pct', 0.08)
        rvol_thresh = config.get('rvol_threshold', 1.2)
        
        # Calculate pullback level
        df['pullback_level'] = df['close'] * (1 - max_pullback)
        
        # Pullback signal: price pulls back to EMA but holds
        df['at_pullback'] = (df['low'] <= df['ema_mid']) & (df['close'] > df['pullback_level'])
        
        # Uptrend confirmed
        df['uptrend'] = df['close'] > df['ema_slow']
        
        # Volume confirmation
        df['volume_ok'] = df['rvol'] > rvol_thresh
        
        # Price recovering
        df['recovering'] = df['close'] > df['open']
        
        df['pullback_signal'] = (
            df['at_pullback'] &
            df['uptrend'] &
            df['volume_ok'] &
            df['recovering']
        )
        
        return df['pullback_signal']
    
    def detect_volume_surge(self, df: pd.DataFrame) -> pd.Series:
        """
        Detect volume surge signals
        
        Enter when:
        - Volume spikes 2x average
        - Price momentum positive (3-5% in 5 days)
        - Above 20-day MA
        """
        df = df.copy()
        
        config = self.volume_config
        if not config.get('enabled', True):
            return pd.Series(False, index=df.index)
        
        rvol_thresh = config.get('rvol_threshold', 2.0)
        min_momentum = config.get('min_momentum_pct', 0.03)
        
        # Volume surge
        df['volume_surge'] = df['rvol'] > rvol_thresh
        
        # Price momentum
        df['momentum_ok'] = df['price_momentum_5d'] > min_momentum
        
        # Above 20-day MA
        df['above_ma20'] = df['close'] > df['ema_mid']
        
        # Strong close
        df['strong_close'] = df['close'] > df['open']
        
        df['volume_signal'] = (
            df['volume_surge'] &
            df['momentum_ok'] &
            df['above_ma20'] &
            df['strong_close']
        )
        
        return df['volume_signal']
    
    def detect_momentum_continuation(self, df: pd.DataFrame) -> pd.Series:
        """
        Detect momentum continuation signals
        
        Enter when:
        - Strong trend (10%+ in last 20 days)
        - Brief pause/consolidation (1-3 days)
        - Resumption of momentum
        """
        df = df.copy()
        
        config = self.momentum_config
        if not config.get('enabled', True):
            return pd.Series(False, index=df.index)
        
        min_trend = config.get('min_trend_pct', 0.05)
        
        # Strong prior momentum
        df['strong_momentum'] = df['price_momentum_10d'] > min_trend
        
        # Brief consolidation (tight range for 1-3 days)
        df['tight_range'] = df['range_pct'] < df['adr_pct'] * 0.5
        
        # Resumption: price breaks prior high
        df['resumption'] = df['close'] > df['high'].rolling(5).max().shift(1)
        
        # Volume returning
        df['volume_returning'] = df['rvol'] > 1.0
        
        # Uptrend
        df['uptrend'] = df['above_ema50']
        
        df['momentum_signal'] = (
            df['strong_momentum'] &
            df['tight_range'] &
            df['resumption'] &
            df['volume_returning'] &
            df['uptrend']
        )
        
        return df['momentum_signal']
    
    def generate_signals(self, df: pd.DataFrame, ticker: str = 'UNKNOWN', 
                        timeframe: str = '1D') -> List[BreakoutSignal]:
        """
        Generate all signal types for a single ticker
        
        Args:
            df: DataFrame with OHLCV data
            ticker: Ticker symbol
            timeframe: '1D' or '4H'
            
        Returns:
            List of BreakoutSignal objects
        """
        signals = []
        
        if len(df) < 100:
            return signals
        
        df = df.copy()
        
        # Calculate indicators
        df = self.calculate_indicators(df)
        
        # Detect all signal types
        breakout_signal, consol_days = self.detect_classic_breakout(df)
        pullback_signal = self.detect_trend_pullback(df)
        volume_signal = self.detect_volume_surge(df)
        momentum_signal = self.detect_momentum_continuation(df)
        
        # Generate signals
        for idx in df.index:
            row = df.loc[idx]
            
            # Classic breakout
            if breakout_signal.loc[idx]:
                signal = self._create_signal(
                    idx, ticker, 'breakout', row, 
                    row['prior_surge'], int(consol_days.loc[idx]), 
                    confidence=0.8
                )
                signals.append(signal)
            
            # Trend pullback
            if pullback_signal.loc[idx]:
                signal = self._create_signal(
                    idx, ticker, 'trend_pullback', row,
                    row.get('prior_surge', 0), 0,
                    confidence=0.7
                )
                signals.append(signal)
            
            # Volume surge
            if volume_signal.loc[idx]:
                signal = self._create_signal(
                    idx, ticker, 'volume_surge', row,
                    row['price_momentum_5d'], 0,
                    confidence=0.6
                )
                signals.append(signal)
            
            # Momentum continuation
            if momentum_signal.loc[idx]:
                signal = self._create_signal(
                    idx, ticker, 'momentum_continuation', row,
                    row['price_momentum_10d'], 0,
                    confidence=0.65
                )
                signals.append(signal)
        
        return signals
    
    def _create_signal(self, idx, ticker, signal_type, row, 
                      surge_pct, consol_days, confidence) -> BreakoutSignal:
        """Helper to create a BreakoutSignal"""
        stop_atr_mult = 2.0  # Wider stop for more breathing room
        stop_loss = row['close'] - (row['atr'] * stop_atr_mult)
        
        return BreakoutSignal(
            date=idx,
            ticker=ticker,
            signal_type=signal_type,
            entry_price=row['close'],
            stop_loss=stop_loss,
            atr=row['atr'],
            rvol=row['rvol'],
            prior_surge_pct=surge_pct,
            consolidation_days=consol_days,
            pattern_type=signal_type,
            confidence=confidence
        )


# Backward compatibility
class BreakoutStrategy(EnhancedBreakoutStrategy):
    """Legacy compatibility wrapper"""
    pass


def prepare_breakout_data(df: pd.DataFrame) -> pd.DataFrame:
    """Legacy function for backward compatibility"""
    strategy = EnhancedBreakoutStrategy()
    return strategy.calculate_indicators(df)


if __name__ == "__main__":
    # Test the enhanced strategy
    import yfinance as yf
    
    print("Testing Enhanced Breakout Strategy...")
    
    # Test with QQQ
    ticker = "QQQ"
    df = yf.download(ticker, start="2024-01-01", end="2025-01-01", progress=False)
    df.columns = [col.lower() if isinstance(col, str) else col[0].lower() for col in df.columns]
    
    strategy = EnhancedBreakoutStrategy()
    signals = strategy.generate_signals(df, ticker)
    
    print(f"\nFound {len(signals)} signals for {ticker}")
    
    if signals:
        print("\nAll signals:")
        for sig in signals[:10]:
            print(f"  {sig.date.date()}: {sig.signal_type} - "
                  f"Entry ${sig.entry_price:.2f}, "
                  f"Confidence: {sig.confidence:.0%}")
