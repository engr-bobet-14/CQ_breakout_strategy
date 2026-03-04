"""
Data fetching module for Christian Qullamaggie Strategy
Uses yfinance for free market data

Implements Guiding Principles 3.6: Data Management Standards
- Local data pool with caching
- Configurable staleness threshold
- Reproducible data loading
"""

import yfinance as yf
import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple
from datetime import datetime, timedelta
import time
import os
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config_loader import DATA_CONFIG, ALL_ASSETS, BACKTEST_START, BACKTEST_END


class DataFetcher:
    """Fetches market data from Yahoo Finance with local caching"""
    
    def __init__(self, start_date: str = "2020-01-01", end_date: str = "2025-01-01"):
        self.start_date = start_date
        self.end_date = end_date
        self.daily_data: Dict[str, pd.DataFrame] = {}
        self.hourly_data: Dict[str, pd.DataFrame] = {}
        
        # Data Management Standards (Guiding Principles 3.6)
        self.data_pool_path = DATA_CONFIG.get('pool_path', 'D:\\Data')
        self.data_staleness_days = DATA_CONFIG.get('staleness_days', 30)
        self.data_sources = DATA_CONFIG.get('sources', ['yahoo'])
        
        # Track data source for each ticker
        self.data_source_log: Dict[str, str] = {}
        self.cache_hit_log: Dict[str, bool] = {}
    
    def clear_cache(self, symbol: str = None) -> int:
        """
        Clear cached data files.
        
        Args:
            symbol: Specific ticker to clear, or None to clear all
            
        Returns:
            Number of files deleted
        """
        import glob
        
        count = 0
        if symbol is None:
            # Clear all cache
            pattern = os.path.join(self.data_pool_path, "*.csv")
            for file in glob.glob(pattern):
                try:
                    os.remove(file)
                    count += 1
                except Exception:
                    pass
            print(f"Cleared {count} cached files from {self.data_pool_path}")
        else:
            # Clear specific ticker
            pattern = os.path.join(self.data_pool_path, f"{symbol.replace('/', '-')}_*.csv")
            for file in glob.glob(pattern):
                try:
                    os.remove(file)
                    count += 1
                except Exception:
                    pass
            print(f"Cleared {count} cached files for {symbol}")
        
        return count
    
    def _fetch_from_source(self, source: str, symbol: str, start_date: str, 
                          end_date: str, interval: str = "1d") -> Optional[pd.DataFrame]:
        """
        Fetch data from a specific source.
        
        Args:
            source: Source name ('yahoo', 'alpha_vantage', 'polygon')
            symbol: Asset symbol
            start_date: Start date
            end_date: End date
            interval: Data interval
            
        Returns:
            DataFrame or None if failed
        """
        if source == 'yahoo':
            return self._fetch_from_yahoo(symbol, start_date, end_date, interval)
        elif source == 'alpha_vantage':
            return self._fetch_from_alpha_vantage(symbol, start_date, end_date, interval)
        elif source == 'polygon':
            return self._fetch_from_polygon(symbol, start_date, end_date, interval)
        else:
            print(f"    Unknown source: {source}")
            return None
    
    def _fetch_from_yahoo(self, symbol: str, start_date: str, 
                         end_date: str, interval: str) -> Optional[pd.DataFrame]:
        """Fetch data from Yahoo Finance"""
        try:
            df = yf.download(
                symbol,
                start=start_date,
                end=end_date,
                progress=False,
                auto_adjust=True
            )
            
            if df.empty:
                return None
            
            # Flatten multi-level columns if present
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
            
            # Ensure numeric types
            for col in df.columns:
                df[col] = pd.to_numeric(df[col], errors='coerce')
            
            return df
        except Exception as e:
            print(f"    Yahoo fetch error for {symbol}: {e}")
            return None
    
    def _fetch_from_alpha_vantage(self, symbol: str, start_date: str,
                                  end_date: str, interval: str) -> Optional[pd.DataFrame]:
        """Fetch data from Alpha Vantage (placeholder - requires API key)"""
        api_key = DATA_CONFIG.get('api_keys', {}).get('alpha_vantage', '')
        if not api_key:
            print(f"    Alpha Vantage API key not configured")
            return None
        
        # Alpha Vantage implementation would go here
        # For now, return None to fall back to next source
        return None
    
    def _fetch_from_polygon(self, symbol: str, start_date: str,
                           end_date: str, interval: str) -> Optional[pd.DataFrame]:
        """Fetch data from Polygon.io (placeholder - requires API key)"""
        api_key = DATA_CONFIG.get('api_keys', {}).get('polygon', '')
        if not api_key:
            print(f"    Polygon API key not configured")
            return None
        
        # Polygon implementation would go here
        return None
    
    def _build_local_file_path(self, symbol: str, interval: str, 
                                 start_date: str = None, end_date: str = None) -> str:
        """
        Build local file path following naming convention (Guiding Principles 3.6)
        
        Format: {symbol}_{interval}_{start_date}_{end_date}.csv
        """
        start = start_date or self.start_date
        end = end_date or self.end_date
        
        # Clean symbol for filename
        clean_symbol = symbol.replace('/', '-').replace('\\', '-')
        
        filename = f"{clean_symbol}_{interval}_{start}_{end}.csv"
        return os.path.join(self.data_pool_path, filename)
    
    def _is_local_file_fresh(self, file_path: str) -> bool:
        """
        Check if local file exists and is within staleness threshold (Guiding Principles 3.6)
        """
        if not os.path.exists(file_path):
            return False
        
        file_age_days = (datetime.now() - datetime.fromtimestamp(os.path.getmtime(file_path))).days
        return file_age_days < self.data_staleness_days
    
    def _save_to_local_pool(self, df: pd.DataFrame, file_path: str):
        """Save DataFrame to local data pool"""
        os.makedirs(self.data_pool_path, exist_ok=True)
        # Save without extra header rows
        df.to_csv(file_path, index=True, mode='w')
    
    def _load_from_local_pool(self, file_path: str) -> Optional[pd.DataFrame]:
        """Load DataFrame from local data pool"""
        if not os.path.exists(file_path):
            return None
        
        try:
            df = pd.read_csv(file_path, index_col=0, parse_dates=True)
            
            # Check if data has extra header rows (yfinance quirk)
            if 'Price' in df.columns or 'Ticker' in df.columns:
                # Find the actual data start (skip header rows)
                df = pd.read_csv(file_path, skiprows=2, index_col=0, parse_dates=True)
            
            # Convert columns to numeric
            for col in df.columns:
                df[col] = pd.to_numeric(df[col], errors='coerce')
            
            # Drop rows with all NaN
            df = df.dropna(how='all')
            
            return df
        except Exception as e:
            print(f"    Error loading cache: {e}")
            return None
    
    def get_data_config_report(self) -> Dict:
        """Get data configuration report for backtest output"""
        return {
            'data_pool_path': self.data_pool_path,
            'data_staleness_days': self.data_staleness_days,
            'data_sources': self.data_sources,
            'cache_hits': sum(1 for v in self.cache_hit_log.values() if v),
            'total_requests': len(self.cache_hit_log)
        }
    
    def fetch_daily_data(self, tickers: List[str], show_progress: bool = True,
                        force_refresh: bool = False) -> Dict[str, pd.DataFrame]:
        """
        Fetch daily OHLCV data for multiple tickers
        
        Implements Guiding Principles 3.6 Data Management Standards:
        - Uses local data pool with caching
        - Checks file staleness before fetching
        - Logs data source for each ticker
        - Multi-source fallback support
        - Stale cache fallback
        
        Args:
            tickers: List of ticker symbols
            show_progress: Whether to show download progress
            force_refresh: If True, bypass cache and fetch fresh data
            
        Returns:
            Dictionary mapping ticker to DataFrame with OHLCV data
        """
        print(f"Fetching daily data for {len(tickers)} tickers...")
        
        for i, ticker in enumerate(tickers, 1):
            try:
                if show_progress:
                    print(f"  [{i}/{len(tickers)}] Fetching {ticker}...")
                
                # Check local data pool first (Guiding Principles 3.6)
                local_file = self._build_local_file_path(ticker, "1d", 
                                                        self.start_date, self.end_date)
                
                df = None
                cache_hit = False
                
                if not force_refresh and self._is_local_file_fresh(local_file):
                    # Load from local cache
                    df = self._load_from_local_pool(local_file)
                    if df is not None and not df.empty:
                        cache_hit = True
                        self.cache_hit_log[ticker] = True
                        if show_progress:
                            print(f"    Cache hit: using local data")
                
                if not cache_hit:
                    # Try each source in order (Guiding Principles 3.6)
                    fetched = False
                    for source in self.data_sources:
                        df = self._fetch_from_source(source, ticker, self.start_date, 
                                                     self.end_date, "1d")
                        if df is not None and not df.empty:
                            self.data_source_log[ticker] = source
                            self._save_to_local_pool(df, local_file)
                            if show_progress:
                                print(f"    Fetched from {source}, saved to local pool")
                            fetched = True
                            break
                    
                    if not fetched:
                        # Fallback to stale cache if all sources fail (Guiding Principles 3.6)
                        if os.path.exists(local_file):
                            print(f"    Warning: All sources failed, using stale cache for {ticker}")
                            df = self._load_from_local_pool(local_file)
                            self.data_source_log[ticker] = "stale_cache"
                        else:
                            print(f"    Warning: No data for {ticker}")
                            self.data_source_log[ticker] = "none"
                            self.cache_hit_log[ticker] = False
                            continue
                    
                    self.cache_hit_log[ticker] = False
                
                # Standardize column names
                df.columns = [col.lower() if isinstance(col, str) else col[0].lower() 
                             for col in df.columns]
                
                # Ensure we have required columns
                required_cols = ['open', 'high', 'low', 'close', 'volume']
                if not all(col in df.columns for col in required_cols):
                    print(f"    Warning: Missing columns for {ticker}")
                    continue
                
                self.daily_data[ticker] = df.copy()
                
            except Exception as e:
                print(f"    Error fetching {ticker}: {e}")
                self.data_source_log[ticker] = "error"
                self.cache_hit_log[ticker] = False
            
            # Rate limiting
            time.sleep(0.1)
        
        print(f"Successfully fetched daily data for {len(self.daily_data)} tickers")
        return self.daily_data
    
    def fetch_hourly_data(self, tickers: List[str], show_progress: bool = True,
                         force_refresh: bool = False) -> Dict[str, pd.DataFrame]:
        """
        Fetch hourly (1h) OHLCV data for multiple tickers
        Note: yfinance provides up to 730 days of intraday data
        
        Implements Guiding Principles 3.6 Data Management Standards:
        - Uses local data pool with caching
        - Checks file staleness before fetching
        - Logs data source for each ticker
        - Multi-source fallback support
        
        Args:
            tickers: List of ticker symbols
            show_progress: Whether to show download progress
            force_refresh: If True, bypass cache and fetch fresh data
            
        Returns:
            Dictionary mapping ticker to DataFrame with hourly OHLCV data
        """
        print(f"Fetching hourly data for {len(tickers)} tickers...")
        
        # Calculate date range for intraday (max 730 days)
        end_date = datetime.now()
        start_date = end_date - timedelta(days=730)
        
        for i, ticker in enumerate(tickers, 1):
            try:
                if show_progress:
                    print(f"  [{i}/{len(tickers)}] Fetching {ticker} hourly...")
                
                # Check local data pool first (Guiding Principles 3.6)
                local_file = self._build_local_file_path(
                    ticker, "1h", 
                    start_date.strftime("%Y-%m-%d"), 
                    end_date.strftime("%Y-%m-%d")
                )
                
                df = None
                cache_hit = False
                
                if not force_refresh and self._is_local_file_fresh(local_file):
                    # Load from local cache
                    df = self._load_from_local_pool(local_file)
                    if df is not None and not df.empty:
                        cache_hit = True
                        self.cache_hit_log[f"{ticker}_hourly"] = True
                        if show_progress:
                            print(f"    Cache hit: using local data")
                
                if not cache_hit:
                    # Try each source in order
                    fetched = False
                    for source in self.data_sources:
                        df = self._fetch_from_source(source, ticker, 
                                                     start_date.strftime("%Y-%m-%d"),
                                                     end_date.strftime("%Y-%m-%d"), "1h")
                        if df is not None and not df.empty:
                            self.data_source_log[f"{ticker}_hourly"] = source
                            self._save_to_local_pool(df, local_file)
                            if show_progress:
                                print(f"    Fetched from {source}, saved to local pool")
                            fetched = True
                            break
                    
                    if not fetched:
                        # Fallback to stale cache
                        if os.path.exists(local_file):
                            print(f"    Warning: All sources failed, using stale cache for {ticker}")
                            df = self._load_from_local_pool(local_file)
                            self.data_source_log[f"{ticker}_hourly"] = "stale_cache"
                        else:
                            print(f"    Warning: No hourly data for {ticker}")
                            self.data_source_log[f"{ticker}_hourly"] = "none"
                            self.cache_hit_log[f"{ticker}_hourly"] = False
                            continue
                    
                    self.cache_hit_log[f"{ticker}_hourly"] = False
                
                # Standardize column names
                df.columns = [col.lower() if isinstance(col, str) else col[0].lower() 
                             for col in df.columns]
                
                self.hourly_data[ticker] = df.copy()
                
            except Exception as e:
                print(f"    Error fetching hourly {ticker}: {e}")
                self.data_source_log[f"{ticker}_hourly"] = "error"
                self.cache_hit_log[f"{ticker}_hourly"] = False
            
            time.sleep(0.1)
        
        print(f"Successfully fetched hourly data for {len(self.hourly_data)} tickers")
        return self.hourly_data
    
    def get_daily_data(self, ticker: str) -> Optional[pd.DataFrame]:
        """Get cached daily data for a ticker"""
        return self.daily_data.get(ticker)
    
    def get_hourly_data(self, ticker: str) -> Optional[pd.DataFrame]:
        """Get cached hourly data for a ticker"""
        return self.hourly_data.get(ticker)
    
    def calculate_gap_pct(self, df: pd.DataFrame) -> pd.Series:
        """
        Calculate gap percentage (open vs previous close)
        
        Args:
            df: DataFrame with OHLCV data
            
        Returns:
            Series with gap percentages
        """
        gap = (df['open'] - df['close'].shift(1)) / df['close'].shift(1)
        return gap
    
    def calculate_prior_surge(self, df: pd.DataFrame, lookback_days: int = 63) -> pd.Series:
        """
        Calculate prior surge percentage (current close vs close N days ago)
        
        Args:
            df: DataFrame with OHLCV data
            lookback_days: Number of days to look back
            
        Returns:
            Series with surge percentages
        """
        surge = (df['close'] - df['close'].shift(lookback_days)) / df['close'].shift(lookback_days)
        return surge
    
    def get_asset_data(self, asset_class: str, tickers: List[str]) -> Dict[str, pd.DataFrame]:
        """
        Fetch data for a specific asset class
        
        Args:
            asset_class: Name of asset class
            tickers: List of tickers
            
        Returns:
            Dictionary of DataFrames
        """
        print(f"\n{'='*50}")
        print(f"Fetching data for {asset_class}")
        print(f"{'='*50}")
        
        return self.fetch_daily_data(tickers)


def prepare_multi_asset_data(all_assets: Dict[str, List[str]], 
                             start_date: str = "2020-01-01",
                             end_date: str = "2025-01-01") -> Tuple[DataFetcher, Dict[str, Dict[str, pd.DataFrame]]]:
    """
    Prepare data for all asset classes
    
    Args:
        all_assets: Dictionary mapping asset class names to ticker lists
        start_date: Start date for data
        end_date: End date for data
        
    Returns:
        Tuple of (DataFetcher instance, nested dict of asset_class -> ticker -> DataFrame)
    """
    fetcher = DataFetcher(start_date=start_date, end_date=end_date)
    
    all_data = {}
    for asset_class, tickers in all_assets.items():
        data = fetcher.fetch_daily_data(tickers)
        all_data[asset_class] = data
    
    # Also fetch hourly data for EP strategy
    all_tickers = []
    for tickers in all_assets.values():
        all_tickers.extend(tickers)
    
    fetcher.fetch_hourly_data(all_tickers)
    
    return fetcher, all_data


if __name__ == "__main__":
    # Test the data fetcher
    from config_loader import ALL_ASSETS, BACKTEST_START, BACKTEST_END
    
    fetcher, all_data = prepare_multi_asset_data(ALL_ASSETS, BACKTEST_START, BACKTEST_END)
    
    print("\n" + "="*50)
    print("Data Summary")
    print("="*50)
    for asset_class, data in all_data.items():
        print(f"\n{asset_class}:")
        for ticker, df in data.items():
            print(f"  {ticker}: {len(df)} days, {df.index.min().date()} to {df.index.max().date()}")