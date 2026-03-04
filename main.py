"""
Main Entry Point for Christian Qullamaggie Strategy Backtesting

Implements Guiding Principles:
- 1: Trade Transaction Log Format (CSV logging with all required fields)
- 2: Backtesting Report Format (summary statistics and granular trade data)
- 3.5: Transparency Requirements (log every execution)

This script:
1. Fetches market data for all asset classes
2. Runs backtests for both Breakout and EP strategies
3. Generates performance reports and visualizations
4. Saves trade logs and integrity reports
"""

import sys
import os
import warnings
warnings.filterwarnings('ignore')

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from datetime import datetime
from data.data_fetcher import DataFetcher, prepare_multi_asset_data
from backtest.engine import BacktestEngine
from backtest.performance import PerformanceAnalyzer, print_strategy_summary
from config_loader import (
    ALL_ASSETS, BACKTEST_START, BACKTEST_END, 
    INITIAL_CAPITAL, BREAKOUT_CONFIG, EP_CONFIG, RISK_CONFIG,
    DATA_CONFIG, EXIT_CONFIG, TRANSACTION_COSTS
)  # Guiding Principles 3.6


def main():
    """Main execution function"""
    
    print("\n" + "="*70)
    print("CHRISTIAN QULLAMAGGIE STRATEGY - BACKTESTING SYSTEM")
    print("="*70)
    print(f"\nBacktest Period: {BACKTEST_START} to {BACKTEST_END}")
    print(f"Initial Capital: ${INITIAL_CAPITAL:,.0f}")
    
    # Print strategy summary
    print_strategy_summary()
    
    # Step 1: Fetch Data
    print("\n" + "="*70)
    print("STEP 1: FETCHING MARKET DATA (Guiding Principles 3.6)")
    print("="*70)
    
    fetcher = DataFetcher(start_date=BACKTEST_START, end_date=BACKTEST_END)
    
    # Fetch daily data for all asset classes
    # Create a copy of the data for each asset class to avoid reference issues
    all_daily_data = {}
    all_tickers_processed = set()
    
    for asset_class, tickers in ALL_ASSETS.items():
        print(f"\nFetching {asset_class}...")
        daily_data = fetcher.fetch_daily_data(tickers)
        
        # Filter to only tickers for this asset class
        asset_class_data = {ticker: df for ticker, df in daily_data.items() 
                          if ticker in tickers and ticker not in all_tickers_processed}
        all_tickers_processed.update(tickers)
        
        all_daily_data[asset_class] = asset_class_data
    
    # Fetch hourly data for EP strategy (last 730 days available)
    print("\nFetching hourly data for EP strategy...")
    hourly_data = fetcher.fetch_hourly_data(list(all_tickers_processed))
    
    # Step 2: Run Backtests
    print("\n" + "="*70)
    print("STEP 2: RUNNING BACKTESTS")
    print("="*70)
    
    engine = BacktestEngine(initial_capital=INITIAL_CAPITAL)
    
    # Run backtests for each unique ticker only once
    results = {}
    
    # Track which tickers we've already backtested
    tickers_tested = set()
    
    for asset_class, tickers_data in all_daily_data.items():
        print(f"\n{'='*50}")
        print(f"Backtesting {asset_class}")
        print(f"{'='*50}")
        
        for ticker, df in tickers_data.items():
            # Skip if already tested
            if ticker in tickers_tested:
                continue
            tickers_tested.add(ticker)
            
            if df is None or df.empty:
                print(f"  Skipping {ticker} - no data")
                continue
            
            df_hourly = hourly_data.get(ticker)
            
            # Run breakout strategy
            print(f"\n  Running Breakout strategy for {ticker}...")
            result = engine.run_backtest(
                ticker=ticker,
                df=df,
                asset_class=asset_class,
                strategy_type='breakout',
                df_hourly=None  # Breakout uses daily data
            )
            results[f"{ticker}_breakout"] = result
            
            # Run EP strategy (with hourly data if available)
            print(f"  Running EP strategy for {ticker}...")
            result = engine.run_backtest(
                ticker=ticker,
                df=df,
                asset_class=asset_class,
                strategy_type='ep',
                df_hourly=df_hourly
            )
            results[f"{ticker}_ep"] = result
    
    # Step 3: Generate Reports
    print("\n" + "="*70)
    print("STEP 3: GENERATING PERFORMANCE REPORTS")
    print("="*70)
    
    # Create results directory
    results_dir = os.path.join(os.path.dirname(__file__), 'output')
    os.makedirs(results_dir, exist_ok=True)
    
    # Get trade log from engine (Guiding Principles 1)
    trade_log_df = engine.get_trade_log_dataframe()
    
    # Generate performance analysis with integrity report (Guiding Principles 2, 4)
    analyzer = PerformanceAnalyzer(results)
    report = analyzer.generate_report(
        results_dir, 
        engine=engine,
        trade_log_df=trade_log_df,
        data_fetcher=fetcher  # Guiding Principles 3.6
    )
    
    # Save trade log separately (Guiding Principles 1)
    if not trade_log_df.empty:
        trade_log_path = os.path.join(results_dir, 'trade_log.csv')
        engine.save_trade_log(trade_log_path)
        print(f"Trade log saved to: {trade_log_path}")
    
    # Print final summary
    print("\n" + "="*70)
    print("BACKTEST COMPLETE")
    print("="*70)
    
    print(f"\nResults saved to: {results_dir}/")
    print("\nFiles generated:")
    print("  - summary_by_ticker.csv")
    print("  - summary_by_asset_class.csv")
    print("  - overall_statistics.txt")
    print("  - equity_curves.png")
    print("  - returns_distribution.png")
    print("  - trade_analysis.png")
    print("  - trade_log.csv (Guiding Principles 1)")
    print("  - integrity_report.txt (Guiding Principles 4)")
    print("  - rejected_trades.csv (if any)")
    
    return results, report


def run_quick_test():
    """Run a quick test with limited tickers for faster results"""
    
    print("\n" + "="*70)
    print("QUICK TEST MODE - Testing with limited tickers")
    print("="*70)
    
    # Test with just a few tickers
    test_assets = {
        "US_Stocks": ["AAPL", "NVDA"],
        "Crypto": ["BTC-USD"]
    }
    
    fetcher = DataFetcher(start_date="2023-01-01", end_date="2025-01-01")
    
    all_daily_data = {}
    for asset_class, tickers in test_assets.items():
        daily_data = fetcher.fetch_daily_data(tickers)
        all_daily_data[asset_class] = daily_data
    
    engine = BacktestEngine(initial_capital=INITIAL_CAPITAL)
    
    results = {}
    for asset_class, tickers_data in all_daily_data.items():
        for ticker, df in tickers_data.items():
            if df is None or df.empty:
                continue
            
            result = engine.run_backtest(
                ticker=ticker,
                df=df,
                asset_class=asset_class,
                strategy_type='breakout'
            )
            results[ticker] = result
            
            print(f"\n{ticker} Results:")
            print(f"  Total Return: {result.metrics['total_return_pct']:.1f}%")
            print(f"  Sharpe Ratio: {result.metrics['sharpe_ratio']:.2f}")
            print(f"  Max Drawdown: {result.metrics['max_drawdown_pct']:.1f}%")
            print(f"  Total Trades: {result.metrics['total_trades']}")
            print(f"  Win Rate: {result.metrics['win_rate_pct']:.1f}%")
    
    return results


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Christian Qullamaggie Strategy Backtesting')
    parser.add_argument('--quick', action='store_true', help='Run quick test with limited tickers')
    parser.add_argument('--breakout-only', action='store_true', help='Run only breakout strategy')
    parser.add_argument('--ep-only', action='store_true', help='Run only EP strategy')
    
    args = parser.parse_args()
    
    if args.quick:
        run_quick_test()
    else:
        main()