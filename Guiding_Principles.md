# Guiding Principles for Honest Backtesting

> **Purpose**: Establish standards for transparent, verifiable, and realistic backtesting that other trading strategy projects can adopt to ensure integrity and prevent optimistic bias.

---

## 1. Trade Transaction Log Format

Every trade execution must be logged with sufficient detail for independent verification. The following fields are **required**:

| Field | Type | Description |
|-------|------|-------------|
| `id` | Integer | Unique sequential trade identifier |
| `timestamp` | Datetime | Execution time (YYYY-MM-DD HH:MM) |
| `symbol` | String | Asset symbol (e.g., BTC-USD, GC=F) |
| `side` | Enum | BUY or SELL |
| `quantity` | Float | Number of units traded |
| `exec_price` | Float | Actual execution price |
| `wap` | Float | Weighted Average Price of position after execution |
| `gross_value` | Float | quantity × exec_price |
| `pnl` | Float | Realized Profit/Loss (0 for open positions) |
| `accum_pnl` | Float | Cumulative realized P&L after this trade |
| `sellable_units` | Float | Available units to sell after execution |
| `indicators` | JSON | Strategy indicators at entry (EMA, RSI, ATR, etc.) |
| `remark` | String | Trade reason or trigger |

### Example CSV Format

```csv
id,timestamp,symbol,side,quantity,exec_price,wap,gross_value,pnl,accum_pnl,sellable_units,indicators,remark
1,2025-01-22 07:00,XRP-USD,BUY,500.0,3.1687,3.1687,1584.35,0.00,0.00,500.0,"{""ema"":3.12,""rsi"":29.6,""atr"":0.0207}","Trend UP + RSI Oversold"
2,2025-01-22 11:00,XRP-USD,SELL,500.0,3.2119,3.1687,1605.95,21.62,21.62,0.0,"{""ema"":3.12,""rsi"":61.5,""atr"":0.0216}","Take Profit Target Reached"
```

---

## 2. Backtesting Report Format

The final report must include both summary statistics and granular trade data.

### 2.1 Summary Statistics

| Metric | Description |
|--------|-------------|
| `initial_balance` | Starting capital |
| `final_equity` | Ending capital (cash + open position value) |
| `net_return_pct` | (final_equity - initial_balance) / initial_balance × 100 |
| `total_trades` | Number of closed trades |
| `win_rate` | Winners / total_trades × 100 |
| `max_drawdown_pct` | Maximum peak-to-trough decline |
| `total_executions` | Total buy + sell events |
| `avg_trade_pnl` | Total realized P&L / total_trades |

### 2.2 Required Calculations

#### Weighted Average Price (WAP)
```
When BUYING:
  new_wap = (existing_qty × existing_wap + new_qty × new_price) / (existing_qty + new_qty)

When SELLING:
  realized_pnl = (sell_price - existing_wap) × sell_quantity
```

#### Maximum Drawdown
```
peak = initial_balance
max_dd = 0
for each equity point:
    if equity > peak:
        peak = equity
    dd = (peak - equity) / peak
    if dd > max_dd:
        max_dd = dd
```

#### Sellable Units (Spot Trading)
```
sellable_units += quantity (on BUY)
sellable_units -= quantity (on SELL)
```

---

## 3. Golden Rules for Honest Backtesting

### 3.1 Never Ignore Risk Management

- **Always implement stop-loss**: A strategy without stop-loss creates artificial 100% win rates and infinite downside risk in live trading
- **Account for leverage/liquidation**: If using margin, simulate liquidation prices
- **Set maximum drawdown limits**: Stop backtest if drawdown exceeds threshold

### 3.2 Avoid Look-Ahead Bias

- **Use bar close prices for execution**: Do not execute at intrabar high/low unless simulating intrabar tick data
- **Signal must form before entry**: Indicator values must be calculated from closed candles only
- **No future data leakage**: Ensure no data from future timestamps influences current decisions

### 3.3 Realistic Execution Assumptions

| Assumption | Recommended Approach |
|------------|---------------------|
| Slippage | Apply 0.01% - 0.1% slippage multiplier |
| Commission | Deduct fees per trade (e.g., 0.1% for crypto, $0.005/share for stocks) |
| Spread | Use bid-ask midpoint or add 0.01% to entry price |
| Fill reliability | Not all signals result in fills - simulate 90-95% fill rate |

### 3.4 Position Sizing Integrity

- **Check balance before buying**: Reject trade if insufficient capital
- **Check sellable units before selling**: Never sell more than owned (spot) or available (margin)
- **Use real-time equity for sizing**: Don't use future equity values

### 3.5 Transparency Requirements

- **Log every execution**: No silent skipping of trades
- **Document all parameters**: Strategy inputs must be explicit and version-controlled
- **Report all periods including losing streaks**: Don't cherry-pick profitable periods

### 3.6 Data Management Standards

Proper data management ensures reproducibility and prevents data leakage.

#### Data Storage Configuration

| Parameter | Default | Description |
|-----------|---------|-------------|
| `data_pool_path` | `D:\\Data` | Root directory for cached market data |
| `staleness_days` | 30 | Maximum age of cached data before refresh |
| `sources` | ["yahoo"] | Priority list of data providers |

#### Supported Data Sources

1. **Yahoo Finance** (default) - Free, good coverage for stocks/ETFs
2. **Alpha Vantage** - API key required, good for intraday
3. **Polygon** - Professional-grade, requires subscription

#### File Naming Convention

All cached data files must follow this format:
```
{symbol}_{interval}_{start_date}_{end_date}.csv
```

Examples:
- `AAPL_1d_20240101_20241231.csv`
- `BTC-USD_1h_20250101_20250228.csv`
- `GC=F_4h_20250101_20250228.csv`

#### Data Loading Logic

```python
def load_data(symbol: str, start_date: str, end_date: str, 
              interval: str = "1d", force_refresh: bool = False) -> pd.DataFrame:
    """
    Load market data with caching and staleness check.
    
    Args:
        symbol: Asset symbol (e.g., "AAPL", "BTC-USD")
        start_date: Start date (YYYY-MM-DD)
        end_date: End date (YYYY-MM-DD)
        interval: Data interval (1d, 1h, 4h, etc.)
        force_refresh: If True, bypass cache and fetch fresh data
    
    Returns:
        DataFrame with OHLCV data
    """
    config = load_config()
    cache_path = build_cache_path(symbol, interval, start_date, end_date, config)
    
    # Check if cached data exists and is fresh
    if not force_refresh and os.path.exists(cache_path):
        file_age_days = (datetime.now() - get_file_mtime(cache_path)).days
        if file_age_days < config['data']['staleness_days']:
            return pd.read_csv(cache_path, parse_dates=['date'])
    
    # Fetch from primary source
    for source in config['data']['sources']:
        try:
            data = fetch_from_source(source, symbol, start_date, end_date, interval)
            if data is not None and not data.empty:
                # Save to cache
                os.makedirs(os.path.dirname(cache_path), exist_ok=True)
                data.to_csv(cache_path, index=False)
                return data
        except Exception as e:
            print(f"Source {source} failed: {e}")
            continue
    
    # Fallback to stale cache if all sources fail
    if os.path.exists(cache_path):
        print(f"Warning: Using stale cache for {symbol}")
        return pd.read_csv(cache_path, parse_dates=['date'])
    
    raise Exception(f"Failed to load data for {symbol}")
```

#### Configuration File Format

```json
{
  "data": {
    "pool_path": "D:\\\\Data",
    "staleness_days": 30,
    "sources": ["yahoo", "alpha_vantage"],
    "api_keys": {
      "alpha_vantage": "YOUR_API_KEY",
      "polygon": "YOUR_API_KEY"
    }
  }
}
```

#### Cache Management

- **Automatic refresh**: Data older than `staleness_days` is automatically refreshed
- **Manual refresh**: Use `force_refresh=True` to bypass cache
- **Clear cache**: Implement `clear_cache()` method to remove all cached files
- **Stale fallback**: If network fails, use stale cache with warning

---

## 4. Anti-Cheating Checklist

Before claiming backtest results, verify:

- [ ] **No Stop-Loss Exploitation**: Does the strategy have proper risk controls?
- [ ] **Intrabar Realism**: Are entries/exits at realistic prices (close, not high/low)?
- [ ] **Transaction Costs**: Are fees and spreads deducted?
- [ ] **Sellable Unit Enforcement**: Can the backtest sell more than owned?
- [ ] **Drawdown Reporting**: Is maximum drawdown explicitly reported?
- [ ] **Parameter Robustness**: Do parameters work across different timeframes/assets?
- [ ] **Out-of-Sample Testing**: Has the strategy been tested on data not used in optimization?

---

## 5. Example Honest Backtest Output

```
========================================================
BACKTEST RESULTS - Sample Strategy
========================================================
Symbol:               XRP-USD
Period:               2025-01-01 to 2025-12-31
Interval:             1h
Initial Balance:      $10,000.00
Final Equity:         $11,880.00
Net Return:           +18.80%
Total Trades:         35
Win Rate:             94.29% (33/35)
Total Executions:     70
Max Drawdown:         -12.45%
Avg Trade P&L:        +$53.71

TRANSACTION COSTS APPLIED:
  - Commission: 0.1% per trade
  - Slippage: 0.02% applied

RISK CONTROLS:
  - Stop Loss: 2% per trade
  - Max Positions: 5
  - Max Drawdown Exit: 20%
========================================================
```

---

## 6. Version

- **Version**: 1.3
- **Date**: 2026-02-28
- **Changelog**: Added Section 8 - Parameter Optimization Framework
- **Purpose**: Establish industry-standard backtesting integrity for quantitative trading projects

---

## 7. Recommended Project Structure

To ensure consistency and maintainability across backtesting projects, the following folder structure is recommended:

```
project/
├── README.md                          # Project overview and quick start
├── config.json                        # Configuration file
├── Guiding_Principles.md             # This standards document
│
├── data/                             # Data management (Section 3.6)
│   ├── __init__.py
│   ├── loader.py                     # Data loading with caching
│   ├── cache.py                      # Cache management utilities
│   └── sources/                      # Data source implementations
│       ├── __init__.py
│       ├── yahoo.py
│       ├── alpha_vantage.py
│       └── polygon.py
│
├── backtest/                         # Core backtesting engine
│   ├── __init__.py
│   ├── engine.py                     # BacktestEngine class
│   ├── trade.py                      # Trade dataclass & TradeLog
│   ├── position.py                   # Position tracking
│   ├── report.py                     # Report generation
│   └── risk.py                       # Risk management (stop-loss, circuit breakers)
│
├── strategies/                       # Strategy implementations
│   ├── __init__.py
│   ├── base.py                       # Base strategy class
│   ├── momentum.py                   # Example: MA momentum strategy
│   └── optimizer.py                  # Parameter optimization
│
├── output/                           # Results & reports (Section 2)
│   ├── reports/                      # Text reports (*.txt)
│   ├── trades/                       # Trade logs (*.csv)
│   ├── equity/                       # Equity curve data
│   └── analysis/                     # Analysis & optimization results
│
├── deploy/                           # Deployment configurations
│   ├── tradingview/                  # TradingView scripts
│   └── config/                       # Example configurations
│
├── docs/                             # Documentation
│   └── *.md                          # Guides and documentation
│
└── tests/                            # Test suite
    ├── test_data.py
    ├── test_backtest.py
    └── test_strategies.py
```

### Folder Purposes

| Folder | Purpose | Guiding Principle Section |
|--------|---------|--------------------------|
| `data/` | Data loading, caching, source management | 3.6 |
| `backtest/` | Core backtesting engine, trade logging, risk management | 1, 2, 3.1-3.5 |
| `strategies/` | Strategy implementations and optimization | 4 |
| `output/` | All generated outputs (reports, trades, analysis) | 2 |
| `deploy/` | Production deployment configs | - |
| `docs/` | Documentation and guides | 3.5 |
| `tests/` | Unit and integration tests | 4 |

### Key Principles

1. **Separation of Concerns**: Data, backtesting, strategies, and output are separate
2. **Reproducibility**: All configuration in `config.json`, all code versioned
3. **Transparency**: All outputs in `output/` folder, all trades logged
4. **Testability**: Dedicated `tests/` folder for verification

---

## 8. Parameter Optimization Framework

To find optimal parameters that maximize yield while maintaining risk control, the following framework is recommended.

### 8.1 Optimization Scope

Parameters that can be optimized:

| Category | Parameters | Typical Range |
|----------|-----------|---------------|
| **Trend Indicators** | Moving Average Period | 10, 15, 20, 30, 50 |
| **Risk Management** | Stop-Loss Percentage | 2%, 3%, 5%, 7%, 10% |
| **Timeframes** | Chart Interval | 1H, 4H, 1D |
| **Position Sizing** | Risk Per Trade | 1-5% of capital |

### 8.2 Optimization Criteria

Optimize in this priority order:

1. **Primary: Net Return %** - Maximize total return
2. **Secondary: Sharpe Ratio** - Risk-adjusted returns > 2.0 preferred
3. **Tertiary: Max Drawdown** - Keep below 15-20%
4. **Quaternary: Win Rate** - Sustainable 40-60%

### 8.3 Grid Search Methodology

```python
def optimize_parameters(data, param_grid, criteria):
    """
    Grid search optimization for trading strategy parameters.
    
    Args:
        data: Price data for optimization period
        param_grid: Dict of parameters to test
        criteria: Optimization criteria ranking
    
    Returns:
        optimal_params: Best parameter combination
        results_df: All tested combinations with metrics
    """
    results = []
    
    for ma_period in param_grid['ma_periods']:
        for stop_loss in param_grid['stop_loss_pcts']:
            for timeframe in param_grid['timeframes']:
                # Run backtest
                metrics = run_backtest(
                    data, 
                    ma_period=ma_period,
                    stop_loss=stop_loss,
                    timeframe=timeframe
                )
                
                # Calculate composite score
                score = calculate_score(metrics, criteria)
                
                results.append({
                    'ma_period': ma_period,
                    'stop_loss': stop_loss,
                    'timeframe': timeframe,
                    'net_return': metrics['net_return'],
                    'sharpe': metrics['sharpe'],
                    'max_drawdown': metrics['max_drawdown'],
                    'win_rate': metrics['win_rate'],
                    'score': score
                })
    
    # Sort by score descending
    results_df = pd.DataFrame(results).sort_values('score', ascending=False)
    
    return results_df.iloc[0], results_df

def calculate_score(metrics, criteria):
    """Calculate weighted score based on criteria."""
    score = 0
    
    # Net Return (40% weight)
    score += metrics['net_return'] * 0.40
    
    # Sharpe Ratio (30% weight)
    score += min(metrics['sharpe'], 5.0) * 10 * 0.30  # Cap at 5.0
    
    # Max Drawdown penalty (20% weight)
    score += (20 + metrics['max_drawdown']) * 0.20  # Less negative = better
    
    # Win Rate (10% weight)
    score += metrics['win_rate'] * 0.10
    
    return score
```

### 8.4 Asset-Specific Optimization

#### Stocks (e.g., GOOGL)
- **Optimal Timeframe**: Daily (1D)
- **MA Period**: 50 days (slower, captures earnings trends)
- **Stop-Loss**: 2-3% (tight for volatility)
- **Expected Return**: 60-80% annually in trending markets

#### Commodities (e.g., GC=F)
- **Optimal Timeframe**: 4H (captures session momentum)
- **MA Period**: 20 periods (~80 hours)
- **Stop-Loss**: 2-5% (wider for natural volatility)
- **Expected Return**: 30-50% annually in trending markets

#### Cryptocurrency (e.g., BTC-USD)
- **Optimal Timeframe**: 1H or 4H (faster for 24/7 trading)
- **MA Period**: 10-20 periods
- **Stop-Loss**: 3-5% (higher volatility)
- **Expected Return**: Highly variable, use with caution

### 8.5 Validation Requirements

Before accepting optimized parameters:

1. **In-Sample Testing**: Optimize on 70% of data
2. **Out-of-Sample Testing**: Validate on remaining 30%
3. **Walk-Forward Analysis**: Test on multiple time periods
4. **Robustness Check**: Parameters should work across similar assets

### 8.6 Anti-Overfitting Measures

To prevent curve-fitting:

- [ ] **Minimum Trade Count**: At least 20-30 trades for statistical significance
- [ ] **Parameter Stability**: Small changes in parameters should not drastically change results
- [ ] **Cross-Asset Testing**: Parameters should work on correlated assets
- [ ] **Timeframe Consistency**: Parameters should work on multiple timeframes
- [ ] **Market Regime Awareness**: Parameters should work in both bull and bear markets

### 8.7 Optimization Report Format

```
============================================================
PARAMETER OPTIMIZATION REPORT
============================================================
Asset:                {SYMBOL}
Period:               {START_DATE} to {END_DATE}
Initial Balance:      ${INITIAL}

OPTIMAL PARAMETERS:
  MA Period:          X days/periods
  Stop-Loss:          X%
  Timeframe:          XH/XD

PERFORMANCE METRICS:
  Net Return:         +XX.XX%
  Sharpe Ratio:       X.XXX
  Max Drawdown:       -XX.XX%
  Win Rate:           XX.X%
  Total Trades:       XX
  Profit Factor:      X.XX

VALIDATION RESULTS:
  In-Sample Return:   +XX%
  Out-of-Sample:      +XX%
  Walk-Forward:       PASS/FAIL

TOP 3 ALTERNATIVES:
  1. MA=X, SL=X% → Return: +XX%, Sharpe: X.XX
  2. MA=X, SL=X% → Return: +XX%, Sharpe: X.XX
  3. MA=X, SL=X% → Return: +XX%, Sharpe: X.XX
============================================================
```

### 8.8 Implementation Checklist

- [ ] Define parameter grid with reasonable ranges
- [ ] Implement composite scoring function
- [ ] Run grid search on in-sample data
- [ ] Validate top 3 parameter sets on out-of-sample data
- [ ] Check for overfitting (parameter stability)
- [ ] Test on correlated assets
- [ ] Document all results
- [ ] Save optimization report to `output/analysis/`
