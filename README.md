# Christian Qullamaggie Strategy

A comprehensive multi-signal breakout trading system implementing honest backtesting principles for quantitative trading research.

[![Python](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Backtesting](https://img.shields.io/badge/backtesting-event--driven-orange.svg)]()

## Overview

The Christian Qullamaggie Strategy is a sophisticated quantitative trading system designed to identify high-probability breakout opportunities across multiple asset classes. Built on the principles of transparency and realistic simulation, this system provides a robust framework for strategy development and backtesting.

### Key Features

- **Enhanced Breakout Strategy** - Multi-signal approach with 4 distinct entry types
- **Episodic Pivot (EP) Strategy** - Gap-up momentum trading with catalyst detection
- **Sklearn Grid Search Optimization** - Systematic parameter tuning with walk-forward validation
- **Event-Driven Backtesting Engine** - Realistic trade simulation with risk management
- **Comprehensive Risk Management** - Position sizing, stop-losses, and circuit breakers
- **TradingView Integration** - Pine Script v6 for chart trading

### How It Works

[![Architecture: Yahoo Finance data feeds the breakout and episodic pivot detectors; signals pass an entry gate, become one open position, and leave through two exit rules](docs/strategy-architecture.svg)](docs/strategy-architecture.svg)

For the full version with trade rules and known gaps, open [`docs/strategy-architecture.html`](docs/strategy-architecture.html) in a browser after cloning.

---

## Project Structure

Following the [Guiding Principles](Guiding_Principles.md) for honest backtesting:

```
Christian_Qullamaggie/
├── README.md                           # This file
├── config.py                           # Configuration parameters (Python)
├── config.json                        # Configuration (JSON)
├── Guiding_Principles.md              # Backtesting standards document
├── main.py                             # Main entry point
├── requirements.txt                    # Python dependencies
├── requirements-validation.txt         # Exact versions for the validation
├── .env.example                        # Environment variables template
│
├── backtest/                          # Core backtesting engine
│   ├── __init__.py
│   ├── engine.py                      # Event-driven backtest engine
│   ├── performance.py                 # Performance metrics & reporting
│   └── trade_log.py                   # Trade logging (CSV format)
│
├── data/                              # Data management
│   ├── __init__.py
│   └── data_fetcher.py                # Multi-source data fetching with caching
│
├── indicators/                        # Technical indicators
│   ├── __init__.py
│   ├── moving_averages.py             # EMA calculations
│   ├── volatility.py                  # ATR, ADR, range metrics
│   └── volume.py                      # RVOL, volume spikes
│
├── strategies/                        # Strategy implementations
│   ├── __init__.py
│   ├── breakout.py                    # Enhanced breakout strategy
│   ├── episodic_pivot.py              # EP gap strategy
│   ├── sklearn_optimizer.py           # sklearn grid search optimizer
│   └── qullamaggie_pine_v6.pine       # TradingView Pine Script v6
│
├── risk/                              # Risk management
│   ├── __init__.py
│   ├── position_sizing.py             # Position size calculations
│   └── risk_manager.py                # Risk controls & circuit breakers
│
├── output/                            # Generated results
│   ├── backtest_results.txt           # Backtest output
│   └── multi_asset_optimization_summary.csv
│
├── validation/                        # Validation of the breakout strategy (see Validation)
│   ├── settings.py                    # Frozen settings, candidates and gates
│   ├── universe.py, panel.py          # Binance data and price table
│   ├── kernel.py                      # Fast backtest
│   ├── selection.py, metrics.py       # Cross-validation, PSR, DSR, PBO
│   ├── permute.py, mcpt.py            # Permutation tests
│   ├── random_entry.py                # Random-entry test of the classic breakout
│   └── gates.py, report.py, plots.py  # Verdict, tables and charts
│
├── notebooks/
│   └── cq_breakout_validation.ipynb   # Validation results
│
├── scripts/
│   └── build_notebook.py              # Writes and runs the notebook
│
├── tests/                             # pytest suite
│
├── results/                           # Optimization and validation results
│   ├── cq_validation_summary.json     # Validation gates, tables and permuted scores
│   ├── xar_optimizer_summary_*.json   # XAR optimizer results
│   └── xar_train_results_*.csv        # Training data
│
├── deploy/                            # Deployment files
│   └── tradingview/
│       └── qullamaggie_breakout_v6.pine  # Production Pine Script
│
└── docs/                              # Documentation
    ├── Christian_Qullamaggie_En.pdf
    ├── Christian_Qullamaggie_En.docx
    ├── Christian_Qullamaggie_CN.pdf
    ├── strategy-architecture.svg          # Architecture diagram (shown above)
    └── strategy-architecture.html         # Same diagram with notes
```

---

## Quick Start

### Installation

1. **Clone the repository**:
```bash
git clone <repository-url>
cd Christian_Qullamaggie
```

2. **Install dependencies**:
```bash
pip install -r requirements.txt
```

Required packages:
- `pandas>=1.5.0` - Data manipulation
- `numpy>=1.21.0` - Numerical computing
- `yfinance>=0.2.0` - Market data fetching
- `vectorbt>=0.24.0` - Backtesting framework
- `matplotlib>=3.5.0` - Visualization
- `tqdm>=4.60.0` - Progress bars

3. **Configure data path** (optional):
Edit `config.json` to set your preferred data cache location:
```json
{
  "data": {
    "pool_path": "D:\\Data",
    "staleness_days": 30
  }
}
```

### Basic Usage

Run a complete backtest:
```bash
python main.py
```

Run quick test with limited tickers:
```bash
python main.py --quick
```

Run only breakout strategy:
```bash
python main.py --breakout-only
```

Run only EP strategy:
```bash
python main.py --ep-only
```

---

## Strategies

### Enhanced Breakout Strategy

The flagship strategy implementing Christian Qullamaggie's breakout methodology with four distinct signal types:

#### 1. Classic Breakout
Identifies stocks that have:
- Prior surge of 10-150% over 63 days
- Consolidation period of 5-42 days
- Volume confirmation (RVOL > 1.2x)
- Price breaking above consolidation range

**Configuration** (`config.json`):
```json
"breakout": {
  "prior_surge_min_pct": 0.10,
  "prior_surge_max_pct": 1.50,
  "consolidation_min_days": 5,
  "rvol_threshold": 1.2
}
```

#### 2. Trend Pullback
Enters on pullbacks to EMA in established uptrends:
- Strong uptrend (price > EMA50)
- Pullback to EMA20 (within 8%)
- RVOL > 1.2 for confirmation
- Price recovering from pullback

#### 3. Volume Surge
Captures volume-driven momentum:
- Volume spikes 2x average (RVOL > 2.0)
- Positive price momentum (3%+ in 5 days)
- Trading above 20-day MA
- Strong close (> open)

#### 4. Momentum Continuation
Enters after brief pauses in strong trends:
- Strong prior momentum (5%+ in 10 days)
- Brief consolidation (1-3 days tight range)
- Resumption above prior highs
- Volume returning to trend

### EP (Episodic Pivot) Strategy

Captures explosive gap-up opportunities driven by unexpected catalysts:

**Entry Criteria**:
- Gap up of 5%+ from previous close
- Massive volume (RVOL > 3.0)
- Pre-EP consolidation (3-6 month base)
- Opening Range Breakout (ORB) confirmation

**Key Features**:
- Hourly timeframe for precise entry timing
- Opening range breakout detection
- Catalyst type classification
- Tight stop-loss below ORB low

**Configuration**:
```json
"ep": {
  "min_gap_pct": 0.05,
  "rvol_threshold": 3.0,
  "orb_period_minutes": 30,
  "consolidation_lookback": 126
}
```

---

## Grid Search Optimizers

The system includes parameter optimization tools for finding optimal strategy configurations:

### Sklearn Grid Search Optimizer (`strategies/sklearn_optimizer.py`)

Advanced optimizer using sklearn's ParameterGrid for systematic parameter tuning with the Christian Qullamaggie strategy.

**Features**:
- Multi-ticker batch optimization
- 4 signal types (Breakout, Pullback, Volume, Momentum)
- Walk-forward validation
- Composite scoring (Sharpe ratio weighted)
- Results export to CSV and PNG
- Detailed performance metrics

**Usage**:
```bash
# Single ticker
python strategies/sklearn_optimizer.py --symbols VTI

# Multiple tickers
python strategies/sklearn_optimizer.py --symbols ETH,XRP,GOLD,GOOG,TSLA,VDE,XAR,VONG,VOOG,VTI,VXUS

# Custom date range
python strategies/sklearn_optimizer.py --symbols VTI --start 2024-01-01 --end 2026-02-28 --balance 50000
```

**Parameter Grid**:
| Parameter | Default | Range |
|-----------|---------|-------|
| ema_fast | 10, 20 | [5, 10, 15, 20] |
| ema_mid | 20, 50 | [10, 20, 30] |
| ema_slow | 50 | [30, 50, 80] |
| prior_surge_min_pct | 0.10 | [0.05, 0.10, 0.15] |
| consolidation_min_days | 5, 10 | [3, 5, 7, 10] |
| rvol_threshold | 1.5 | [1.0, 1.5, 2.0] |
| stop_atr_mult | 2.0 | [1.5, 2.0, 2.5] |

**Output**:
- `output/multi_asset_optimization_summary.csv` - Combined results
- `output/{ticker}_qullamaggie_optimization.png` - Equity curves
- `output/{ticker}_qullamaggie_optimization.csv` - Full parameter results
- `results/xar_optimizer_summary_{timestamp}.json` - XAR optimization results
- `results/xar_train_results_{timestamp}.csv` - Training data

---

## TradingView Integration

### Pine Script v6 (`strategies/qullamaggie_pine_v6.pine`)

Fully compatible TradingView Pine Script v6 implementation of the Christian Qullamaggie strategy.

**Features**:
- 4 toggleable signal types
- Real-time chart visualization
- Configurable parameters via input settings
- Alert conditions for all signal types
- Trailing stop support

**Signal Types**:
| Signal | Description |
|--------|-------------|
| Breakout | Prior surge (10-150%) + consolidation (5+ days) + RVOL > 1.5 |
| Pullback | Price pulls back to EMA20 in uptrend (EMA50) |
| Volume | Volume spike (RVOL > 2.0) + momentum (3%+ in 5 days) |
| Momentum | Strong trend + brief pause + resumption |

**Parameters**:
| Group | Parameter | Default |
|-------|-----------|---------|
| EMA | Fast/Mid/Slow | 10/20/50 |
| Breakout | Prior Surge Min/Max | 10%/150% |
| Breakout | Consolidation Days | 5 |
| Breakout | RVOL Threshold | 1.5 |
| Risk | Stop ATR Multiplier | 2.0 |
| Risk | Trailing Stop | Enabled |

**Usage**:
1. Open TradingView chart
2. Click Pine Editor > New
3. Copy contents from `strategies/qullamaggie_pine_v6.pine`
4. Add to chart
5. Configure parameters in settings

**Production Version** (`deploy/tradingview/qullamaggie_breakout_v6.pine`):
- Optimized for live trading deployment
- Includes additional risk management features

**Exits differ from the Python engine**: the Pine scripts were not changed. The production version still uses the old exits (partial sales on days 3 and 5, EMA10 after that, 20 days), and `strategies/qullamaggie_pine_v6.pine` uses an ATR trailing stop.

**Alerts**:
- Breakout Alert
- Pullback Alert
- Volume Alert
- Momentum Alert
- Any Long Signal

---

## Data Management

Implements [Guiding Principles Section 3.6](Guiding_Principles.md) for proper data management:

### DataFetcher Class

The `DataFetcher` provides robust market data acquisition with caching:

```python
from data.data_fetcher import DataFetcher

fetcher = DataFetcher(start_date="2024-01-01", end_date="2024-12-31")

# Fetch daily data
daily_data = fetcher.fetch_daily_data(["AAPL", "MSFT", "GOOGL"])

# Fetch hourly data for EP strategy
hourly_data = fetcher.fetch_hourly_data(["NVDA", "TSLA"])
```

### Key Features

| Feature | Description |
|---------|-------------|
| **Caching** | Automatic local cache with configurable staleness (default: 30 days) |
| **Multi-Source** | Yahoo Finance (default), Alpha Vantage, Polygon support |
| **File Naming** | `{symbol}_{interval}_{start_date}_{end_date}.csv` |
| **Stale Fallback** | Uses cached data if network fetch fails |
| **Cache Management** | Clear specific tickers or entire cache |

### File Naming Convention

Cached files follow the format:
```
{symbol}_{interval}_{start_date}_{end_date}.csv
```

Examples:
- `AAPL_1d_20240101_20241231.csv`
- `BTC-USD_1h_20250101_20250228.csv`
- `XAR_1d_20200101_20241231.csv`

### Configuration

```json
"data": {
  "pool_path": "D:\\Data",
  "staleness_days": 30,
  "sources": ["yahoo", "alpha_vantage"],
  "api_keys": {
    "alpha_vantage": "YOUR_API_KEY",
    "polygon": "YOUR_API_KEY"
  }
}
```

---

## Backtesting Engine

The event-driven backtesting engine implements all [Guiding Principles](Guiding_Principles.md) for honest backtesting:

### Core Features

| Principle | Implementation |
|-----------|----------------|
| **Trade Logging** | Complete CSV trade log with all required fields |
| **Report Format** | Summary statistics + granular trade data |
| **Risk Management** | Stop-losses, max drawdown limits, position sizing |
| **Look-Ahead Bias Prevention** | Bar close execution, signal-before-entry |
| **Realistic Execution** | Slippage, commission, spread, fill reliability |
| **Position Sizing Integrity** | Balance checks, sellable unit enforcement |
| **Transparency** | Every execution logged, all parameters documented |

### Trade Log Format

Following Guiding Principles Section 1:

```csv
id,timestamp,symbol,side,quantity,exec_price,wap,gross_value,pnl,accum_pnl,sellable_units,indicators,remark
1,2025-01-22 07:00,XRP-USD,BUY,500.0,3.1687,3.1687,1584.35,0.00,0.00,500.0,"{""ema"":3.12,""rsi"":29.6}","Trend UP + RSI Oversold"
```

### Transaction Cost Assumptions

```json
"transaction_costs": {
  "commission_pct": 0.001,      // 0.1% per trade
  "slippage_pct": 0.0002,       // 0.02% slippage
  "spread_pct": 0.0001,         // 0.01% spread
  "fill_reliability": 0.95      // 95% fill rate
}
```

### Risk Management

```json
"risk": {
  "max_position_pct": 0.25,     // Max 25% per position
  "max_risk_per_trade": 0.015,  // 1.5% risk per trade
  "stop_atr_multiplier": 2.0,   // 2x ATR stop-loss
  "circuit_breaker_losses": 4,  // Stop after 4 consecutive losses
  "max_drawdown_limit": 0.20    // Stop at 20% drawdown
}
```

---

## Validation

**Verdict: REJECT.** Tested on every liquid Binance spot USDT coin, delisted ones included, from 2020 to November 2026, the breakout strategy passed 1 of 7 gates. It needs all of them. The gates were fixed before any result existed.

| Gate | Value | Needed | Result |
|---|---|---|---|
| PSR (walk-forward) | 0.0002 | ≥ 0.95 | FAIL |
| DSR (walk-forward, 54 trials) | 0.0000 | ≥ 0.95 | FAIL |
| PBO (54 candidates) | 0.3465 | ≤ 0.2 | FAIL |
| In-sample permutation p-value | 0.4715 | < 0.01 | FAIL |
| Walk-forward permutation p-value | 1.0000 | < 0.01 | FAIL |
| Median CPCV path net profit factor | 1.0773 | > 1 | pass |
| Walk-forward net profit factor, worse of the two fills | 0.7666 | > 1 | FAIL |

[`notebooks/cq_breakout_validation.ipynb`](notebooks/cq_breakout_validation.ipynb) explains the terms and shows the data, assumptions, charts, code audit and limits. It can be read without running anything. The gate inputs, result tables and all permuted scores are in `results/cq_validation_summary.json`.

**Follow-up on the classic breakout alone:** a random-entry test found no edge in it either (p = 0.58, needed < 0.01). Similar coins bought on random days of the same month did as well as the breakouts. To run only this test: `python -m validation.random_entry`. The results are in `results/random_entry_test.json`.

For the validation, the 20-day time exit, the partial sale and the EMA10 exit are switched off in the `exit` section of `config.json`. This applies to episodic pivot trades too, because both strategies share the exit code. Set the three switches to `true` to get them back.

To run it again you need Linux (on Windows use WSL) and Python 3.13. It takes about 20 minutes on 4 cores. Other package versions or processors may change the last digits.

```bash
pip install -r requirements-validation.txt
python -m validation.universe      # download the prices, about 50 MB on disk
python -m validation.mcpt is       # 1,000 in-sample permutations
python -m validation.mcpt wf       # 1,000 walk-forward permutations
python scripts/build_notebook.py   # run the notebook and rewrite the summary
```

A stopped permutation run continues where it left off.

---

## Configuration

All strategy parameters are centralized in `config.json`:

### Asset Classes

```json
"assets": {
  "Growth_ETFs": ["QQQ", "VGT", "IYW"],
  "Small_Cap_ETFs": ["IWM", "VB"],
  "Semiconductors": ["SMH", "SOXX"],
  "Energy_ETFs": ["XLE", "OIH"],
  "Biotech_ETFs": ["XBI", "IBB"],
  "Defense_ETFs": ["ITA", "XAR"],
  "Space_ETFs": ["UFO", "SPCE"],
  "Tech_ETFs": ["XLK", "IYW"],
  "Healthcare_ETFs": ["XLV", "IBB"]
}
```

### Backtest Settings

```json
"backtest": {
  "initial_capital": 100000,
  "start_date": "2024-01-01",
  "end_date": "2026-02-28",
  "timeframes": ["1D", "4H"]
}
```

### Exit Strategy

A position is sold at the close when the day's low touches the stop, or otherwise when the close is below EMA20. The breakout stop is the entry price minus 2 x ATR (fixed in `strategies/breakout.py`). The older exits are off; set these switches to `true` to turn them back on:

```json
"exit": {
  "scale_out_enabled": false,               // sell half from day 3 if in profit, stop to entry price
  "scale_out_days": 3,
  "scale_out_pct": 0.50,
  "ema10_exit_after_scale_enabled": false,  // after the half sale, exit below EMA10
  "time_exit_enabled": false,               // sell after 20 days
  "time_based_exit_days": 20
}
```

### Position Sizing

```json
"position_sizing": {
  "max_position_pct": 0.25,
  "max_risk_per_trade": 0.015,
  "scale_in_enabled": true,
  "scale_in_pullback_pct": 0.05,
  "scale_in_pct": 0.25,
  "max_positions": 4
}
```

---

## Usage Examples

### Run Complete Backtest

```bash
python main.py
```

This will:
1. Fetch market data for all asset classes
2. Run both Breakout and EP strategies
3. Generate performance reports and visualizations
4. Save trade logs

### Run Sklearn Optimizer

```bash
python strategies/sklearn_optimizer.py --symbols VTI
```

Optimizes parameters for the specified ticker(s):
- Single ticker or multi-ticker optimization
- Walk-forward validation
- Results saved to output/ and results/ directories

### Quick Test Mode

```bash
python main.py --quick
```

Runs a fast test with limited tickers (AAPL, NVDA, BTC-USD) for rapid iteration.

### Run Only Breakout Strategy

```bash
python main.py --breakout-only
```

### Run Only EP Strategy

```bash
python main.py --ep-only
```

### Custom Data Range

Modify `config.py`:
```python
BACKTEST_START = "2022-01-01"
BACKTEST_END = "2024-12-31"
```

Then run:
```bash
python main.py
```

---

## Output Files

After running backtests, the following files are generated:

### Output Directory (`output/`)

| File | Description |
|------|-------------|
| `backtest_results.txt` | Backtest output summary |
| `multi_asset_optimization_summary.csv` | Combined optimization results |

### Results Directory (`results/`)

| File | Description |
|------|-------------|
| `xar_optimizer_summary_{timestamp}.json` | XAR optimization results |
| `xar_train_results_{timestamp}.csv` | Training data with signals |

### Trade Log

| File | Description |
|------|-------------|
| `trade_log.csv` | Complete trade transaction log (generated in output/) |

### Visualizations

| File | Description |
|------|-------------|
| `equity_curves.png` | Portfolio equity curves over time |
| `returns_distribution.png` | Distribution of trade returns |
| `trade_analysis.png` | Win/loss analysis and metrics |
| `drawdown_chart.png` | Drawdown analysis |

---

## Requirements

### Python Version
- Python 3.8 or higher (3.13 recommended)

### Core Dependencies

```txt
pandas>=1.5.0
numpy>=1.21.0
yfinance>=0.2.0
matplotlib>=3.5.0
tqdm>=4.60.0
scikit-learn>=1.0.0
```

### Install All Requirements

```bash
pip install -r requirements.txt
```

---

## Anti-Cheating Checklist

Before claiming backtest results, verify:

- [ ] **No Stop-Loss Exploitation**: Does the strategy have proper risk controls?
- [ ] **Intrabar Realism**: Are entries/exits at realistic prices (close, not high/low)?
- [ ] **Transaction Costs**: Are fees and spreads deducted?
- [ ] **Sellable Unit Enforcement**: Can the backtest sell more than owned?
- [ ] **Drawdown Reporting**: Is maximum drawdown explicitly reported?
- [ ] **Parameter Robustness**: Do parameters work across different timeframes/assets?
- [ ] **Out-of-Sample Testing**: Has the strategy been tested on data not used in optimization?

See [Guiding Principles Section 4](Guiding_Principles.md) for complete checklist.

---

## Performance Metrics

The system reports comprehensive performance metrics following industry standards:

### Summary Statistics

| Metric | Description |
|--------|-------------|
| `initial_balance` | Starting capital |
| `final_equity` | Ending capital (cash + positions) |
| `net_return_pct` | Total percentage return |
| `total_trades` | Number of closed trades |
| `win_rate` | Winning trades percentage |
| `max_drawdown_pct` | Maximum peak-to-trough decline |
| `sharpe_ratio` | Risk-adjusted return metric |
| `avg_trade_pnl` | Average profit/loss per trade |

### Example Output

This shows the format only. The numbers are not a validated result; see [Validation](#validation) for those.

```
========================================================
BACKTEST RESULTS - Christian Qullamaggie Strategy
========================================================
Symbol:               QQQ
Period:               2024-01-01 to 2025-12-31
Interval:             1D
Initial Balance:      $100,000.00
Final Equity:         $118,800.00
Net Return:           +18.80%
Total Trades:         35
Win Rate:             94.29% (33/35)
Total Executions:     70
Max Drawdown:         -12.45%
Sharpe Ratio:         1.85
Avg Trade P&L:        +$53.71

TRANSACTION COSTS APPLIED:
  - Commission: 0.1% per trade
  - Slippage: 0.02% applied

RISK CONTROLS:
  - Stop Loss: 2x ATR per trade
  - Max Positions: 4
  - Max Drawdown Exit: 20%
========================================================
```

---

## License

This project is open source and available under the MIT License.

---

## Acknowledgments

This project implements the trading methodology of Christian Qullamaggie, a renowned quantitative trader known for systematic breakout strategies. The backtesting framework follows the "Guiding Principles for Honest Backtesting" to ensure transparency and prevent overfitting.

---

## Version History

| Version | Date | Changes |
|---------|------|---------|
| 1.6 | 2026-03-09 | Updated README to reflect current codebase structure |
| 1.5 | 2026-03-04 | Added sklearn optimizer with multi-ticker support, TradingView Pine Script v6 |
| 1.4 | 2026-02-28 | Enhanced EP strategy with ORB confirmation |
| 1.3 | 2026-02-28 | Added parameter optimization framework |
| 1.2 | 2026-02-15 | Enhanced breakout with 4 signal types |
| 1.1 | 2026-02-01 | Initial EP strategy implementation |
| 1.0 | 2026-01-15 | Initial release |

---

## Contact & Support

For questions, bug reports, or feature requests, please open an issue on the repository.

**Disclaimer**: This software is for educational and research purposes only. Trading involves substantial risk of loss. Past performance does not guarantee future results.
