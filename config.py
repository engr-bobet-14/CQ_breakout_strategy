"""
Configuration file for Christian Qullamaggie Strategy Backtesting
"""

# Backtest Parameters
INITIAL_CAPITAL = 100_000
BACKTEST_START = "2024-01-01"
BACKTEST_END = "2026-02-28"

# Asset Tickers - Mixed Portfolio for Qullamaggie Strategy
# Growth ETFs, High Momentum Stocks, Large Tech, Chinese Tech, Sector ETFs, Biotech
GROWTH_ETFS = ["QQQ", "TNA", "SOXL", "ARKK"]
HIGH_MOMENTUM = ["PLTR", "COIN", "SMCI", "RIVN", "MSTR"]
LARGE_TECH = ["NVDA", "META", "AMZN", "GOOGL"]
CHINESE_TECH = ["BABA", "JD"]
SECTOR_ETFS = ["XLE", "XLF", "XLV", "XLK"]
BIOTECH = ["ARNA", "REGN", "MRNA"]

ALL_ASSETS = {
    "Growth_ETFs": GROWTH_ETFS,
    "High_Momentum": HIGH_MOMENTUM,
    "Large_Tech": LARGE_TECH,
    "Chinese_Tech": CHINESE_TECH,
    "Sector_ETFs": SECTOR_ETFS,
    "Biotech": BIOTECH
}

# Core Breakout Strategy Parameters
BREAKOUT_CONFIG = {
    "prior_surge_min_pct": 0.20,        # Minimum 20% surge (reduced from 30%)
    "prior_surge_max_pct": 1.00,        # Maximum 100% surge
    "prior_surge_lookback_days": 63,    # ~3 months
    "consolidation_min_days": 10,       # 2 weeks minimum
    "consolidation_max_days": 42,       # 2 months maximum
    "ema_fast": 10,
    "ema_mid": 20,
    "ema_slow": 50,
    "volume_avg_period": 20,            # For RVOL calculation
}

# Episodic Pivot Strategy Parameters
EP_CONFIG = {
    "min_gap_pct": 0.05,                # Minimum 5% gap up (reduced from 10%)
    "rvol_threshold": 3.0,              # Relative volume threshold
    "orb_period_minutes": 30,           # Opening range breakout period
    "consolidation_lookback": 126,      # 6 months for pre-EP consolidation
}

# Exit Strategy Parameters (old values: nothing imports this file; the engine reads config.json,
# where scaling out and the EMA10 exit are switched off)
EXIT_CONFIG = {
    "scale_out_days": 5,                # Scale out after 5 days
    "scale_out_pct": 0.33,              # Sell 1/3 of position
    "trail_ema_fast": 10,               # Trail using EMA10
    "trail_ema_mid": 20,                # Final exit below EMA20
}

# Transaction Costs (Guiding Principles 3.3)
TRANSACTION_COSTS = {
    "commission_pct": 0.001,            # 0.1% commission per trade
    "slippage_pct": 0.0002,             # 0.02% slippage applied
    "spread_pct": 0.0001,               # 0.01% bid-ask spread
    "fill_reliability": 0.95,           # 95% fill rate simulation
}

# Risk Management Parameters (Guiding Principles 3.1, 3.4)
RISK_CONFIG = {
    "max_position_pct": 0.20,           # 20% max position size
    "max_risk_per_trade": 0.01,         # 1% max risk per trade
    "stop_atr_multiplier": 1.5,         # Max stop = 1.5x ATR
    "circuit_breaker_losses": 4,        # Halt after 4 consecutive losses
    "max_drawdown_limit": 0.20,         # 20% max drawdown before halting
    "enforce_balance_check": True,      # Check balance before buying
    "enforce_sellable_units": True,     # Check sellable units before selling
}

# Data Management Standards (Guiding Principles 3.6)
DATA_CONFIG = {
    "pool_path": "D:\\Data",
    "staleness_days": 30,
    "sources": ["yahoo"],
}

# Backtest Integrity Settings (Guiding Principles 3.2, 3.5)
BACKTEST_INTEGRITY = {
    "use_close_prices": True,           # Execute at bar close, not high/low
    "signal_before_entry": True,        # Signal must form before entry
    "log_all_executions": True,         # Log every execution (no silent skipping)
    "report_losing_streaks": True,      # Include all periods in report
    "version": "1.1",                   # Config version for reproducibility
}
