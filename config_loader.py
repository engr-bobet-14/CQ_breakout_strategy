"""
Configuration loader for Christian Qullamaggie Strategy
Loads from config.json as per Guiding Principles Section 7
"""

import json
import os
from typing import Any, Dict

# Global config cache
_config = None


def load_config(config_path: str = None) -> Dict[str, Any]:
    """
    Load configuration from JSON file.
    
    Args:
        config_path: Path to config.json (defaults to project root)
    
    Returns:
        Configuration dictionary
    """
    global _config
    
    if _config is not None:
        return _config
    
    if config_path is None:
        # Get the directory where config_loader.py is located
        base_dir = os.path.dirname(os.path.abspath(__file__))
        config_path = os.path.join(base_dir, 'config.json')
    
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Config file not found: {config_path}")
    
    with open(config_path, 'r') as f:
        _config = json.load(f)
    
    return _config


def get_config() -> Dict[str, Any]:
    """Get cached configuration, loading if necessary"""
    global _config
    if _config is None:
        _config = load_config()
    return _config


def reload_config(config_path: str = None) -> Dict[str, Any]:
    """Force reload configuration from file"""
    global _config
    _config = None
    return load_config(config_path)


# Backward compatibility - expose common config values
def _get_compat_value(path: str, default: Any = None) -> Any:
    """Get nested config value using dot notation"""
    config = get_config()
    keys = path.split('.')
    
    value = config
    for key in keys:
        if isinstance(value, dict):
            value = value.get(key)
            if value is None:
                return default
        else:
            return default
    
    return value


# Common config accessors with defaults
INITIAL_CAPITAL = _get_compat_value('backtest.initial_capital', 100000)
BACKTEST_START = _get_compat_value('backtest.start_date', '2020-01-01')
BACKTEST_END = _get_compat_value('backtest.end_date', '2025-01-01')
BACKTEST_TIMEFRAMES = _get_compat_value('backtest.timeframes', ['1D'])

# Assets
ALL_ASSETS = _get_compat_value('assets', {})

# Strategies
BREAKOUT_CONFIG = _get_compat_value('strategies.breakout', {})
MOMENTUM_CONTINUATION_CONFIG = _get_compat_value('strategies.momentum_continuation', {})
TREND_PULLBACK_CONFIG = _get_compat_value('strategies.trend_pullback', {})
VOLUME_SURGE_CONFIG = _get_compat_value('strategies.volume_surge', {})
EP_CONFIG = _get_compat_value('strategies.ep', {})

# Exit and Position Sizing
EXIT_CONFIG = _get_compat_value('exit', {})
POSITION_SIZING_CONFIG = _get_compat_value('position_sizing', {})

# Risk
RISK_CONFIG = _get_compat_value('risk', {})

# Transaction costs
TRANSACTION_COSTS = _get_compat_value('transaction_costs', {})

# Data
DATA_CONFIG = _get_compat_value('data', {})

# Integrity
BACKTEST_INTEGRITY = _get_compat_value('integrity', {})


if __name__ == "__main__":
    # Test config loading
    config = load_config()
    print("Configuration loaded successfully!")
    print(f"Version: {config.get('version')}")
    print(f"Initial Capital: ${config['backtest']['initial_capital']:,}")
    print(f"Assets: {sum(len(v) for v in config['assets'].values())} tickers")
    print(f"Data Pool: {config['data']['pool_path']}")
