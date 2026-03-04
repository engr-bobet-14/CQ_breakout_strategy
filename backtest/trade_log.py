"""
Trade Transaction Log Module (Guiding Principles Section 1)

Implements the required trade log format with all mandatory fields:
- id: Unique sequential trade identifier
- timestamp: Execution time (YYYY-MM-DD HH:MM)
- symbol: Asset symbol
- side: BUY or SELL
- quantity: Number of units traded
- exec_price: Actual execution price
- wap: Weighted Average Price of position after execution
- gross_value: quantity × exec_price
- pnl: Realized Profit/Loss (0 for open positions)
- accum_pnl: Cumulative realized P&L after this trade
- sellable_units: Available units to sell after execution
- indicators: Strategy indicators at entry (JSON)
- remark: Trade reason or trigger
"""

import pandas as pd
import json
import os
from datetime import datetime
from typing import Dict, List, Optional, Any
from dataclasses import dataclass, asdict
import csv


@dataclass
class TradeLogEntry:
    """Data class for a single trade log entry"""
    id: int
    timestamp: str
    symbol: str
    side: str  # BUY or SELL
    quantity: float
    exec_price: float
    wap: float
    gross_value: float
    pnl: float
    accum_pnl: float
    sellable_units: float
    indicators: str  # JSON string
    remark: str
    
    def to_dict(self) -> Dict:
        """Convert to dictionary"""
        return asdict(self)
    
    def to_csv_row(self) -> List:
        """Convert to CSV row list"""
        return [
            self.id,
            self.timestamp,
            self.symbol,
            self.side,
            self.quantity,
            self.exec_price,
            self.wap,
            self.gross_value,
            self.pnl,
            self.accum_pnl,
            self.sellable_units,
            self.indicators,
            self.remark
        ]


class TradeLog:
    """
    Trade Transaction Log Manager
    
    Maintains a complete log of all trade executions following
    the Guiding Principles format for honest backtesting.
    """
    
    CSV_HEADERS = [
        'id', 'timestamp', 'symbol', 'side', 'quantity', 'exec_price',
        'wap', 'gross_value', 'pnl', 'accum_pnl', 'sellable_units',
        'indicators', 'remark'
    ]
    
    def __init__(self, output_path: str = None):
        """
        Initialize trade log
        
        Args:
            output_path: Path to save CSV file
        """
        self.entries: List[TradeLogEntry] = []
        self.output_path = output_path
        self.trade_counter = 0
        self.accum_pnl = 0.0
        
        # Track positions per symbol for WAP and sellable_units
        # symbol -> {'quantity': float, 'wap': float}
        self.positions: Dict[str, Dict] = {}
    
    def _format_timestamp(self, dt: datetime) -> str:
        """Format datetime to YYYY-MM-DD HH:MM"""
        if isinstance(dt, datetime):
            return dt.strftime('%Y-%m-%d %H:%M')
        return str(dt)
    
    def _format_indicators(self, indicators: Dict) -> str:
        """Format indicators dict to JSON string"""
        if indicators is None:
            return '{}'
        return json.dumps(indicators)
    
    def _calculate_wap(self, symbol: str, side: str, quantity: float, price: float) -> float:
        """
        Calculate Weighted Average Price after execution
        
        When BUYING:
          new_wap = (existing_qty × existing_wap + new_qty × new_price) / (existing_qty + new_qty)
        
        When SELLING:
          wap remains unchanged (realized_pnl calculated separately)
        """
        if symbol not in self.positions:
            self.positions[symbol] = {'quantity': 0.0, 'wap': 0.0}
        
        pos = self.positions[symbol]
        
        if side == 'BUY':
            existing_qty = pos['quantity']
            existing_wap = pos['wap']
            
            new_qty = existing_qty + quantity
            if new_qty > 0:
                new_wap = (existing_qty * existing_wap + quantity * price) / new_qty
            else:
                new_wap = price
            
            pos['quantity'] = new_qty
            pos['wap'] = new_wap
            return new_wap
        
        else:  # SELL
            # WAP doesn't change on sell
            return pos['wap']
    
    def _get_sellable_units(self, symbol: str, side: str, quantity: float) -> float:
        """
        Calculate sellable units after execution
        
        sellable_units += quantity (on BUY)
        sellable_units -= quantity (on SELL)
        """
        if symbol not in self.positions:
            self.positions[symbol] = {'quantity': 0.0, 'wap': 0.0}
        
        pos = self.positions[symbol]
        
        if side == 'BUY':
            pos['quantity'] += quantity
        else:  # SELL
            pos['quantity'] -= quantity
        
        return max(0.0, pos['quantity'])
    
    def _calculate_pnl(self, symbol: str, side: str, quantity: float, price: float) -> float:
        """
        Calculate realized P&L for SELL orders
        
        realized_pnl = (sell_price - existing_wap) × sell_quantity
        """
        if side == 'BUY':
            return 0.0
        
        if symbol not in self.positions:
            return 0.0
        
        wap = self.positions[symbol]['wap']
        pnl = (price - wap) * quantity
        return pnl
    
    def log_trade(self,
                  timestamp: datetime,
                  symbol: str,
                  side: str,
                  quantity: float,
                  exec_price: float,
                  indicators: Dict = None,
                  remark: str = "") -> TradeLogEntry:
        """
        Log a trade execution
        
        Args:
            timestamp: Execution time
            symbol: Asset symbol
            side: BUY or SELL
            quantity: Number of units traded
            exec_price: Actual execution price
            indicators: Strategy indicators at entry
            remark: Trade reason or trigger
            
        Returns:
            TradeLogEntry object
        """
        self.trade_counter += 1
        
        # Calculate WAP before updating position
        wap = self._calculate_wap(symbol, side, quantity, exec_price)
        
        # Calculate gross value
        gross_value = quantity * exec_price
        
        # Calculate realized P&L (only for SELL)
        pnl = self._calculate_pnl(symbol, side, quantity, exec_price)
        
        # Update accumulated P&L
        self.accum_pnl += pnl
        
        # Get sellable units after this trade
        sellable_units = self._get_sellable_units(symbol, side, quantity)
        
        # Create entry
        entry = TradeLogEntry(
            id=self.trade_counter,
            timestamp=self._format_timestamp(timestamp),
            symbol=symbol,
            side=side.upper(),
            quantity=round(quantity, 4),
            exec_price=round(exec_price, 6),
            wap=round(wap, 6),
            gross_value=round(gross_value, 2),
            pnl=round(pnl, 2),
            accum_pnl=round(self.accum_pnl, 2),
            sellable_units=round(sellable_units, 4),
            indicators=self._format_indicators(indicators),
            remark=remark
        )
        
        self.entries.append(entry)
        return entry
    
    def log_buy(self,
                timestamp: datetime,
                symbol: str,
                quantity: float,
                exec_price: float,
                indicators: Dict = None,
                remark: str = "") -> TradeLogEntry:
        """Convenience method to log a BUY trade"""
        return self.log_trade(timestamp, symbol, 'BUY', quantity, exec_price, indicators, remark)
    
    def log_sell(self,
                 timestamp: datetime,
                 symbol: str,
                 quantity: float,
                 exec_price: float,
                 indicators: Dict = None,
                 remark: str = "") -> TradeLogEntry:
        """Convenience method to log a SELL trade"""
        return self.log_trade(timestamp, symbol, 'SELL', quantity, exec_price, indicators, remark)
    
    def get_position(self, symbol: str) -> Dict:
        """Get current position for a symbol"""
        return self.positions.get(symbol, {'quantity': 0.0, 'wap': 0.0})
    
    def get_sellable_units(self, symbol: str) -> float:
        """Get current sellable units for a symbol"""
        return self.positions.get(symbol, {}).get('quantity', 0.0)
    
    def to_dataframe(self) -> pd.DataFrame:
        """Convert all entries to a DataFrame"""
        if not self.entries:
            return pd.DataFrame(columns=self.CSV_HEADERS)
        
        data = [entry.to_dict() for entry in self.entries]
        return pd.DataFrame(data)
    
    def save_csv(self, path: str = None) -> str:
        """
        Save trade log to CSV file
        
        Args:
            path: Path to save file (uses self.output_path if not provided)
            
        Returns:
            Path to saved file
        """
        path = path or self.output_path
        if not path:
            raise ValueError("No output path specified")
        
        # Ensure directory exists
        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else '.', exist_ok=True)
        
        # Write CSV
        df = self.to_dataframe()
        df.to_csv(path, index=False)
        
        return path
    
    def load_csv(self, path: str):
        """
        Load trade log from CSV file
        
        Args:
            path: Path to CSV file
        """
        df = pd.read_csv(path)
        
        self.entries = []
        self.trade_counter = 0
        self.accum_pnl = 0.0
        self.positions = {}
        
        for _, row in df.iterrows():
            entry = TradeLogEntry(
                id=row['id'],
                timestamp=row['timestamp'],
                symbol=row['symbol'],
                side=row['side'],
                quantity=row['quantity'],
                exec_price=row['exec_price'],
                wap=row['wap'],
                gross_value=row['gross_value'],
                pnl=row['pnl'],
                accum_pnl=row['accum_pnl'],
                sellable_units=row['sellable_units'],
                indicators=row['indicators'],
                remark=row['remark']
            )
            self.entries.append(entry)
            self.trade_counter = max(self.trade_counter, entry.id)
            self.accum_pnl = entry.accum_pnl
            
            # Reconstruct positions
            if entry.symbol not in self.positions:
                self.positions[entry.symbol] = {'quantity': 0.0, 'wap': 0.0}
            self.positions[entry.symbol]['quantity'] = entry.sellable_units
            self.positions[entry.symbol]['wap'] = entry.wap
    
    def get_summary(self) -> Dict:
        """
        Get summary statistics of the trade log
        
        Returns:
            Dictionary with summary statistics
        """
        if not self.entries:
            return {
                'total_trades': 0,
                'total_buys': 0,
                'total_sells': 0,
                'total_pnl': 0.0,
                'total_commission': 0.0,
                'symbols_traded': []
            }
        
        df = self.to_dataframe()
        
        return {
            'total_trades': len(self.entries),
            'total_buys': len(df[df['side'] == 'BUY']),
            'total_sells': len(df[df['side'] == 'SELL']),
            'total_pnl': self.accum_pnl,
            'symbols_traded': list(df['symbol'].unique())
        }
    
    def clear(self):
        """Clear all entries and reset state"""
        self.entries = []
        self.trade_counter = 0
        self.accum_pnl = 0.0
        self.positions = {}


def create_trade_log_entry(
    trade_id: int,
    timestamp: datetime,
    symbol: str,
    side: str,
    quantity: float,
    exec_price: float,
    wap: float,
    pnl: float,
    accum_pnl: float,
    sellable_units: float,
    indicators: Dict = None,
    remark: str = ""
) -> TradeLogEntry:
    """
    Factory function to create a TradeLogEntry
    
    Args:
        trade_id: Unique trade identifier
        timestamp: Execution time
        symbol: Asset symbol
        side: BUY or SELL
        quantity: Number of units traded
        exec_price: Actual execution price
        wap: Weighted Average Price
        pnl: Realized P&L
        accum_pnl: Cumulative realized P&L
        sellable_units: Available units to sell
        indicators: Strategy indicators
        remark: Trade reason
        
    Returns:
        TradeLogEntry object
    """
    return TradeLogEntry(
        id=trade_id,
        timestamp=timestamp.strftime('%Y-%m-%d %H:%M') if isinstance(timestamp, datetime) else str(timestamp),
        symbol=symbol,
        side=side.upper(),
        quantity=round(quantity, 4),
        exec_price=round(exec_price, 6),
        wap=round(wap, 6),
        gross_value=round(quantity * exec_price, 2),
        pnl=round(pnl, 2),
        accum_pnl=round(accum_pnl, 2),
        sellable_units=round(sellable_units, 4),
        indicators=json.dumps(indicators) if indicators else '{}',
        remark=remark
    )


if __name__ == "__main__":
    # Test the trade log
    print("Testing TradeLog...")
    
    log = TradeLog()
    
    # Log some trades
    entry1 = log.log_buy(
        timestamp=datetime(2025, 1, 22, 7, 0),
        symbol="XRP-USD",
        quantity=500.0,
        exec_price=3.1687,
        indicators={"ema": 3.12, "rsi": 29.6, "atr": 0.0207},
        remark="Trend UP + RSI Oversold"
    )
    print(f"Entry 1: {entry1.to_dict()}")
    
    entry2 = log.log_sell(
        timestamp=datetime(2025, 1, 22, 11, 0),
        symbol="XRP-USD",
        quantity=500.0,
        exec_price=3.2119,
        indicators={"ema": 3.12, "rsi": 61.5, "atr": 0.0216},
        remark="Take Profit Target Reached"
    )
    print(f"Entry 2: {entry2.to_dict()}")
    
    # Print summary
    print(f"\nSummary: {log.get_summary()}")
    
    # Save to CSV
    log.save_csv("results/test_trade_log.csv")
    print("\nSaved to results/test_trade_log.csv")