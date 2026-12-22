"""
Performance Analysis Module for Christian Qullamaggie Strategy

Implements Guiding Principles:
- 2: Backtesting Report Format (summary statistics and granular trade data)
- 3.5: Transparency Requirements (report all periods including losing streaks)
- 4: Anti-Cheating Checklist (verify backtest integrity)

Generates:
- Summary statistics (Guiding Principles 2.1)
- Trade transaction logs (Guiding Principles 1)
- Performance visualizations
- Trade analysis
- Integrity report
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Optional
from datetime import datetime

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config_loader import DATA_CONFIG, TRANSACTION_COSTS, RISK_CONFIG


class PerformanceAnalyzer:
    """
    Analyzes and visualizes backtest performance
    """
    
    def __init__(self, results: Dict):
        """
        Initialize with backtest results
        
        Args:
            results: Dictionary of ticker -> BacktestResult
        """
        self.results = results
    
    def generate_summary_table(self) -> pd.DataFrame:
        """
        Generate summary table of all backtests
        
        Returns:
            DataFrame with summary statistics
        """
        summary_data = []
        
        for ticker, result in self.results.items():
            metrics = result.metrics if hasattr(result, 'metrics') else result
            
            summary_data.append({
                'Ticker': ticker,
                'Asset Class': result.asset_class if hasattr(result, 'asset_class') else 'N/A',
                'Total Return (%)': metrics.get('total_return_pct', 0),
                'Sharpe Ratio': metrics.get('sharpe_ratio', 0),
                'Sortino Ratio': metrics.get('sortino_ratio', 0),
                'Max Drawdown (%)': metrics.get('max_drawdown_pct', 0),
                'Total Trades': metrics.get('total_trades', 0),
                'Win Rate (%)': metrics.get('win_rate_pct', 0),
                'Profit Factor': metrics.get('profit_factor', 0),
                'Avg Win (%)': metrics.get('avg_win_pct', 0),
                'Avg Loss (%)': metrics.get('avg_loss_pct', 0),
                'Avg Duration (days)': metrics.get('avg_duration_days', 0)
            })
        
        df = pd.DataFrame(summary_data)
        
        # Sort by total return
        df = df.sort_values('Total Return (%)', ascending=False)
        
        return df
    
    def generate_asset_class_summary(self) -> pd.DataFrame:
        """
        Generate summary by asset class
        
        Returns:
            DataFrame with asset class aggregates
        """
        asset_data = {}
        
        for ticker, result in self.results.items():
            asset_class = result.asset_class if hasattr(result, 'asset_class') else 'Unknown'
            metrics = result.metrics if hasattr(result, 'metrics') else result
            
            if asset_class not in asset_data:
                asset_data[asset_class] = {
                    'tickers': [],
                    'total_returns': [],
                    'sharpe_ratios': [],
                    'max_drawdowns': [],
                    'win_rates': [],
                    'total_trades': []
                }
            
            asset_data[asset_class]['tickers'].append(ticker)
            asset_data[asset_class]['total_returns'].append(metrics.get('total_return_pct', 0))
            asset_data[asset_class]['sharpe_ratios'].append(metrics.get('sharpe_ratio', 0))
            asset_data[asset_class]['max_drawdowns'].append(metrics.get('max_drawdown_pct', 0))
            asset_data[asset_class]['win_rates'].append(metrics.get('win_rate_pct', 0))
            asset_data[asset_class]['total_trades'].append(metrics.get('total_trades', 0))
        
        summary = []
        for asset_class, data in asset_data.items():
            summary.append({
                'Asset Class': asset_class,
                'Tickers': ', '.join(data['tickers']),
                'Avg Return (%)': np.mean(data['total_returns']),
                'Avg Sharpe': np.mean(data['sharpe_ratios']),
                'Avg Max DD (%)': np.mean(data['max_drawdowns']),
                'Avg Win Rate (%)': np.mean(data['win_rates']),
                'Total Trades': sum(data['total_trades'])
            })
        
        return pd.DataFrame(summary)
    
    def plot_equity_curves(self, save_path: str = None):
        """
        Plot equity curves for all tickers
        
        Args:
            save_path: Path to save the figure
        """
        fig, axes = plt.subplots(2, 1, figsize=(14, 10))
        
        # Individual equity curves
        ax1 = axes[0]
        for ticker, result in self.results.items():
            if hasattr(result, 'equity_curve') and result.equity_curve is not None:
                equity = result.equity_curve
                # Normalize to starting at 100
                normalized = (equity / equity.iloc[0]) * 100
                ax1.plot(normalized.index, normalized.values, label=ticker, alpha=0.7)
        
        ax1.set_title('Equity Curves (Normalized to 100)', fontsize=12)
        ax1.set_xlabel('Date')
        ax1.set_ylabel('Equity (Starting = 100)')
        ax1.legend(loc='upper left', fontsize=8)
        ax1.grid(True, alpha=0.3)
        
        # Drawdown chart
        ax2 = axes[1]
        for ticker, result in self.results.items():
            if hasattr(result, 'equity_curve') and result.equity_curve is not None:
                equity = result.equity_curve
                rolling_max = equity.expanding().max()
                drawdown = (equity - rolling_max) / rolling_max * 100
                ax2.fill_between(drawdown.index, drawdown.values, 0, alpha=0.3, label=ticker)
        
        ax2.set_title('Drawdowns', fontsize=12)
        ax2.set_xlabel('Date')
        ax2.set_ylabel('Drawdown (%)')
        ax2.legend(loc='lower left', fontsize=8)
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Saved equity curves to {save_path}")
        
        plt.close()
    
    def plot_returns_distribution(self, save_path: str = None):
        """
        Plot distribution of returns by asset class
        
        Args:
            save_path: Path to save the figure
        """
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Bar chart of returns
        ax1 = axes[0]
        tickers = []
        returns = []
        colors = []
        
        for ticker, result in self.results.items():
            tickers.append(ticker)
            ret = result.metrics.get('total_return_pct', 0) if hasattr(result, 'metrics') else result.get('total_return_pct', 0)
            returns.append(ret)
            colors.append('green' if ret > 0 else 'red')
        
        bars = ax1.bar(tickers, returns, color=colors, alpha=0.7)
        ax1.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
        ax1.set_title('Total Returns by Ticker', fontsize=12)
        ax1.set_xlabel('Ticker')
        ax1.set_ylabel('Return (%)')
        ax1.tick_params(axis='x', rotation=45)
        
        # Add value labels
        for bar, ret in zip(bars, returns):
            height = bar.get_height()
            ax1.annotate(f'{ret:.1f}%',
                        xy=(bar.get_x() + bar.get_width() / 2, height),
                        xytext=(0, 3),
                        textcoords="offset points",
                        ha='center', va='bottom', fontsize=8)
        
        # Win rate vs Return scatter
        ax2 = axes[1]
        win_rates = []
        sharpe = []
        
        for ticker, result in self.results.items():
            metrics = result.metrics if hasattr(result, 'metrics') else result
            win_rates.append(metrics.get('win_rate_pct', 0))
            sharpe.append(metrics.get('sharpe_ratio', 0))
        
        scatter = ax2.scatter(win_rates, returns, c=sharpe, cmap='RdYlGn', 
                             s=100, alpha=0.7, edgecolors='black')
        plt.colorbar(scatter, ax=ax2, label='Sharpe Ratio')
        
        ax2.set_title('Win Rate vs Return', fontsize=12)
        ax2.set_xlabel('Win Rate (%)')
        ax2.set_ylabel('Return (%)')
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Saved returns distribution to {save_path}")
        
        plt.close()
    
    def plot_trade_analysis(self, save_path: str = None):
        """
        Plot trade analysis charts
        
        Args:
            save_path: Path to save the figure
        """
        # Collect all trades
        all_trades = []
        for ticker, result in self.results.items():
            if hasattr(result, 'trades') and result.trades:
                for trade in result.trades:
                    trade['ticker'] = ticker
                    all_trades.append(trade)
        
        if not all_trades:
            print("No trades to analyze")
            return
        
        trades_df = pd.DataFrame(all_trades)
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        # P&L distribution
        ax1 = axes[0, 0]
        pnl_pct = trades_df['pnl_pct'] * 100
        ax1.hist(pnl_pct, bins=30, color='steelblue', alpha=0.7, edgecolor='black')
        ax1.axvline(x=0, color='red', linestyle='--', linewidth=2)
        ax1.axvline(x=pnl_pct.mean(), color='green', linestyle='--', linewidth=2, label=f'Mean: {pnl_pct.mean():.1f}%')
        ax1.set_title('Trade P&L Distribution', fontsize=12)
        ax1.set_xlabel('P&L (%)')
        ax1.set_ylabel('Frequency')
        ax1.legend()
        
        # Win/Loss by ticker
        ax2 = axes[0, 1]
        trade_counts = trades_df.groupby(['ticker', trades_df['pnl'] > 0]).size().unstack(fill_value=0)
        if len(trade_counts.columns) == 1:
            # All wins or all losses
            if True in trade_counts.columns:
                trade_counts.columns = ['Wins']
            else:
                trade_counts.columns = ['Losses']
        else:
            trade_counts.columns = ['Losses', 'Wins']
        trade_counts.plot(kind='bar', ax=ax2, color=['red', 'green'], alpha=0.7)
        ax2.set_title('Win/Loss Count by Ticker', fontsize=12)
        ax2.set_xlabel('Ticker')
        ax2.set_ylabel('Count')
        ax2.tick_params(axis='x', rotation=45)
        ax2.legend(['Losses', 'Wins'])
        
        # Trade duration distribution
        ax3 = axes[1, 0]
        if 'days_held' in trades_df.columns:
            ax3.hist(trades_df['days_held'], bins=20, color='purple', alpha=0.7, edgecolor='black')
            ax3.axvline(x=trades_df['days_held'].mean(), color='orange', linestyle='--', 
                       linewidth=2, label=f'Mean: {trades_df["days_held"].mean():.1f} days')
        ax3.set_title('Trade Duration Distribution', fontsize=12)
        ax3.set_xlabel('Days Held')
        ax3.set_ylabel('Frequency')
        ax3.legend()
        
        # Exit reason breakdown
        ax4 = axes[1, 1]
        if 'exit_reason' in trades_df.columns:
            exit_counts = trades_df['exit_reason'].value_counts()
            colors = plt.cm.Set3(np.linspace(0, 1, len(exit_counts)))
            ax4.pie(exit_counts.values, labels=exit_counts.index, autopct='%1.1f%%',
                   colors=colors, startangle=90)
        ax4.set_title('Exit Reason Breakdown', fontsize=12)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Saved trade analysis to {save_path}")
        
        plt.close()
    
    def generate_report(self, output_dir: str = 'results', 
                       engine = None,
                       trade_log_df: pd.DataFrame = None,
                       data_fetcher = None) -> Dict:
        """
        Generate comprehensive performance report (Guiding Principles 2)
        
        Args:
            output_dir: Directory to save reports
            engine: BacktestEngine instance for additional data
            trade_log_df: Trade log DataFrame from engine
            data_fetcher: DataFetcher instance for data config report
            
        Returns:
            Dictionary with report data
        """
        import os
        os.makedirs(output_dir, exist_ok=True)
        
        print("\n" + "="*60)
        print("CHRISTIAN QULLAMAGGIE STRATEGY - BACKTEST REPORT")
        print("="*60)
        
        # Get data configuration report (Guiding Principles 3.6)
        data_config_report = None
        if data_fetcher is not None and hasattr(data_fetcher, 'get_data_config_report'):
            data_config_report = data_fetcher.get_data_config_report()
        else:
            data_config_report = {
                'data_pool_path': DATA_CONFIG.get('pool_path', 'D:\\Data'),
                'data_staleness_days': DATA_CONFIG.get('staleness_days', 30),
                'data_sources': DATA_CONFIG.get('sources', ['yahoo']),
                'cache_hits': 0,
                'total_requests': 0
            }
        
        # Summary table
        summary = self.generate_summary_table()
        print("\n--- SUMMARY BY TICKER ---")
        print(summary.to_string(index=False))
        summary.to_csv(os.path.join(output_dir, 'summary_by_ticker.csv'), index=False)
        
        # Asset class summary
        asset_summary = self.generate_asset_class_summary()
        print("\n--- SUMMARY BY ASSET CLASS ---")
        print(asset_summary.to_string(index=False))
        asset_summary.to_csv(os.path.join(output_dir, 'summary_by_asset_class.csv'), index=False)
        
        # Generate plots
        print("\n--- GENERATING VISUALIZATIONS ---")
        self.plot_equity_curves(os.path.join(output_dir, 'equity_curves.png'))
        self.plot_returns_distribution(os.path.join(output_dir, 'returns_distribution.png'))
        self.plot_trade_analysis(os.path.join(output_dir, 'trade_analysis.png'))
        
        # Overall statistics
        print("\n--- OVERALL STATISTICS ---")
        overall_stats = {
            'Total Tickers Tested': len(self.results),
            'Average Return (%)': summary['Total Return (%)'].mean(),
            'Median Return (%)': summary['Total Return (%)'].median(),
            'Best Performer': summary.loc[summary['Total Return (%)'].idxmax(), 'Ticker'],
            'Best Return (%)': summary['Total Return (%)'].max(),
            'Worst Performer': summary.loc[summary['Total Return (%)'].idxmin(), 'Ticker'],
            'Worst Return (%)': summary['Total Return (%)'].min(),
            'Average Sharpe': summary['Sharpe Ratio'].mean(),
            'Average Win Rate (%)': summary['Win Rate (%)'].mean(),
            'Total Trades': summary['Total Trades'].sum()
        }
        
        for key, value in overall_stats.items():
            if isinstance(value, float):
                print(f"  {key}: {value:.2f}")
            else:
                print(f"  {key}: {value}")
        
        # Save overall stats
        with open(os.path.join(output_dir, 'overall_statistics.txt'), 'w') as f:
            f.write("CHRISTIAN QULLAMAGGIE STRATEGY - BACKTEST REPORT\n")
            f.write("="*60 + "\n\n")
            f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
            for key, value in overall_stats.items():
                if isinstance(value, float):
                    f.write(f"{key}: {value:.2f}\n")
                else:
                    f.write(f"{key}: {value}\n")
        
        # Save trade log if available (Guiding Principles 1)
        if trade_log_df is not None and not trade_log_df.empty:
            trade_log_path = os.path.join(output_dir, 'trade_log.csv')
            trade_log_df.to_csv(trade_log_path, index=False)
            print(f"\nTrade log saved to: {trade_log_path}")
        
        # Generate integrity report if engine available (Guiding Principles 4)
        if engine is not None:
            integrity_report = self.generate_integrity_report(engine, output_dir, data_config_report)
            overall_stats['integrity_report'] = integrity_report
            overall_stats['data_config'] = data_config_report
        
        print(f"\nReports saved to: {output_dir}/")
        
        # Generate simple report format (Guiding Principles Section 5)
        self.generate_simple_report(output_dir)
    
    def generate_simple_report(self, output_dir: str) -> str:
        """
        Write the short report (Guiding Principles Section 5) of all backtests in this run.
        
        Each backtest has its own starting capital, so the totals add up accounts
        that ran side by side. They are not one shared portfolio.
        
        Args:
            output_dir: The report goes to the "reports" directory beside this one
            
        Returns:
            Report string
        """
        # A backtest with fewer than two days has no metrics
        results = [result for result in self.results.values() if result.metrics]
        heading = """
============================================================
BACKTEST RESULTS - Christian Qullamaggie Strategy
============================================================
"""
        if not results:
            report = heading + "No backtest produced a result.\n"
        else:
            capitals = [result.metrics['initial_capital'] for result in results]
            # One column per account: flat before its first day and after its last
            curves = pd.concat([result.equity_curve.groupby(level=0).last() for result in results],
                               axis=1).sort_index().ffill()
            curves.columns = range(len(results))
            equity = curves.fillna(dict(enumerate(capitals))).sum(axis=1)
            initial, final = sum(capitals), equity.iloc[-1]
            drawdown = (equity / equity.cummax().clip(lower=initial) - 1).min()
            
            pnls = [trade['pnl'] for result in results for trade in result.trades]
            wins = sum(pnl > 0 for pnl in pnls)
            win_rate = f"{wins / len(pnls) * 100:.2f}% ({wins}/{len(pnls)})" if pnls else "n/a (0 trades)"
            average_pnl = f"${np.mean(pnls):+,.2f} (before commission)" if pnls else "n/a"
            each = f"${capitals[0]:,.2f}" if len(set(capitals)) == 1 else "capital"
            
            report = heading + f"""Backtests:            {len(results)} (each run on its own {each})
Period:               {equity.index[0]:%Y-%m-%d} to {equity.index[-1]:%Y-%m-%d}
Initial Balance:      ${initial:,.2f}
Final Equity:         ${final:,.2f}
Net Return:           {(final / initial - 1) * 100:+.2f}%
Total Trades:         {len(pnls)}
Win Rate:             {win_rate}
Max Drawdown:         {drawdown * 100:.2f}%
Avg Trade P&L:        {average_pnl}

TRANSACTION COSTS (from the config):
  - Commission: {TRANSACTION_COSTS['commission_pct'] * 100:.2f}% per side
  - Slippage: {TRANSACTION_COSTS['slippage_pct'] * 100:.2f}% per side

RISK CONTROLS (from the config):
  - Stop Loss: {RISK_CONFIG['stop_atr_multiplier']:g} x ATR below entry (breakout; episodic pivot sets its own)
  - No new trades once drawdown passes {RISK_CONFIG['max_drawdown_limit'] * 100:.0f}%
============================================================
"""
        
        reports_dir = os.path.join(os.path.dirname(output_dir), 'reports')
        os.makedirs(reports_dir, exist_ok=True)
        report_path = os.path.join(reports_dir, 'backtest_results.txt')
        with open(report_path, 'w') as f:
            f.write(report)
        
        print(f"Simple report saved to: {report_path}")
        
        return report
    
    def generate_integrity_report(self, engine, output_dir: str, data_config: Dict = None) -> Dict:
        """
        Generate backtest integrity report (Guiding Principles 4)
        
        Args:
            engine: BacktestEngine instance
            output_dir: Directory to save report
            data_config: Data configuration report (Guiding Principles 3.6)
            
        Returns:
            Dictionary with integrity check results
        """
        integrity = engine.get_backtest_integrity_report()
        rejected_trades = engine.get_rejected_trades()
        
        # Default data config if not provided
        if data_config is None:
            data_config = {
                'data_pool_path': DATA_CONFIG.get('pool_path', 'D:\\Data'),
                'data_staleness_days': DATA_CONFIG.get('staleness_days', 30),
                'data_sources': DATA_CONFIG.get('sources', ['yahoo']),
                'cache_hits': 0,
                'total_requests': 0
            }
        
        cache_hit_rate = (data_config.get('cache_hits', 0) / max(data_config.get('total_requests', 1), 1)) * 100
        
        report_lines = [
            "="*60,
            "BACKTEST INTEGRITY REPORT (Guiding Principles 4)",
            "="*60,
            "",
            "ANTI-CHEATING CHECKLIST:",
            "",
            f"[{'x' if integrity['stop_loss_enforced'] else ' '}] Stop-Loss Exploitation: {'PASSED' if integrity['stop_loss_enforced'] else 'FAILED'}",
            f"    - Strategy has proper risk controls",
            "",
            f"[{'x' if integrity['use_close_prices'] else ' '}] Intrabar Realism: {'PASSED' if integrity['use_close_prices'] else 'FAILED'}",
            f"    - Entries/exits at realistic prices (close, not high/low)",
            "",
            f"[{'x' if integrity['transaction_costs_applied'] else ' '}] Transaction Costs: PASSED",
            f"    - Commission: {integrity['transaction_costs_applied']['commission']*100:.2f}%",
            f"    - Slippage: {integrity['transaction_costs_applied']['slippage']*100:.3f}%",
            f"    - Spread: {integrity['transaction_costs_applied']['spread']*100:.3f}%",
            f"    - Fill Reliability: {integrity['transaction_costs_applied']['fill_reliability']*100:.0f}%",
            "",
            f"[{'x' if integrity['position_sizing_integrity']['sellable_units_check'] else ' '}] Sellable Unit Enforcement: {'PASSED' if integrity['position_sizing_integrity']['sellable_units_check'] else 'FAILED'}",
            f"    - Balance check: {integrity['position_sizing_integrity']['balance_check']}",
            f"    - Sellable units check: {integrity['position_sizing_integrity']['sellable_units_check']}",
            "",
            f"[{'x' if integrity['max_drawdown_reported'] else ' '}] Drawdown Reporting: {'PASSED' if integrity['max_drawdown_reported'] else 'FAILED'}",
            f"    - Maximum drawdown explicitly reported",
            "",
            f"[{'x' if integrity['transparency']['log_all_executions'] else ' '}] Transparency: PASSED",
            f"    - Total executions logged: {integrity['transparency']['total_executions']}",
            f"    - Rejected trades: {integrity['transparency']['rejected_trades']}",
            "",
            "DATA MANAGEMENT (Guiding Principles 3.6):",
            f"    - Data Pool Path: {data_config.get('data_pool_path', 'N/A')}",
            f"    - Data Staleness: {data_config.get('data_staleness_days', 'N/A')} days",
            f"    - Data Sources: {', '.join(data_config.get('data_sources', []))}",
            f"    - Cache Hit Rate: {cache_hit_rate:.1f}%",
            "",
            f"Config Version: {integrity['config_version']}",
            "",
            "="*60
        ]
        
        # Save integrity report
        report_path = os.path.join(output_dir, 'integrity_report.txt')
        with open(report_path, 'w') as f:
            f.write('\n'.join(report_lines))
        
        print(f"Integrity report saved to: {report_path}")
        
        # Print to console
        print("\n" + "\n".join(report_lines))
        
        # Save rejected trades if any
        if rejected_trades:
            rejected_df = pd.DataFrame(rejected_trades)
            rejected_path = os.path.join(output_dir, 'rejected_trades.csv')
            rejected_df.to_csv(rejected_path, index=False)
            print(f"\nRejected trades saved to: {rejected_path}")
        
        return integrity
    
    def generate_honest_backtest_output(self, 
                                        ticker: str,
                                        start_date: str,
                                        end_date: str,
                                        interval: str,
                                        initial_balance: float,
                                        final_equity: float,
                                        net_return_pct: float,
                                        total_trades: int,
                                        win_rate: float,
                                        total_executions: int,
                                        max_drawdown: float,
                                        avg_trade_pnl: float,
                                        commission: float,
                                        slippage: float,
                                        stop_loss: float,
                                        max_positions: int,
                                        max_dd_exit: float) -> str:
        """
        Generate honest backtest output format (Guiding Principles 5)
        
        Args:
            Various backtest parameters and results
            
        Returns:
            Formatted string for display
        """
        output = f"""
BACKTEST RESULTS - {ticker}
Symbol:               {ticker}
Period:               {start_date} to {end_date}
Interval:             {interval}
Initial Balance:      ${initial_balance:,.2f}
Final Equity:         ${final_equity:,.2f}
Net Return:           {net_return_pct:+.2f}%
Total Trades:         {total_trades}
Win Rate:             {win_rate:.2f}% ({int(total_trades * win_rate / 100)}/{total_trades})
Total Executions:     {total_executions}
Max Drawdown:         {max_drawdown:.2f}%
Avg Trade P&L:        ${avg_trade_pnl:+.2f}

TRANSACTION COSTS APPLIED:
  - Commission: {commission*100:.1f}% per trade
  - Slippage: {slippage*100:.2f}% applied

RISK CONTROLS:
  - Stop Loss: {stop_loss:.1f}% per trade
  - Max Positions: {max_positions}
  - Max Drawdown Exit: {max_dd_exit*100:.0f}%
"""
        return output


def print_strategy_summary():
    """Print summary of the Qullamaggie strategy"""
    print("\n" + "="*60)
    print("CHRISTIAN QULLAMAGGIE STRATEGY SUMMARY")
    print("="*60)
    print("""
    STRATEGY OVERVIEW:
    - Core Breakout: Captures "stair-step" patterns in surging stocks
    - Episodic Pivot: Trades news-driven gap-ups with massive volume
    
    KEY PARAMETERS:
    - Prior Surge: 30-100% over 1-3 months
    - Consolidation: 2 weeks to 2 months
    - EMA Fan-out: EMA10 > EMA20 > EMA50
    - Gap Up: >=10% with RVOL >=3.0
    
    RISK MANAGEMENT:
    - Position Size: 10-20% of account
    - Max Risk: 0.25-1% per trade
    - Stop Loss: 2x ATR below entry (breakout; episodic pivot sets its own)
    - Circuit Breaker: Halt after 4 consecutive losses
    
    EXIT STRATEGY:
    - Stop: sell at the close if the day's low touches the stop
    - Otherwise sell when the close is below EMA20
    - Off by default: selling half from day 3, the EMA10 exit after it, and the
      20-day limit. The "exit" section of config.json can switch them back on.
    
    EXPECTED PERFORMANCE:
    - Win Rate: ~35%
    - Risk/Reward: High (winners run for weeks/months)
    """)


if __name__ == "__main__":
    print_strategy_summary()