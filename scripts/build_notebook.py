"""Write, run and save the validation notebook.

`python scripts/build_notebook.py` needs the cached price data and both finished
permutation runs (see the README). It also rewrites results/cq_validation_summary.json.
"""

import json
from pathlib import Path

import nbformat
from nbclient import NotebookClient
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks" / "cq_breakout_validation.ipynb"
SUMMARY = ROOT / "results" / "cq_validation_summary.json"

# The notebook in order. "lead" and @@WAITING@@ are filled in from the summary after the run.
CELLS = [
("lead", ""),

("code", '''
import sys
from pathlib import Path

ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "validation" / "settings.py").exists())
sys.path.insert(0, str(ROOT))

import numpy as np
from IPython.display import HTML, Markdown, display

from validation import plots, random_entry, report, settings
from validation.gates import evaluate_gates, verdict

def show(table):
    display(HTML(table.to_html(index=False, border=0)))
'''),

("text", '''
## Terms used

| Term | Meaning |
|---|---|
| Profit factor (PF) | Sum of the gaining days divided by the sum of the losing days, on daily portfolio log returns. Above 1 makes money. |
| Net / gross | After / before trading costs. |
| Candidate | One setting of the strategy's options. 54 were tried. |
| Ensemble | A weighted mix of the candidates that won the selection. |
| Walk-forward | Choose candidates on the past two years, trade the choice for the next 90 days, repeat. |
| CPCV | Combinatorial purged cross-validation. Cut history into 10 blocks, test every pair of blocks after choosing on the other eight, and join the tests into 9 full-length histories ("paths"). |
| Purged 5-fold | The same idea with 5 blocks tested one at a time. |
| PSR | Probabilistic Sharpe ratio: the probability that the true Sharpe ratio is above zero. |
| DSR | Deflated Sharpe ratio: the same, but the bar is raised to what the best of 54 worthless candidates would reach by luck. |
| PBO | Probability of backtest overfitting: how often the best candidate in one half of history lands in the bottom half of the field in the other half. |
| Permutation p-value | The share of shuffled price histories on which the same selection scores at least as well. Small means the result is hard to get by luck. |
'''),

("text", '''
## Spec vs engine

Checked before any backtest was run. Line numbers refer to the repo before this work (commit `47459ef`).

| Topic | Spec | Code as found |
|---|---|---|
| Exit order | stop, then EMA20 | stop, EMA20 (or EMA10 once scaled), 20-day time, scale-out |
| EMA10 after the partial sale | says it does not apply | it does apply (`risk_manager.py:330`) |
| Switching rules off | required | `scale_out_enabled` exists in config but no code reads it; the other two have no switch |
| Stop level | `entry - 2*ATR` | signal close minus 2 ATR, before entry costs |
| Stop fill | not stated | that day's close, not the stop price |

What was tested: exit when `low <= stop`, with the stop at the signal close minus 2 x ATR(14); otherwise exit when the close is below EMA20. There is no time exit, partial sale or EMA10 exit. As in the engine, a stopped trade is sold at that day's close, which can be well below the stop.
'''),

("text", '''
## Universe

**Source.** Daily bars of Binance spot USDT pairs from Binance Data Vision, 2019-01-01 to 2026-11-30. 2019 only warms up the indicators; results start on 2020-01-01.

**Ranking.** On the first day of each month, coins are ranked by median daily quote volume (in USDT) over the previous 30 days. A coin needs at least $1,000,000 of that volume and 100 earlier bars. The top 500 are kept for the month. Only earlier days are used. A coin that drops out gives no new entries, but an open position runs to its normal exit.

**Why 500 never limits anything.** Binance has never had 500 coins passing these filters at once; the table below shows the largest month of each year. What limits the universe is the $1,000,000 volume floor. That floor was this project's choice, not part of the spec. So "top 500" here means every coin that passes it.

**Left out.** The archive listed 794 USDT pairs on 2026-12-22:

| Group | Pairs |
|---|---|
| Leveraged tokens (UP, DOWN, BULL, BEAR) | 50 |
| Stablecoins and fiat | 26 |
| Wrapped coins and gold | 5 |
| Tokenised stocks | 119 |
| No daily files up to November 2026 | 5 |
| **Eligible coins** | **589** |

Tokenised stocks are recognised by name: the coin's code ends in B and its first data is from 2026. A genuine coin that fits this rule would be left out by mistake.

**Delisted coins are kept** up to their last trading day, so the test is not limited to survivors. A position still open on a coin's last day is sold with 5% slippage.
'''),

("code", '''
panel = report.load_data()
events = report.data_events(panel)
members = panel.member.sum(axis=1)
size = sum(getattr(panel, f).nbytes for f in ("open", "high", "low", "close", "volume", "quote_volume", "member"))

display(Markdown(
    f"The panel holds {len(panel.dates):,} days and {len(panel.names)} price series. "
    f"{report.delisted_count(panel)} tickers stopped trading before the end of the data. "
    f"The largest universe on any day was **{members.max()} coins**."))
show(report.members_per_year(panel))
'''),

("text", '''
**Reused tickers.** If a ticker is silent for 7 days or more, what follows is treated as a new coin. No trade or return crosses the gap. LUNA is the clearest case: the old coin collapsed in May 2022 and a different one took the ticker. Two eligible tickers have no bars in the period, so 589 - 2 + 7 = 594 series.
'''),
("code", 'show(events["splits"])'),

("text", '''
**Redenominations.** Six coins changed their unit (for example 1,000 old coins became 1 new coin) during a halt of 3 to 5 days. Holders kept their value, so earlier prices are rescaled, like a stock split. The rule is mechanical: after a gap of 1 to 6 days, the open is within 1% of 10, 100 or 1,000 times the last close, up or down.

STRAX (7 missing days, new price about 0.1x) and VIDT (8 days, about 0.09x) look like redenominations too, but the 7-day rule treats them as new coins. A position held into either gap is sold with 5% slippage.
'''),
("code", 'show(events["redenominations"])'),

("text", '''
**Filled days.** Missing days inside a coin's life become flat bars with zero volume. The count below is of "carried or no-trade" bars: the 2 KLAY bars are real days without trades, the other 20 are filled.
'''),
("code", '''
show(events["flat_bars"])
display(Markdown(f"All prices and volumes together take {size / 1e6:.0f} MB of memory."))
'''),

("text", '''
**Caching.** `python -m validation.universe` downloads the monthly files once and stores one compressed file per coin in `data/cache/`. Each download is checked against the archive's checksum, and a second run fetches only new or changed files. The backtest loads one table for all coins, and the permutation workers share it instead of copying it, so memory stays bounded.
'''),

("text", '''
## Costs

| Item | Assumption |
|---|---|
| Order type | Every order is a taker order |
| Taker fee | 0.10% per side |
| Maker fee | 0.10% per side, stated but never used |
| Slippage | 0.10% per side; a second run doubles it to 0.20% |
| Slippage when a coin is delisted | 5% |
| Funding | 0, because this is spot with no borrowing |
| Switching candidates | When the chosen mix changes, the full per-side cost (0.20%) is charged on all weight moved. This is an upper bound, because candidates often hold the same coins. |

**Fills.** The main run buys and sells at the close of the bar that gives the signal, like the engine. That is slightly optimistic, so a second run fills at the next day's open. Both must pass.

**Position size.** Long only. Each open position gets 1 / max(number of open positions, 20) of the account, so exposure never exceeds 100%. Changes in that weight are charged too. The small trades that keep a position at its weight while prices move are not (see the end of the Code audit).
'''),

("text", '''
## Equity curves

**The 54 candidates.** Setups: all four, classic breakout + momentum continuation, or classic only. Minimum prior surge: 10%, 20% or 30%. Tight days before the breakout: 5 or 10. Minimum relative volume for classic breakout and pullback: 1.2, 1.5 or 2.0. Exits are never tuned.

**How the mix is chosen.** The training days are split into 5 folds and resampled 20 times in 20-day blocks. In each round the candidate with the best median fold profit factor wins. A candidate's weight is its share of the 20 wins. A candidate with fewer than 30 training trades cannot win.

**How leakage is kept out.** A training trade that overlaps a test block is dropped whole, and so is every trade in the 120 days after it (the embargo). No verdict rests on a single train/test split.

The in-sample curve is chosen and scored on the same days. The grey CPCV paths are chosen on other days than they are scored on. In-sample is normally the flattering view, but here it is not: every CPCV path ends higher. The note under the chart explains why.

Curves are cumulative log returns: -0.69 means half the money is gone, +0.69 means it doubled.
'''),
("code", '''
backtests = report.run_backtests(panel)
from_start, from_anchor = slice(backtests.start, None), slice(backtests.anchor, None)

display(plots.in_sample_equity(
    panel.dates[from_start], backtests.ensemble_net[from_start], backtests.ensemble_gross[from_start],
    backtests.cpcv_paths[:, from_start]))

checks = report.diagnostics_after_result(panel, backtests)
mixes, share = checks["net_pf_by_all_four_share"], checks["all_four_share"]
in_sample, cpcv_median = backtests.rows["net_pf"][["Selected ensemble, in-sample", "CPCV, median of 9 paths"]]
seeds = checks["other_seeds"]
gaps = np.subtract(seeds["cpcv_median_net_pf"], seeds["in_sample_net_pf"])
display(Markdown(
    f"**Why CPCV beats in-sample here.** The in-sample net profit factor is {in_sample:.3f} and the median CPCV "
    f"path has {cpcv_median:.3f}.\\n\\n"
    f"- *A few percent of the money decides the score.* Candidates with all four setups swing about "
    f"{checks['all_four_daily_swing_ratio']:.0f} times as much per day as the others, and they lose. A fixed mix "
    f"with {', '.join(mixes)} in that group (equal weights within each group) scores {', '.join(f'{v:.3f}' for v in mixes.values())}. "
    f"The in-sample choice gave it {share['in_sample']:.1%}, the CPCV choices {share['cpcv_mean']:.1%} on average.\\n"
    f"- *The choice does not aim at this score.* It picks the best median over five folds, not the best profit "
    f"factor over all days, so the in-sample mix need not score best.\\n"
    f"- *Part of the gap is unexplained.* Holding the average CPCV mix all the time gives only "
    f"{checks['net_pf_of_mean_cpcv_weights']:.3f}. The gap of {cpcv_median - in_sample:+.3f} is within the range "
    f"for other random seeds ({gaps.min():+.3f} to {gaps.max():+.3f}); CPCV was ahead in "
    f"{(gaps > 0).sum()} of {len(gaps)}.\\n\\n"
    f"The table repeats both with 100 other seeds, which change only the random draws in the selection: "
    f"`{seeds['seeds']}`. The test itself uses k = 1. These checks were made after the result and are not part of "
    f"any gate."))
show(report.seed_table(backtests, checks))
'''),
("text", '''
The walk-forward curve starts in January 2022. Every 90 days it chooses again using only the two years before.

It has no rule for stopping. It takes the best candidates even if they lost money in those two years, and goes fully to cash only when no candidate has 30 training trades and a score. A trader might have stopped instead. The second table under the chart shows what that would have changed.
'''),
("code", '''
display(plots.walk_forward_equity(
    panel.dates[from_anchor], backtests.walk_net[from_anchor], backtests.walk_gross[from_anchor]))
show(report.setup_weights(backtests))
all_in, refits = report.refits_all_in(backtests, "all four")
display(Markdown(f"In {all_in} of {refits} refits, all the weight went to candidates that use all four setups."))

cash = checks["walk_forward_cash_rules"]
reported, *waiting = cash["results"]
show(report.cash_table(checks))
display(Markdown(
    f"**Would waiting in cash have helped?** Not really. In {cash['refits_with_training_loss']} of {refits} refits the chosen mix "
    f"had lost money in its own training years, and it was traded anyway. With two rules that can go fully to cash, the "
    f"net return is "
    f"{' and '.join(f'{rule["net_return"]:+.1%}' for rule in waiting)} instead of {reported['net_return']:+.1%}. "
    f"The loss is smaller only because less was traded. The trades taken were worse, as the lower profit factor shows.\\n\\n"
    f"Even as reported, much of the account is often in cash, because each position gets at most 1/20 of it: on average "
    f"{checks['walk_forward_mean_exposure']:.0%} was invested. These figures and rules were added after the result and "
    f"are not part of any gate."))
'''),
("text", '''
@@WALK@@
'''),

("text", '''
## Price path overlays

The permutation tests need price histories in which any real pattern is destroyed but the rest looks the same. Each day is split into the overnight gap and the move within the day (high, low and close relative to the open, with that day's volume). The two parts are shuffled separately and the bars are rebuilt.

All coins are shuffled in the same order, so a market-wide crash day stays market-wide. Days are shuffled within each calendar year, because coins start and stop at different times. As a result each coin's price at every year end, and on its last day, is the real one.
'''),
("code", '''
shuffled = report.permuted_panel(panel, "is", 1)
coins = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "LUNAUSDT#1"]

def closes(source):
    return {name: source.close[from_start, source.names.index(name)] for name in coins}

display(plots.price_overlay(panel.dates[from_start], closes(panel)["BTCUSDT"], closes(shuffled)["BTCUSDT"], "BTCUSDT"))
display(plots.price_overlays(panel.dates[from_start], closes(panel), closes(shuffled)))
'''),
("code", '''
display(plots.correlation_matrices(report.return_correlations(panel, coins, backtests.start),
                                   report.return_correlations(shuffled, coins, backtests.start)))
count, average, shift = report.correlation_shift(panel, shuffled, 2023)
display(Markdown(
    f"Across the {count} coins that traded through all of 2023, the average correlation between two coins is "
    f"{average:.3f}. Shuffling changes a pair's correlation by {shift:.4f} on average."))
'''),
("text", '''
@@CORRELATION@@
'''),

("text", '''
## In-sample permutation test

The whole search is repeated on 1,000 shuffled histories: all 54 candidates, the selection, and the score on the same days. If the strategy finds something real, its score on real prices should beat at least 99% of the scores on shuffled prices.
'''),
("code", '''
tests = {mode: report.load_permutation_test(panel, mode) for mode in ("is", "wf")}

# The stored real scores must equal the backtests above
for mode, net in (("is", backtests.ensemble_net), ("wf", backtests.walk_net)):
    assert tests[mode].real["net_pf"] == report.metrics.profit_factor(net)

display(plots.permutation_histogram(
    tests["is"].permuted["net_pf"].to_numpy(), tests["is"].real["net_pf"], tests["is"].p(), "In-sample test"))
show(report.permutation_table(tests["is"]))
show(report.trade_counts(panel, "is"))
rebuilt = report.score_rebuilt(panel, "is")
display(Markdown(
    f"Check of the shuffling code: taking the prices apart and rebuilding them in their real order gives "
    f"{rebuilt:.3f} instead of {tests['is'].real['net_pf']:.3f}, which would mean a p-value of "
    f"{report.mcpt.quasi_p(rebuilt, tests['is'].permuted['net_pf'].to_numpy()):.4f}."))
'''),
("text", '''
@@IS@@
'''),

("text", '''
## Walk-forward permutation test

Prices up to 2022-01-01 stay real and only later days are shuffled. The full walk-forward is then repeated 1,000 times.
'''),
("code", '''
display(plots.permutation_histogram(
    tests["wf"].permuted["net_pf"].to_numpy(), tests["wf"].real["net_pf"], tests["wf"].p(), "Walk-forward test"))
show(report.permutation_table(tests["wf"]))
show(report.trade_counts(panel, "wf"))
rebuilt = report.score_rebuilt(panel, "wf")
after = report.day_after_entry(panel, backtests.anchor)
after_shuffled = np.mean([report.day_after_entry(report.permuted_panel(panel, "wf", i), backtests.anchor)
                          for i in range(1, 11)])
display(Markdown(
    f"Check of the shuffling code: prices rebuilt in their real order give {rebuilt:.3f} instead of "
    f"{tests['wf'].real['net_pf']:.3f}, which would mean a p-value of "
    f"{report.mcpt.quasi_p(rebuilt, tests['wf'].permuted['net_pf'].to_numpy()):.4f}.\\n\\n"
    f"On the day after an entry, with the repo's own settings, a coin does {after:+.2%} against the average "
    f"coin on real prices, and {after_shuffled:+.2%} on shuffled prices (mean of 10 shuffles)."))
'''),
("text", '''
@@WF@@
'''),

("text", '''
## Candidate selection summary

All 54 candidates from 2020-01-01, best DSR first. "Trades" counts entries from that date.
'''),
("code", '''
show(report.candidate_table(backtests))
clear = (report.candidate_table(backtests)["Clears PSR and DSR"] == "yes").sum()
display(Markdown(
    f"**{clear} of {settings.N_TRIALS}** candidates clear both PSR and DSR (at least 0.95 each). "
    f"PBO applies to the whole grid, so there is one value: **{backtests.pbo:.3f}** (at most 0.20 needed)."))
'''),
("text", '''
@@CANDIDATES@@

The next table scores the selection process instead of single candidates. The first three rows cover 2020-01-01 onward, the walk-forward rows 2022-01-01 onward. In the CPCV row each column is its own median over the 9 paths. Gross figures were not computed for the cross-validation rows.
'''),
("code", '''
show(report.summary_table(backtests))
gates = evaluate_gates(report.gate_inputs(backtests, tests))
drawdown = backtests.rows.loc["Walk-forward, close fill", "max_drawdown"]
display(Markdown(
    f"Walk-forward maximum drawdown is {-drawdown:.1%}, against the repo's own limit of "
    f"{settings.MAX_DRAWDOWN_LIMIT:.0%}. This is reported but is not a gate, because the spec sets no threshold. "
    f"\\n\\nFinal verdict: **{verdict(gates)}**"))
'''),

("text", '''
## Code audit

### Files and functions changed in the repo

| File | Function | Change |
|---|---|---|
| `risk/risk_manager.py` | `check_scale_out`, `check_time_based_exit`, `check_ema_exit` | Each reads an on/off switch. Without the switch in the config, the old behaviour stays. |
| `config.json` | `exit` section | `scale_out_enabled`, `time_exit_enabled` and `ema10_exit_after_scale_enabled` set to `false`. This also changes what `main.py` does by default, for breakout **and episodic pivot** trades: both use the same exit code and settings. |
| `strategies/breakout.py` | `detect_classic_breakout` | Tight-day counter repaired |
| `backtest/engine.py` | `_simulate` | Equity curve repaired |
| `backtest/performance.py` | `print_strategy_summary`, `generate_simple_report` | Printed stop and exit rules corrected; the short report now shows the results of the run |
| `README.md`, `docs/strategy-architecture.*`, comments in `config.py` and `risk/risk_manager.py` | | Exit rules described as they now are; Validation section added |
| `requirements-validation.txt`, `.gitignore` | | Exact package versions for this work, notebook kept in git |

New: the `validation/` package (`settings`, `universe`, `panel`, `kernel`, `permute`, `metrics`, `selection`, `mcpt`, `gates`, `random_entry`, `report`, `plots`), `scripts/build_notebook.py` and `tests/`.

### Bugs found

| Where | Problem | Lookahead or leakage? | Status |
|---|---|---|---|
| `strategies/breakout.py:139` | Chained assignment never writes on pandas 3, so the classic breakout never fired | no | Fixed |
| `backtest/engine.py:515-520` | Only unrealised profit was added to cash, so equity fell by the full position cost on every buy | no | Fixed |
| `backtest/engine.py` | A signal is filled at the same close that creates it | mild lookahead | Not changed; the next-open run measures it |
| `strategies/episodic_pivot.py:267` | The daily path enters at the day's high, known only after the close | **yes** | Not fixed; episodic pivot is not part of this test |
| `strategies/sklearn_optimizer.py` | One 70/30 split; the stop setting is ignored; the setup switches control the wrong setups | weak validation | Not fixed; not used here |
| `backtest/performance.py`, `generate_simple_report` | Every full `main.py` run wrote the same made-up equity, return, drawdown and average profit to `reports/backtest_results.txt`, and assumed that 40% of trades won | no | Fixed; no effect on this test |
| `strategies/breakout.py`, `generate_signals` | A coin with fewer than 100 bars in total gives no signals, which uses its future length | **yes** | Not copied; the universe needs 100 earlier bars instead |
| `strategies/breakout.py`, `detect_trend_pullback` | The "within 8%" test compares the close with 92% of the same close, so it is always true | no | Not fixed; tested as it is |
| `strategies/breakout.py` | `consolidation_max_days` and momentum's `rvol_threshold` in the config are never read (momentum uses a fixed 1.0) | no | Not fixed; tested as it is |

Smaller engine faults, seen and not fixed. They do not touch the results here, which come from the new code: positions closed at the end of a backtest leave their exit cost out of the equity curve; the first date appears twice in that curve; trade profit leaves out commission; with scale-out on, the profit of the partial sale is missing from trade statistics; a cost set to 0 falls back to the config value; Sharpe uses 252 days a year although crypto trades 365.

### Does the fast code match the engine?

Yes, on trades. The repo engine is too slow for thousands of runs, so a compiled version does the work. During development both were run on all 591 price series with at least 100 bars, using the default settings: **21,627 trades, with no difference in entry date, exit date or exit reason**. That was a one-off check of trades, not of returns. `tests/validation/test_kernel.py` repeats the comparison on synthetic prices for every setup and several candidates, and checks returns and costs against hand calculations.

### Not simulated

- The engine's 5% random missed fills, its permanent halt after 4 losses in a row, and its 20% drawdown stop.
- The engine's position sizing (1.5% risk per trade, at most 25% of cash per position). This test uses the equal weights described under Costs. The limit of 4 positions in `config.json` is not a difference: the engine never enforces it. It tests each ticker on its own, one position at a time.
- Order book depth. A fixed slippage is assumed, even for small coins.

### Limits of this test

- The strategy's rules have no fitted parameters. Purged K-Fold and CPCV therefore only affect which candidates win, not the signals.
- The 120-day embargo leaves a small residue of leakage in CPCV, because moving averages and open positions have a long memory. The walk-forward has no such problem, as it never trains on later days.
- 54 trials are counted. Any tuning by the repo's author before this is unknown and not counted, so the true DSR is most likely lower.
- Many candidates are near copies: with all four setups, surge and tight days barely matter, and momentum continuation almost never fires. If all candidates perform alike, PBO sits near 0.5 even for a real edge.
- Shuffling removes volatility clustering (calm and wild periods), which these setups rely on. The trade counts under each permutation test show how much that matters.
- Shuffling keeps coins in step only because crypto trades around the clock and its overnight gaps are tiny. On stocks, with real gaps, the same method would change the correlations.
- Coins that list or delist during a year have fewer days to shuffle, so in that year they are not in step with the others.
- The monthly universe is not rebuilt on shuffled prices. The real one is used.

Small choices that are negligible or count against the strategy: an exit and new entry in one coin on the same day pays both sides; with next-open fills and more than 20 positions, some exits are slightly overcharged; a coin delisted on the eve of a refit has its forced exit in the training data. In the download, a duplicate date is dropped without a message, and a day later removed from the archive would stay in the cache.
'''),
("code", '''
drift = checks["price_drift_cost"]
charged = drift["positions_and_candidate_weights"]
display(Markdown(
    f"**One choice favours the strategy.** Positions and candidate weights go back to their targets every day, and the "
    f"trades needed for that after prices move are not charged. For the repo's own settings they would cost at most "
    f"{drift['default_candidate_cost_per_year']:.1%} a year. Charging them, with the same candidates chosen, lowers the "
    f"median CPCV path from {cpcv_median:.3f} to {charged['cpcv_median_net_pf']:.3f} and the walk-forward from "
    f"{backtests.rows.loc['Walk-forward, close fill', 'net_pf']:.3f} to {charged['walk_forward_net_pf']:.3f}. "
    f"No gate result changes. The permutation tests were not repeated with this cost, but they fail by a wide margin. "
    f"This check was added after the result."))
'''),

("text", '''
## Verdict

The gates were fixed before any result existed and were not changed afterwards. One failed gate means REJECT.
'''),
("code", '''
show(report.gate_table(gates))
display(Markdown("In one row: the walk-forward with close fills, and PBO for the whole grid."))
show(report.verdict_table(backtests, gates))
report.write_summary(backtests, tests, checks)
display(Markdown(f"# {verdict(gates)}\\n\\n{gates['passed'].sum()} of {len(gates)} gates passed."))
'''),
("text", '''
@@VERDICT@@
'''),
("code", '''
early, late = (np.array(v) for v in checks["cpcv_path_net_pf"].values())
refits, splits = (np.array(v) for v in checks["eligible_outside_all_four"].values())
others, review = (np.array(checks[key]["cpcv_median_net_pf"]) for key in ("other_seeds", "reviewer_seeds"))
display(Markdown(
    f"**The gate that passed is fragile.** The median CPCV path has a net profit factor of {np.median(early):.3f} in "
    f"the 2020-2021 bull market, but {np.median(late):.3f} from 2022 on, when only {(late > 1).sum()} of {len(late)} "
    f"paths stay above 1.\\n\\n"
    f"CPCV also has an easier job than the walk-forward. It learns from later years, which a trader cannot do. And it "
    f"trains on up to eight of the ten blocks instead of two years, so the classic breakout reaches the 30-trade "
    f"minimum: at least {splits.min()} of the 36 candidates outside \\"all four\\" do in every CPCV split, but none "
    f"does in {(refits == 0).sum()} of {len(refits)} walk-forward refits.\\n\\n"
    f"The pass also depends a little on the random draws in the selection: this gate fails with {(~(others > 1)).sum()} of the "
    f"{len(others)} other seeds in the table under Equity curves, and with {(~(review > 1)).sum()} of another "
    f"{len(review)} that a reviewer tried. These checks were made after the result, are not "
    f"part of any gate, and do not change the verdict."))
'''),
("text", '''
@@NOT@@
'''),

("text", '''
## Follow-up: random-entry test

This test was added after the verdict and cannot change it. It asks about the classic breakout alone: **does entering on the breakout beat entering a similar coin on a random day?**

It keeps the real prices, exits, costs and number of trades, and moves only the entries. That avoids the weak spot of the permutation tests, where shuffling breaks up the quiet days this setup needs. A similar coin is up at least 10% over 63 days, above its EMA20, and about as volatile. Trades that started on the same day are moved together. The rules are the ones in `config.json`, not the best of the 54.

The design was written down and committed before the first run: `docs/superpowers/specs/2026-12-22-random-entry-test.md`. The limit is p < 0.01, as before.
'''),
("code", '''
entries = random_entry.run_all(panel)
main = entries["matched"]
display(Markdown(
    f"{main['trades']} classic breakout trades, started on {main['signal_days']} different days. To pass, the real net "
    f"profit factor had to be above {main['needed']:.2f}. It is {main['real']:.2f}."))
display(plots.permutation_histogram(np.array(main["random"]), main["real"], main["p"], "Random-entry test",
                                    "Net profit factor with random entries", "Random versions"))
show(random_entry.table(entries))
'''),
("text", '''
@@RANDOM@@
'''),
]

# Readings of the results, written after the final run. Figures stay in the computed cells.
READINGS = {
"WALK": """
**Reading.** The strategy loses heavily, and it loses before costs too. Cheaper trading would not rescue it.

Most of the weight goes to candidates that use all four setups. The classic breakout is rare: in many two-year windows it has fewer than 30 trades, so it cannot be chosen.
""",
"CORRELATION": """
**Reading.** Coins that trade all year keep their correlations. SOL and LUNA shift more, because each traded for only part of some years and so has its own shuffled order in those years.
""",
"IS": """
**Reading.** The real score sits in the middle of the shuffled ones, before and after costs. The search finds nothing on real prices that it does not also find on shuffled ones.

**A weak spot of this test.** The setups react to shuffling in opposite ways. The classic breakout needs a run of quiet days, and shuffling breaks such runs up, so it fires far less often. With so few trades, most of its settings cannot be chosen on shuffled prices. The test therefore says a lot about the whole search and little about the classic breakout alone.

**Why the rebuilt score differs.** Rebuilding changes prices only in the 14th digit, but a few exact ties then fall the other way. That can hand one of the 20 selection rounds to another candidate, which moves 5% of the money. The in-sample score is that sensitive, but the in-sample gate fails either way. This says nothing about the other gates.
""",
"WF": """
**Reading.** The real walk-forward did worse than every one of the 1,000 shuffled ones. That is unusual enough to look for a bug, and none was found: the rebuilt prices give nearly the same score, and the cause is visible in the data. After an entry signal, coins tend to fall behind the market the next day. On shuffled prices they hardly do. The setups buy short-term spikes that then fade.

This last check was added after seeing the result, to explain it. It is not part of any gate.
""",
"CANDIDATES": """
**Reading.** The candidates form two groups.

- **All four setups** trade thousands of times and lose almost everything, with a profit factor below 1 even before costs.
- **Classic breakout, with or without momentum,** looks better, with a net profit factor above 1. But that rests on few trades over almost seven years. None reaches a PSR of 0.95 even before counting the 54 tries, and picking this group now would be hindsight.

DSR is strict here, because the wide difference between the two groups raises the bar it sets. PSR has no such effect and fails too.
""",
"VERDICT": """
**What this means.** On Binance spot, with these exits and costs, there is no evidence that CQ Breakout has an edge. Choosing only from past data, and never stopping, lost nearly all the money. Two versions that could go fully to cash, checked after the result, returned @@WAITING@@.

""",
"RANDOM": """
**Reading.** No edge was found. Similar coins bought on random days of the same month did just as well as the breakouts.

**A flaw in this design, checked afterwards.** A month that contains breakouts is usually a month in which prices rose. Random entries made before the breakout profit from that hindsight. The last two rows remove it:

- **Same day:** another similar coin, bought on the day of the breakout, did as well as the breakout coin. The signal does not pick better coins.
- **Within 30 days from the signal:** random entries did worse than the breakouts, but not clearly enough to pass. Breakouts may appear on good days for the whole market.

So if there is anything here, it is the day and not the coin. That is an idea for a new test on new data, not a result: these rows were added after seeing the first one, and five versions were tried.
""",
"NOT": """
**What it does not mean.** The classic breakout alone is not proven worthless. It has too few trades to tell. The follow-up test below finds no edge in it either. A fair test would need new data or more markets, with the rules fixed beforehand.

The gates were not adjusted after seeing these results.
""",
}


def waiting_returns(summary: dict) -> str:
    """Net returns of the walk-forward versions that can go fully to cash."""
    _, *waiting = summary["diagnostics_after_result"]["walk_forward_cash_rules"]["results"]
    return " and ".join(f"{rule['net_return']:+.0%}" for rule in waiting)


def lead(summary: dict) -> str:
    """The opening cell: the verdict first."""
    gates = summary["gates"]
    walk = next(row for row in summary["summary_rows"] if row["name"] == "Walk-forward, close fill")
    result = "lost" if walk["net_return"] < 0 else "made"
    return f"""# CQ Breakout: validation on Binance spot

**{summary['verdict']}**. The strategy passed {sum(gate['passed'] for gate in gates)} of {len(gates)} gates, and it needs all of them.

Choosing settings only from the past and trading them from January 2022 to November 2026, it {result} **{abs(walk['net_return']):.0%}** after costs. This test never stops trading, even after a losing training period. Two versions that could go fully to cash, checked after the result, returned {waiting_returns(summary)}.

This notebook shows the data, the assumptions, every test and the audit of the code. The charts and result tables are computed by the `validation/` package; the tables of terms, spec differences, excluded pairs, cost assumptions and audit findings are typed text. To run it again, see "Validation" in the README."""


def build() -> None:
    cells = []
    for kind, source in CELLS:
        for name, reading in READINGS.items():
            source = source.replace(f"@@{name}@@", reading.strip())
        cells.append(new_code_cell(source.strip()) if kind == "code" else new_markdown_cell(source.strip()))
    for number, cell in enumerate(cells):
        cell["id"] = f"cell-{number:02d}"      # random by default
    notebook = new_notebook(cells=cells, metadata={
        "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
    NOTEBOOK.parent.mkdir(exist_ok=True)
    NotebookClient(notebook, timeout=600, kernel_name="python3", record_timing=False,
                   resources={"metadata": {"path": str(NOTEBOOK.parent)}}).execute()
    summary = json.loads(SUMMARY.read_text(encoding="utf-8"))
    notebook.cells[0].source = lead(summary)
    for cell in notebook.cells:
        cell.source = cell.source.replace("@@WAITING@@", waiting_returns(summary))
    nbformat.validate(notebook)
    nbformat.write(notebook, NOTEBOOK)
    print(f"wrote {NOTEBOOK.relative_to(ROOT)} and {SUMMARY.relative_to(ROOT)}")


if __name__ == "__main__":
    build()
