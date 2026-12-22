# CQ Breakout Validation: Spec

Supplied by the repo owner. Wording unchanged; list indentation tidied.

# Role & Objective
You are auditing and validating the **CQ Breakout** strategy repository in a clean, reproducible **Jupyter Notebook**. Your goal is to replace naive/flawed validation assumptions with leakage-aware splits, a modified exit engine, and Monte Carlo Permutation Testing (MCPT) modeled on `neurotrader888/mcpt` and Timothy Masters' methodology.

# Data Source
- Download and use the **Binance Data Vision top 500 crypto universe** for this test (document exact snapshot/ranking criteria, delisting/survivorship handling, and local caching/streaming so memory stays bounded).

# Hard Constraints & What NOT to Do
1. **Do NOT use a single naive train/test split** as the primary validation verdict.
2. **Exit engine override (`backtest/engine.py:290` daily order):**
   - Inspect `backtest/engine.py` first and report any discrepancy between the repo's current code and this spec before running backtests.
   - **Remove/disable** the following exit rules:
     - **Time:** exit after `20` calendar days held.
     - **Partial profit:** starting on calendar day `3`, if in profit, sell half the position and move the stop to breakeven (after which no EMA10 trend exit applies).
     - **EMA10 exit rule once half the position has been sold** (do not exit on EMA10 after partial profit).
   - **Keep and evaluate the remaining daily exit rules in this order:**
     1. **Stop:** `low <= stop`, where initial stop is `entry - 2 * ATR` for breakout trades.
     2. **EMA20 close exit rule**

# Required Validation Pipeline
1. **Leakage-Aware Splits & Tuning**
   - Implement **Purged K-Fold** (drop training rows whose label horizons overlap test windows) and **embargoing** (post-test buffer against serial correlation).
   - Implement **Combinatorial Purged Cross-Validation (CPCV)** over $\binom{N}{k}$ test-block combinations to generate multiple path realizations rather than one walk-forward curve.
   - Run hyperparameter/grid/randomized search **inside** leakage-aware CV with bagging/ensembles to reduce variance.
   - Filter candidates using **PSR** (Probabilistic Sharpe Ratio), **DSR** (Deflated Sharpe Ratio), and **PBO** (Probability of Backtest Overfitting).
2. **Monte Carlo Permutation Tests (MCPT — `neurotrader888/mcpt` style)**
   - Implement OHLC log-return permutation (preserving start/end anchors, intrabar structure, and synchronized cross-asset correlation across the universe; separating gaps from intrabar moves).
   - **In-Sample MCPT (1,000 permutations):** Re-optimize/select inside each permutation to measure data-mining bias and compute the quasi-p-value (target `< 1%` as a diagnostic gate, not a tuning target).
   - **Walk-Forward / Post-Anchor MCPT:** Permute only post-anchor data (e.g., 200 permutations if runtime-bound) and compute the quasi-p-value.
   - Compute objective metrics (including bar-level / mark-to-market profit factor alongside net-of-cost metrics—explicitly state maker/taker fees, funding, and slippage assumptions).
3. **Code Audit & Maker/Checker Report**
   - List every file/function modified or patched in the repo, note any lookahead/leakage bugs found, and state clearly whether the strategy passes or fails each gate.

# Required Jupyter Notebook Outputs (Plots & Tables)
Produce a self-contained `.ipynb` (plus summary metrics table) containing these exact diagnostics:
1. **Equity Curves (Cumulative Log Returns):**
   - In-sample cumulative log-return curve (and CPCV path fan/distribution).
   - Walk-forward / out-of-sample cumulative log-return curve.
2. **Price Path Overlay Plots (Log Close vs. Permuted Log Close):**
   - Single-asset overlay (`Log Close` vs. `Permutation Log Close`).
   - Multi-asset overlay (showing synchronized permutation preserves correlation).
3. **In-Sample Permutation Test Histogram (1,000 permutations):**
   - Distribution of permuted profit factors (or chosen objective) with a vertical line for the real strategy's score and annotated quasi-p-value.
4. **Walk-Forward Permutation Test Histogram:**
   - Distribution of permuted walk-forward scores with a vertical line for the real walk-forward score and annotated quasi-p-value.
5. **Candidate Selection Summary:**
   - Table of PSR, DSR, PBO, net-of-cost profit factor, max drawdown, and final **PASS / REJECT** verdict.
