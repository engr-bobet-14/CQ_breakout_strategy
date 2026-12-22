# CQ Breakout Validation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Decide PASS or REJECT for the CQ Breakout strategy on Binance spot crypto, using leakage-aware cross-validation and permutation tests, delivered as an executed notebook.

**Architecture:** The repo engine gets switches for the disabled exits and stays the reference. A compiled kernel in a new `validation/` package reproduces its trades and is fast enough for 1,000 re-optimised permutations. The notebook calls the package, shows every required output, and ends in a gate table.

**Tech Stack:** Python 3.13, pandas 3, numpy, numba, scipy, pyarrow, matplotlib, nbformat/nbclient, pytest.

**Spec:** `docs/superpowers/specs/2026-12-22-cq-breakout-validation-spec.md`

## Findings that shaped the plan

Checked on 2026-12-22 against the repo and the live archive.

**Spec vs current engine** (reproduce this table in the notebook before any backtest):

| Topic | Spec | Current code |
|---|---|---|
| Exit order | stop, then EMA20 | stop, EMA20 (or EMA10 once scaled), 20-day time, scale-out |
| EMA10 after the partial sale | says it does not apply | it does apply (`risk_manager.py:330`) |
| Switching rules off | required | `scale_out_enabled` exists in config but no code reads it; the other two have no switch |
| Stop level | `entry - 2*ATR` | signal close minus 2 ATR, before entry costs |
| Stop fill | not stated | that day's close, not the stop price |

**Bugs found:**
- `strategies/breakout.py:139` uses chained assignment, so classic breakout never fires on pandas 3.
- `backtest/engine.py:515-520` adds only unrealised profit to cash, so equity drops by the full position cost on every buy.
- Signals fill at the same close that creates them.
- The episodic pivot daily path enters at the day's high, known only after the close. EP is out of scope.
- `sklearn_optimizer.py` uses one 70/30 split, ignores its stop setting, and maps its setup switches to the wrong setups. It is not used here.

**Binance data:**
- 789 USDT spot pairs have daily files. Removing leveraged tokens, pegged/fiat, wrapped/gold and tokenised stocks leaves about **589 coins ever listed, never more than about 430 active in one month**. A cap of 500 therefore never binds at any point in time.
- About a third of those coins have stopped trading, and their files remain, so delisted coins can be included.
- Tickers get reused: `LUNAUSDT` holds old LUNA to 2022-05-13 and a different coin from 2022-05-31.
- Timestamps change from milliseconds to microseconds in 2025-01.
- `data.binance.vision` is blocked here. The same bucket is reachable at `https://s3-ap-northeast-1.amazonaws.com/data.binance.vision`.

**Compute:** 4 cores, 15 GB RAM. A prototype kernel took 0.18 s per candidate on 500 coins x 2,200 bars. That suggests roughly 30-40 minutes for each 1,000-permutation test, so the walk-forward test also gets 1,000.

## Global Constraints

- No single train/test split may be the primary verdict.
- Exits, in order: `low <= stop` with stop = signal close - 2 x ATR(14), then close < EMA20. No time, partial-profit or EMA10 exit. These are fixed, never tuned.
- **Data:** Binance spot USDT pairs, daily bars, 2019-01-01 to 2026-11-30. Evaluation starts 2020-01-01; earlier bars are warm-up.
- **Universe:** on the first day of each month, rank eligible coins by median daily quote volume over the previous 30 days. Keep up to 500 with volume >= $1,000,000 and >= 100 bars of history. Use only data before that day.
- **Portfolio:** long only. Each open position gets weight `1 / max(open positions, 20)`, so gross exposure never exceeds 100%.
- **Costs per side:** taker 0.10% (all orders are taker; maker 0.10% is stated but unused) + slippage 0.10%. Funding is 0 because this is spot. A delisting exit pays 5% slippage. Also report slippage doubled.
- **Fills:** primary is the signal bar's close, matching the engine. Next-day open is also run and is part of the cost gate.
- **Grid (54 candidates):** setups {all four, classic + momentum, classic only} x surge minimum {0.10, 0.20, 0.30} x consolidation days {5, 10} x classic/pullback RVOL {1.2, 1.5, 2.0}. Everything else stays at `config.json` values.
- **Objective:** profit factor of net daily portfolio log returns. Report the gross version beside it.
- **Randomness:** permutation `i` uses `np.random.default_rng([20261222, i])`.
- **Not simulated:** the engine's 5% random missed fills and permanent 4-loss halt. The notebook must say so.
- Raw data and result caches live in `data/cache/` (already git-ignored).
- No command may block for over 10 minutes; longer runs go in the background with checkpoints.

**Gates, frozen in Task 2 before any result exists.** PASS needs all of them:

| Gate | Threshold |
|---|---|
| PSR (benchmark Sharpe 0) | >= 0.95 |
| DSR (54 trials) | >= 0.95 |
| PBO | <= 0.20 |
| In-sample MCPT p | < 0.01 |
| Walk-forward MCPT p | < 0.01 |
| Median CPCV path net profit factor | > 1.0 |
| Walk-forward net profit factor | > 1.0 with both fill modes |

Max drawdown is reported beside the repo's 20% limit but is not a gate, because the spec sets no threshold.

## Review Focus

1. A ticker reused for a different coin must never produce a trade or return across the gap. (Task 3)
2. Coins that list or delist mid-year must keep their own dates and end price when permuted. (Task 5)
3. If no candidate has 30 trades in a training window, the strategy holds cash; it must not crash or pick at random. (Task 7)
4. A profit factor with no losing days must not become an infinite score that wins selection. (Task 6)
5. A killed and resumed permutation run must give the same p-value as an uninterrupted one. (Task 8)

## File Structure

| File | Responsibility |
|---|---|
| `risk/risk_manager.py`, `backtest/engine.py`, `strategies/breakout.py`, `config.json` | Exit switches and two bug fixes |
| `validation/settings.py` | Frozen constants, grid, gates |
| `validation/universe.py` | Archive listing, exclusions, cached download |
| `validation/panel.py` | Aligned arrays, ticker segments, monthly membership |
| `validation/kernel.py` | Compiled signals, exits, portfolio returns |
| `validation/permute.py` | Synchronised OHLCV permutation |
| `validation/metrics.py` | Profit factor, drawdown, PSR, DSR, PBO |
| `validation/selection.py` | Purging, embargo, bagged selection, K-fold, CPCV, walk-forward |
| `validation/mcpt.py` | Parallel, resumable permutation runs |
| `validation/plots.py` | The required figures |
| `scripts/build_notebook.py` | Generates and executes the notebook |
| `notebooks/cq_breakout_validation.ipynb` | Deliverable, committed with outputs |

---

### Task 1: Exit switches and engine fixes

**Files:**
- Modify: `config.json` (`exit`), `risk/risk_manager.py:250-340`, `backtest/engine.py:515-520`, `strategies/breakout.py:128-140`
- Create: `requirements-validation.txt` (`-r requirements.txt`, numba, pyarrow, nbformat, nbclient, ipykernel, pytest)
- Test: `tests/conftest.py`, `tests/test_engine_exits.py`

**Interfaces:**
- Produces: config keys `exit.scale_out_enabled`, `exit.time_exit_enabled`, `exit.ema10_exit_after_scale_enabled`, all `false` in `config.json` and defaulting to `True` when absent. Fixture `synth(seed, n=540) -> DataFrame` with lowercase OHLCV columns, a daily index from 2024-01-01, and volatility that cycles so all four setups fire.

- [ ] **Step 1: Write the failing tests**

```python
D = pd.Timestamp
def make(**flags):
    rm = RiskManager(100_000, exit_config={**EXIT_CONFIG, **flags})
    return rm, rm.open_trade("X", "breakout", D("2024-01-01"), 100.0, 10, 90.0, 5.0)

def test_time_exit_switch():
    rm, t = make(time_exit_enabled=False)
    assert rm.check_time_based_exit(t, D("2024-03-01")) == (False, "")
    rm, t = make(time_exit_enabled=True)
    assert rm.check_time_based_exit(t, D("2024-01-21"))[0]

def test_scale_out_switch():
    rm, t = make(scale_out_enabled=False)
    assert rm.check_scale_out(t, D("2024-01-10"), 150.0) == (False, 0)
    rm, t = make(scale_out_enabled=True)
    assert rm.check_scale_out(t, D("2024-01-10"), 150.0) == (True, 5)

def test_ema10_switch_keeps_ema20():
    rm, t = make(ema10_exit_after_scale_enabled=False)
    t.scaled_out = True
    assert rm.check_ema_exit(t, 100, 101, 99) == (False, "")
    assert rm.check_ema_exit(t, 98, 101, 99) == (True, "ema_20_exit")

def test_repo_config_disables_all_three():
    assert not any(EXIT_CONFIG[k] for k in
        ("scale_out_enabled", "time_exit_enabled", "ema10_exit_after_scale_enabled"))

def test_classic_breakout_fires(synth):
    kinds = {s.signal_type for i in range(20)
             for s in EnhancedBreakoutStrategy().generate_signals(synth(i), "X")}
    assert "breakout" in kinds

def test_equity_does_not_drop_by_position_cost(synth):
    eq = BacktestEngine(100_000, fill_reliability=1.0).run_backtest(
        "X", synth(0), "crypto", "breakout").equity_curve
    assert eq.pct_change().min() > -0.10   # a 25% position used to show as about -25%
```

- [ ] **Step 2: Run** `pytest tests/test_engine_exits.py -v`. Expected: switch, config, breakout and equity tests FAIL.
- [ ] **Step 3: Implement.** Each `check_*` method reads its switch with `.get(key, True)`. The consolidation count becomes a Python list assigned to the column once. Equity becomes cash plus `close * shares_remaining` for open positions.
- [ ] **Step 4: Run** the same command. Expected: all PASS.
- [ ] **Step 5: Commit** `fix: add exit switches, repair breakout counter and equity curve`

### Task 2: Frozen settings and universe download

**Files:**
- Create: `validation/__init__.py`, `validation/settings.py`, `validation/universe.py`
- Test: `tests/validation/test_universe.py`

**Interfaces:**
- Produces: `settings` constants for every value in Global Constraints, including `GRID: list[Candidate]` and `GATES: dict[str, float]`. `Candidate` is a frozen dataclass `(setups: frozenset[str], surge_min: float, consol_days: int, rvol: float)`.
- Produces: `list_symbols() -> dict[str, list[ArchiveFile]]` where `ArchiveFile` is `(key, month, etag)`; `classify(symbol, first_month) -> str` returning `eligible`, `leveraged`, `pegged`, `wrapped` or `tokenised_stock`; `parse_klines(raw: bytes) -> DataFrame` with UTC dates and `open, high, low, close, volume, quote_volume`; `download(symbols, workers=48) -> Path`, one parquet per symbol in `data/cache/binance/1d/` plus `manifest.json`.

- [ ] **Step 1: Write the failing tests**

```python
@pytest.mark.parametrize("sym,first,want", [
    ("BTCUSDT", "2017-08", "eligible"), ("BNBUSDT", "2017-11", "eligible"),
    ("ARBUSDT", "2023-03", "eligible"), ("JUPUSDT", "2024-01", "eligible"),
    ("SYRUPUSDT", "2025-05", "eligible"), ("BTCUPUSDT", "2020-05", "leveraged"),
    ("USDCUSDT", "2018-12", "pegged"), ("KGSTUSDT", "2025-12", "pegged"),
    ("WBTCUSDT", "2023-01", "wrapped"), ("PAXGUSDT", "2020-08", "wrapped"),
    ("AAPLBUSDT", "2026-01", "tokenised_stock")])
def test_classify(sym, first, want):
    assert classify(sym, first) == want

def test_parse_handles_ms_and_us():
    ms = b"1733011200000,1,2,0.5,1.5,10,1733097599999,15,3,4,5,0\n"
    us = b"1735689600000000,1,2,0.5,1.5,10,1735775999999999,15,3,4,5,0\n"
    assert parse_klines(ms).index[0] == pd.Timestamp("2024-12-01", tz="UTC")
    assert parse_klines(us).index[0] == pd.Timestamp("2025-01-01", tz="UTC")

def test_grid_and_gates():
    assert len(settings.GRID) == len(set(settings.GRID)) == 54
    assert settings.GATES == {"psr": .95, "dsr": .95, "pbo": .20, "is_mcpt_p": .01,
                              "wf_mcpt_p": .01, "cpcv_median_pf": 1.0, "wf_net_pf": 1.0}
```

- [ ] **Step 2: Run** `pytest tests/validation/test_universe.py -v`. Expected: FAIL, module missing.
- [ ] **Step 3: Implement.** Leveraged = suffix UP/DOWN/BULL/BEAR except JUP and SYRUP. Tokenised stock = base ends in `B` and first month >= 2026-01. Pegged and wrapped are explicit sets: `AEUR AUD BFUSD BKRW BUSD DAI EUR EURI FDUSD GBP KGST PAX RLUSD RWUSD SUSD TUSD U USD1 USDC USDE USDP USDS USDSB USDSOLD UST USTC XUSD` and `WBTC WBETH BNSOL PAXG XAUT`. Check each zip's MD5 against its S3 ETag, hold one symbol per worker in memory, keep only the parquet, and skip files already in the manifest.
- [ ] **Step 4: Run** the tests. Expected: PASS.
- [ ] **Step 5: Download** in the background with `python -m validation.universe`. Expected: about 589 eligible symbols, about 26,900 monthly files, 0 checksum failures. Review the printed exclusion list by eye.
- [ ] **Step 6: Commit** `feat: freeze validation settings and add Binance archive loader`

### Task 3: Panel, ticker segments and membership

**Files:**
- Create: `validation/panel.py`
- Test: `tests/validation/test_panel.py`

**Interfaces:**
- Produces: `Panel(dates, names, open, high, low, close, volume, quote_volume, member)`, a frozen dataclass of T x N float64 arrays with NaN outside each coin's life; `member` is bool. `build_panel(frames: dict[str, DataFrame], start, end) -> Panel`; `load_panel() -> Panel`; `qa_report(panel) -> DataFrame`.

- [ ] **Step 1: Write the failing tests** (`frame(start, n, qv=5e6)` is a local helper for a flat OHLCV frame)

```python
def test_reused_ticker_splits_into_two_columns():
    f = pd.concat([frame("2022-01-01", 133), frame("2022-05-31", 120)])
    p = build_panel({"LUNAUSDT": f}, "2022-01-01", "2022-12-31")
    assert p.names == ["LUNAUSDT#1", "LUNAUSDT#2"]
    assert not (np.isfinite(p.close[:, 0]) & np.isfinite(p.close[:, 1])).any()

def test_short_outage_is_carried_not_split():
    f = frame("2022-01-01", 200).drop(pd.Timestamp("2022-03-10", tz="UTC"))
    p = build_panel({"A": f}, "2022-01-01", "2022-07-01")
    assert p.names == ["A"] and p.volume[68, 0] == 0 and p.close[68, 0] == p.close[67, 0]

def test_membership_uses_only_past_data():
    a = frame("2022-01-01", 365); b = a.copy()
    b.loc["2022-07-01":, "quote_volume"] = 0
    pa, pb = (build_panel({"A": x}, "2022-01-01", "2022-12-31") for x in (a, b))
    jul = (pa.dates >= "2022-07-01") & (pa.dates < "2022-08-01")
    assert pa.member[jul].all() and pb.member[jul].all() and not pb.member[-1, 0]

def test_membership_needs_100_bars_and_liquidity():
    p = build_panel({"A": frame("2022-01-01", 365), "THIN": frame("2022-01-01", 365, 1e5)},
                    "2022-01-01", "2022-12-31")
    assert not p.member[:99, 0].any() and p.member[-1, 0] and not p.member[:, 1].any()
```

- [ ] **Step 2: Run** `pytest tests/validation/test_panel.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement.** A gap of 7 or more missing days starts a new segment. Shorter gaps become flat bars with zero volume. `qa_report` lists splits, carried bars, bars breaking `low <= open, close <= high`, and overnight moves above 100%.
- [ ] **Step 4: Run** the tests, then `python -m validation.panel`. Expected: PASS, two LUNA columns, no invalid bars, panel under 200 MB, and member counts per year printed.
- [ ] **Step 5: Commit** `feat: build survivorship-aware price panel`

### Task 4: Compiled kernel matched to the engine

**Files:**
- Create: `validation/kernel.py`
- Test: `tests/validation/test_kernel.py`

**Interfaces:**
- Consumes: `Panel`, `Candidate`.
- Produces: `simulate(panel, cand, fill="close", slippage=0.001) -> Sim`, where `Sim` holds `trades` (structured array `asset, t0, t1, reason`; t0/t1 are entry and exit bar indices), `gross` and `net` (length-T daily portfolio log returns), and `n_open`. Reasons: `stop_loss`, `ema_20_exit`, `segment_end`.
- Produces: `net_excluding(sim, panel, windows: list[tuple[int, int]]) -> ndarray`: net returns after removing every trade whose `[t0, t1]` touches a window, keeping the other trades' weights unchanged.

- [ ] **Step 1: Write the failing tests** (`panel_of(*frames)` builds an all-member panel; `DEFAULT` is the candidate matching `config.json`)

```python
@pytest.mark.parametrize("seed", range(10))
def test_trades_match_repo_engine(synth, seed, monkeypatch):
    monkeypatch.setitem(RISK_CONFIG, "circuit_breaker_losses", 10**9)
    monkeypatch.setitem(RISK_CONFIG, "max_drawdown_limit", 1.0)
    df = synth(seed); e = BacktestEngine(100_000, fill_reliability=1.0)
    e.run_backtest("X", df, "crypto", "breakout")
    want = [(t.entry_date, t.exit_date, t.exit_reason.replace("end_of_backtest", "segment_end"))
            for t in e.risk_manager.trades.values()]
    s = simulate(panel_of(df), DEFAULT)
    assert len(want) > 5
    assert [(df.index[t["t0"]], df.index[t["t1"]], t["reason"]) for t in s.trades] == want

def test_no_lookahead(synth):
    df = synth(3); cut = 400; changed = df.copy(); changed.iloc[cut:] *= 3
    a, b = (simulate(panel_of(x), DEFAULT) for x in (df, changed))
    np.testing.assert_array_equal(a.net[:cut], b.net[:cut])

def test_exposure_cap_and_costs(synth):
    s = simulate(panel_of(*[synth(i) for i in range(60)]), DEFAULT)
    assert s.n_open.max() > 20 and s.net.sum() < s.gross.sum()

def test_purging_everything_leaves_zero(synth):
    p = panel_of(synth(0)); s = simulate(p, DEFAULT)
    assert not net_excluding(s, p, [(0, len(p.dates) - 1)]).any()
    np.testing.assert_allclose(net_excluding(s, p, []), s.net)
```

- [ ] **Step 2: Run** `pytest tests/validation/test_kernel.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement.** Copy signal formulas from `strategies/breakout.py`, including its hard-coded volume > 1x for momentum. Each bar processes exits before entries, so same-day re-entry is allowed as in the engine. With `fill="close"` a position earns returns for bars t0+1 to t1. With `next_open`, both fills move to the next bar's open. Daily cost is the per-side rate times the sum of absolute weight changes. Leaving `member` blocks new entries but does not close a position. A segment that ends before the panel does pays the delisting slippage.
- [ ] **Step 4: Run** the tests. Expected: PASS. Then time `simulate` on the real panel: under 0.3 s after compilation.
- [ ] **Step 5: Commit** `feat: add compiled kernel with engine parity`

### Task 5: Synchronised permutation

**Files:**
- Create: `validation/permute.py`, `tests/validation/reference_bar_permute.py` (`get_permutation` copied from `neurotrader888/mcpt` commit `2c0d70c`, with its MIT licence header)
- Test: `tests/validation/test_permute.py`

**Interfaces:**
- Produces: `draw_orders(dates, start: int, rng, by_year=True) -> tuple[ndarray, ndarray]`, the intrabar and gap orders; `apply_orders(panel, intrabar, gap, start: int) -> Panel`.

The reference needs every asset to share one index, which 589 coins with different lives do not. So bars are shuffled **within each calendar year**, with one shared order for all coins. A coin alive for part of a year uses that order filtered to its own bars. Coins alive all year stay exactly in step. This also keeps each coin's yearly drift in the permuted data, so the test measures timing rather than bull-market exposure.

- [ ] **Step 1: Write the failing tests** (`two_full` is a panel of two correlated full-life coins; `mixed` adds one that lists and delists mid-year; `permuted(p, seed, start=0)` draws and applies)

```python
def test_matches_reference(two_full):
    n = len(two_full.dates); np.random.seed(7)
    intrabar = np.r_[0, np.random.permutation(n - 1) + 1]
    gap = np.r_[0, np.random.permutation(n - 1) + 1]
    ours = apply_orders(two_full, intrabar, gap, 0)
    ref = get_permutation(to_frames(two_full), seed=7)
    np.testing.assert_allclose(ours.close[:, 1], ref[1]["close"], rtol=1e-9)

def test_anchors_and_life_preserved(mixed):
    q = permuted(mixed, 1)
    np.testing.assert_array_equal(np.isfinite(q.close), np.isfinite(mixed.close))
    for j in range(3):
        i = np.flatnonzero(np.isfinite(mixed.close[:, j]))[[0, -1]]
        np.testing.assert_allclose(q.close[i, j], mixed.close[i, j], rtol=1e-9)
    assert (q.high >= np.fmax(q.open, q.close) * (1 - 1e-12))[np.isfinite(q.close)].all()

def test_correlation_preserved(two_full):
    c = lambda p: np.corrcoef(np.diff(np.log(p.close), axis=0).T)[0, 1]
    assert abs(c(permuted(two_full, 2)) - c(two_full)) < 0.02

def test_pre_anchor_untouched_post_anchor_changed(mixed):
    q = permuted(mixed, 3, start=300)
    np.testing.assert_array_equal(q.close[:301], mixed.close[:301])
    assert not np.allclose(q.close[301:, 0], mixed.close[301:, 0])
```

- [ ] **Step 2: Run** `pytest tests/validation/test_permute.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement.** High, low, close (each relative to open) and both volumes move with the intrabar order. Open relative to the previous close moves with the gap order. The start bar, and the first bar of any coin listed later, are copied unchanged. `member` is unchanged.
- [ ] **Step 4: Run** the tests. Expected: PASS.
- [ ] **Step 5: Commit** `feat: add synchronised OHLCV permutation`

### Task 6: Metrics

**Files:**
- Create: `validation/metrics.py`
- Test: `tests/validation/test_metrics.py`

**Interfaces:**
- Produces: `profit_factor(r) -> float`, `max_drawdown(log_r) -> float` (negative fraction), `sharpe(r) -> float` (per day), `psr(sr, n, skew, kurt, benchmark=0.0) -> float`, `expected_max_sharpe(n_trials, var_sr) -> float`, `dsr(r, trial_sharpes) -> float`, `pbo(R, n_blocks=16) -> float` (R is T x candidates).

- [ ] **Step 1: Write the failing tests**

```python
def test_profit_factor_edges():
    assert profit_factor(np.array([.02, -.01, 0])) == pytest.approx(2)
    assert np.isnan(profit_factor(np.zeros(5)))
    assert profit_factor(np.array([.01, .02])) == 10.0   # capped, never infinite

def test_psr_known_values():                             # kurt is non-excess
    assert psr(.10, 1001, 0, 3) == pytest.approx(0.9991959, abs=1e-6)
    assert psr(.05, 1001, -1, 6) == pytest.approx(0.9383103, abs=1e-6)

def test_expected_max_sharpe():
    assert expected_max_sharpe(54, 0.0004) == pytest.approx(0.0461129, abs=1e-6)

def test_max_drawdown():
    assert max_drawdown(np.log([1.1, .5, 1.2])) == pytest.approx(-.5)

def test_pbo_extremes():
    noise = lambda s: np.random.default_rng(s).normal(0, .01, (1600, 20))
    good = noise(0); good[:, 4] += .01
    assert pbo(good) == 0
    assert .35 < np.mean([pbo(noise(s)) for s in range(20)]) < .65
```

- [ ] **Step 2: Run** `pytest tests/validation/test_metrics.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement.** Profit factor is capped at 10. PBO is CSCV over all 12,870 half-splits of 16 blocks, ranking by Sharpe, computed from per-block sums so it stays fast.
- [ ] **Step 4: Run** the tests. Expected: PASS.
- [ ] **Step 5: Commit** `feat: add PSR, DSR and PBO metrics`

### Task 7: Purged selection, CPCV and walk-forward

**Files:**
- Create: `validation/selection.py`
- Test: `tests/validation/test_selection.py`

**Interfaces:**
- Consumes: `simulate`, `net_excluding`, `profit_factor`.
- Produces: `simulate_grid(panel, fill="close", slippage=0.001) -> list[Sim]`; `training_matrix(sims, panel, test_blocks, embargo=120) -> tuple[ndarray, ndarray]` (net returns T x 54, NaN on test and embargo days, and trade counts); `select_weights(R, counts, seed) -> ndarray` (length 54); `purged_kfold(sims, panel, k=5, start=0) -> ndarray`; `cpcv(sims, panel, n=10, k=2, start=0) -> ndarray` (9 paths x T; `start` is the first evaluated bar, and earlier warm-up days are NaN); `walk_forward(sims, panel, anchor, train=730, step=90) -> WalkForward(net, gross, weights)`.

- [ ] **Step 1: Write the failing tests** (`sims, panel` come from 30 `synth` coins of 1,200 bars)

```python
def test_overlapping_trades_are_purged_and_embargoed(sims, panel):
    R, counts = training_matrix(sims, panel, [(400, 499)])
    assert np.isnan(R[400:620]).all() and np.isfinite(R[620:]).all()
    tr = sims[0].trades
    assert counts[0] == ((tr["t1"] < 400) | (tr["t0"] > 619)).sum()

def test_test_block_does_not_leak_into_training(synth):
    a = [synth(i, 1200) for i in range(30)]; b = [x.copy() for x in a]
    for x in b:
        x.iloc[400:500] *= np.linspace(1, 1.5, 100)[:, None]; x.iloc[500:] *= 1.5
    Ra, Rb = (training_matrix(simulate_grid(panel_of(*f)), panel_of(*f), [(400, 499)])[0]
              for f in (a, b))
    np.testing.assert_array_equal(Ra[:400], Rb[:400])
    assert min(np.corrcoef(Ra[620:, c], Rb[620:, c])[0, 1] for c in range(54)) > 0.99

def test_too_few_trades_means_cash():
    w = select_weights(np.random.default_rng(0).normal(0, .01, (500, 54)), np.full(54, 29), 1)
    assert not w.any()

def test_cpcv_shape_and_coverage(sims, panel):
    paths = cpcv(sims, panel)
    assert paths.shape == (9, len(panel.dates)) and np.isfinite(paths).all()

def test_walk_forward_is_causal(sims, panel):
    wf = walk_forward(sims, panel, anchor=800, train=700)
    assert np.isnan(wf.net[:800]).all() and np.isfinite(wf.net[800:]).all()
    assert len(wf.weights) == 5
```

If the leak test fails, treat it as a purge bug first. Do not loosen the 0.99 without reporting why.

- [ ] **Step 2: Run** `pytest tests/validation/test_selection.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement.**
  - **Purge:** drop any trade touching a test block or the 120 days after it. That covers the 63-day surge lookback and lets EMA50 forget over 99% of the test block.
  - **`select_weights`:** split the usable training days into 5 folds. Draw 20 bags of 20-day blocks, resampled within each fold. A candidate's score in a bag is its median fold profit factor. Candidates with under 30 trades are out. A candidate's weight is its share of bag wins.
  - **Out-of-sample days:** use the full-history returns of the weighted candidates.
  - **CPCV:** 45 splits, with each block's 9 test results assigned to paths in split order.
  - **Walk-forward:** at each refit, train on the previous 730 days and purge trades still open that day.
- [ ] **Step 4: Run** the tests. Expected: PASS.
- [ ] **Step 5: Commit** `feat: add purged CV, CPCV and walk-forward selection`

### Task 8: Permutation test runner

**Files:**
- Create: `validation/mcpt.py`
- Test: `tests/validation/test_mcpt.py`

**Interfaces:**
- Consumes: everything above.
- Produces: `score(panel, mode) -> dict` with keys `net_pf, gross_pf, n_trades`, where `mode` is `"is"` (select and score on all of 2020-01-01 to 2026-11-30) or `"wf"` (walk-forward from 2022-01-01); `run_mcpt(panel, mode, n=1000, workers=4, out: Path) -> DataFrame` indexed by permutation number; `quasi_p(real, permuted) -> float`. CLI: `python -m validation.mcpt {is,wf} --n 1000`.

- [ ] **Step 1: Write the failing tests** (`small` is a 10-coin, 1,200-bar panel; monkeypatch the dates to fit)

```python
def test_quasi_p():
    assert quasi_p(2.0, np.array([1.0, 1.5, 2.0, 3.0])) == pytest.approx(3 / 5)
    assert quasi_p(9.0, np.ones(999)) == pytest.approx(0.001)

def test_nan_scores_do_not_help_the_strategy():
    assert quasi_p(np.nan, np.ones(9)) == 1.0

def test_resume_equals_uninterrupted(small, tmp_path):
    a = run_mcpt(small, "is", n=6, workers=2, out=tmp_path / "a")
    run_mcpt(small, "is", n=3, workers=2, out=tmp_path / "b")
    b = run_mcpt(small, "is", n=6, workers=2, out=tmp_path / "b")
    pd.testing.assert_frame_equal(a, b)
```

- [ ] **Step 2: Run** `pytest tests/validation/test_mcpt.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement.** `quasi_p = (1 + count(permuted >= real)) / (1 + n)`. Every permutation re-runs all 54 candidates and `select_weights`. `is` permutes from 2020-01-01, `wf` from 2022-01-01. Workers use one numba thread each and share the panel by fork. Each finished permutation is saved under a hash of settings, code and data, so stale results are never reused.
- [ ] **Step 4: Run** the tests. Expected: PASS.
- [ ] **Step 5: Smoke run** `python -m validation.mcpt is --n 8`, and record seconds per permutation. If 1,000 would exceed 2 hours, stop and report instead of cutting the count.
- [ ] **Step 6: Commit** `feat: add resumable permutation test runner`

### Task 9: Full run, notebook and audit report

**Files:**
- Create: `validation/plots.py`, `scripts/build_notebook.py` (the notebook imports `validation/` and embeds all outputs, so it can be read without re-running), `notebooks/cq_breakout_validation.ipynb`, `results/cq_validation_summary.json`
- Modify: `.gitignore` (add `!notebooks/cq_breakout_validation.ipynb`), `README.md` (short "Validation" section with the verdict and how to re-run)
- Test: `tests/validation/test_notebook.py`

**Interfaces:**
- Consumes: all `validation` modules.
- Produces: `evaluate_gates(metrics: dict) -> DataFrame` with columns `gate, value, threshold, passed`, and `verdict(gates) -> str`.

- [ ] **Step 1: Write the failing tests**

```python
def test_one_failed_gate_rejects():
    good = dict(psr=.99, dsr=.96, pbo=.1, is_mcpt_p=.005, wf_mcpt_p=.005,
                cpcv_median_pf=1.2, wf_net_pf=1.1)
    assert verdict(evaluate_gates(good)) == "PASS"
    for k, bad in dict(good, psr=.94, dsr=.94, pbo=.21, is_mcpt_p=.01, wf_mcpt_p=.01,
                       cpcv_median_pf=1.0, wf_net_pf=float("nan")).items():
        assert verdict(evaluate_gates({**good, k: bad})) == "REJECT"

def test_notebook_is_executed_and_complete():
    nb = nbformat.read("notebooks/cq_breakout_validation.ipynb", 4)
    code = [c for c in nb.cells if c.cell_type == "code"]
    assert all(c.execution_count for c in code)
    assert not any(o.output_type == "error" for c in code for o in c.outputs)
    text = "\n".join(c.source for c in nb.cells if c.cell_type == "markdown")
    for h in ("Spec vs engine", "Universe", "Costs", "Equity curves", "Price path overlays",
              "In-sample permutation test", "Walk-forward permutation test",
              "Candidate selection summary", "Code audit", "Verdict"):
        assert f"## {h}" in text
```

- [ ] **Step 2: Run** `pytest tests/validation/test_notebook.py -v`. Expected: FAIL.
- [ ] **Step 3: Run both permutation tests** in the background, one after the other, 1,000 each. Expected: 1,000 finite rows per mode.
- [ ] **Step 4: Implement the plots and notebook.** Use one section per heading in the test:
  - **Equity curves:** in-sample curve over the 9-path CPCV fan, then the walk-forward curve. Both are net, with gross as a thinner line.
  - **Overlays:** BTC real vs permuted log close; then BTC, ETH, SOL and LUNA#1, with real and permuted correlation matrices side by side.
  - **Histograms:** permuted net profit factor, red line at the real score, p-value in the title. Below each, give the gross p-value and compare trade counts in real and permuted data.
  - **Candidate table:** all 54 with PSR, DSR, net and gross profit factor and max drawdown, sorted by DSR. PBO applies to the whole grid, so it appears once. Then rows for the selected ensemble, purged 5-fold, CPCV median, and walk-forward (close fill, next-open fill, doubled slippage).
  - **Gate inputs:** PSR and DSR come from the walk-forward net returns, with DSR using the Sharpe ratios of all 54 candidates over the same days. PBO uses the 54 candidates' net returns from 2020-01-01; `wf_net_pf` is the lower of the two fill modes.
  - **Audit:** files and functions changed, each bug above with its status, the engine parity result, what is not simulated, and the limits below.
- [ ] **Step 5: Build** with `python scripts/build_notebook.py`. It loads cached permutation results and recomputes everything else. Expected: under 10 minutes.
- [ ] **Step 6: Run the checker pass:** `pytest -v`, then recompute both p-values from the saved rows in a separate script. Expected: all PASS, and p-values equal to the notebook's.
- [ ] **Step 7: Commit** `feat: add executed validation notebook and verdict`

**Limits the notebook must state:**
- The strategy's rules have no fitted parameters, so purging affects which candidates win, not the signals themselves.
- The grid counts 54 trials. Any earlier tuning by the repo's author is unknown and not counted.
- If all candidates perform alike, PBO sits near 0.5 even for a real edge.
- Shuffling removes volatility clustering, which these setups rely on. Different trade counts in real and permuted data show how much that matters.
- Gates are not adjusted after seeing results. A REJECT is reported as a REJECT.
