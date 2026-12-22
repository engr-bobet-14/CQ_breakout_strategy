from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from conftest import DEFAULT, panel_of

from backtest.engine import BacktestEngine
from config_loader import BREAKOUT_CONFIG, RISK_CONFIG
from validation import settings
from validation.kernel import net_excluding, prepare, simulate
from validation.settings import ALL_SETUPS, FILL_MODES, GRID, Candidate

SURGE_ONLY = replace(DEFAULT, setups=frozenset({"volume_surge"}))
DETECTORS = {"trend_pullback": "detect_trend_pullback", "volume_surge": "detect_volume_surge",
             "momentum_continuation": "detect_momentum_continuation"}


# --- helpers ---------------------------------------------------------------

def engine_trades(df, cand, monkeypatch):
    """(entry date, exit date, reason) of the repo engine run with `cand`'s parameters."""
    monkeypatch.setitem(RISK_CONFIG, "circuit_breaker_losses", 10**9)
    monkeypatch.setitem(RISK_CONFIG, "max_drawdown_limit", 1.0)
    e = BacktestEngine(100_000, fill_reliability=1.0)
    s = e.breakout_strategy
    s.config = {**s.config, "prior_surge_min_pct": cand.surge_min,
                "consolidation_min_days": cand.consol_days, "rvol_threshold": cand.rvol}
    s.pullback_config = {**s.pullback_config, "rvol_threshold": cand.rvol}
    for setup, detector in DETECTORS.items():
        if setup not in cand.setups:
            setattr(s, detector, lambda d: pd.Series(False, index=d.index))
    if "breakout" not in cand.setups:
        s.detect_classic_breakout = lambda d: (pd.Series(False, index=d.index),
                                               pd.Series(0, index=d.index))
    e.run_backtest("X", df, "crypto", "breakout")
    return [(t.entry_date, t.exit_date, t.exit_reason.replace("end_of_backtest", "segment_end"))
            for t in e.risk_manager.trades.values()]


def dated(sim, dates, asset=0):
    return [(dates[t["t0"]], dates[t["t1"]], t["reason"]) for t in sim.trades if t["asset"] == asset]


def bars(*rows, lead=30, start="2024-01-01"):
    """`lead` quiet bars around 100, then (open, high, low, close, volume) rows."""
    quiet = [(100.0, 101.0, 99.0, 100.0, 1000.0)] * lead
    return pd.DataFrame(quiet + list(rows), columns=["open", "high", "low", "close", "volume"],
                        dtype=float, index=pd.date_range(start, periods=lead + len(rows), freq="D"))


# The first row is a volume surge. ATR is about 2.2, so the stop is about 99.6.
SIGNAL = (100, 104, 100, 104, 5000)
QUIET = (100, 101, 99, 100, 1000)
WINNER = (SIGNAL, (105, 111, 104, 110, 1000), (112, 122, 111, 121, 1000))
STOPPED = (115, 116, 90, 99, 1000)
AFTER = (98, 101, 97, 100, 1000)


def oracle(panel, sim, fill, slippage, kept=None):
    """Portfolio returns from the plain definitions, one trade and one day at a time."""
    T = len(panel.dates)
    first = {"close": 1, "next_open": 0}[fill]
    weights = np.zeros((T + 1, len(sim.trades)))    # each trade's weight over each day
    count = np.zeros(T + 1)
    for t in sim.trades:
        count[t["t0"] + first:t["t1"] + 1] += 1
    for i, t in enumerate(sim.trades):
        held = slice(t["t0"] + first, t["t1"] + 1)
        weights[held, i] = 1 / np.maximum(count[held], settings.MIN_SLOTS)
    gross, cost = np.zeros(T), np.zeros(T)
    for i, t in enumerate(sim.trades):
        if kept is not None and not kept[i]:
            continue
        o, c = panel.open[:, t["asset"]], panel.close[:, t["asset"]]
        forced = t["reason"] == "segment_end"
        last_bar = np.flatnonzero(np.isfinite(c))[-1]
        for d in range(t["t0"] + first, t["t1"] + 1):
            buy = o[d] if fill == "next_open" and d == t["t0"] else c[d - 1]
            sell = o[d] if fill == "next_open" and d == t["t1"] and not forced else c[d]
            gross[d] += weights[d, i] * (sell / buy - 1)
        # weight changes: at the close of d (close fill) or the open of d (next_open)
        path = weights[:, i]
        for d in range(T):
            before, after = ((path[d], path[d + 1]) if fill == "close"
                             else (path[d - 1] if d else 0.0, path[d]))
            if fill == "next_open" and d == t["t1"] + 1:
                continue    # the exit is charged on t1, below
            slip = slippage
            if fill == "close" and d == t["t1"] and forced and last_bar < T - 1:
                slip = settings.DELIST_SLIPPAGE
            cost[d] += abs(after - before) * (settings.TAKER_FEE + slip)
        if fill == "next_open":
            slip = settings.DELIST_SLIPPAGE if forced and last_bar < T - 1 else slippage
            cost[t["t1"]] += path[t["t1"]] * (settings.TAKER_FEE + slip)
    return np.log1p(gross), np.log1p(gross - cost), count[:T]


@pytest.fixture
def crowd(synth):
    """60 coins, a third of them listing late and a third delisting early."""
    frames = [synth(i) for i in range(60)]
    return panel_of(*[f.iloc[[0, 37 + i, 0][i % 3]:[540, 540, 300 + 3 * i][i % 3]]
                      for i, f in enumerate(frames)])


# --- parity with the repo engine -------------------------------------------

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


@pytest.mark.parametrize("cand", GRID[::7], ids=lambda c: f"{len(c.setups)}-{c.surge_min}-{c.consol_days}-{c.rvol}")
def test_grid_candidates_match_repo_engine(synth, cand, monkeypatch):
    for seed in (11, 12, 16):
        df = synth(seed)
        assert dated(simulate(panel_of(df), cand), df.index) == engine_trades(df, cand, monkeypatch)


@pytest.mark.parametrize("setup", sorted(ALL_SETUPS))
def test_each_setup_alone_matches_repo_engine(synth, setup, monkeypatch):
    cand = Candidate(frozenset({setup}), 0.10, 5, 1.2)
    total = 0
    for seed in range(6):
        df = synth(seed)
        want = engine_trades(df, cand, monkeypatch)
        assert dated(simulate(panel_of(df), cand), df.index) == want
        total += len(want)
    assert total > 0


def test_classic_limits_match_repo_engine(synth, monkeypatch):
    """The consolidation minimum is inclusive, and the surge maximum binds."""
    cand = Candidate(frozenset({"breakout"}), 0.10, 5, 1.2)
    checked = 0
    for seed in range(20):
        df = synth(seed)
        p = panel_of(df)
        trades = simulate(p, cand).trades
        if not len(trades):
            continue
        entry, shared = trades["t0"][0], prepare(p)
        days, surge = shared.consolidation_days[0, entry], shared.prior_surge[0, entry]
        for minimum, maximum, kept in ((days, 1.5, True), (days + 1, 1.5, False),
                                       (5, surge * 1.01, True), (5, surge * 0.99, False)):
            monkeypatch.setitem(BREAKOUT_CONFIG, "prior_surge_max_pct", maximum)
            limited = replace(cand, consol_days=int(minimum))
            s = simulate(p, limited)
            assert (entry in s.trades["t0"]) == kept
            assert dated(s, df.index) == engine_trades(df, limited, monkeypatch)
        monkeypatch.setitem(BREAKOUT_CONFIG, "prior_surge_max_pct", 1.5)
        checked += 1
    assert checked > 5


def test_same_day_reentry_occurs(synth):
    t = simulate(panel_of(*[synth(i) for i in range(10)]), DEFAULT).trades
    assert ((t["asset"][1:] == t["asset"][:-1]) & (t["t0"][1:] == t["t1"][:-1])).any()


def test_candidate_parameters_reach_only_their_setups(synth):
    p = panel_of(*[synth(i) for i in range(20)])
    strict = dict(surge_min=0.30, consol_days=10, rvol=2.0)

    def same(setup, **changes):
        a = Candidate(frozenset({setup}), 0.10, 5, 1.2)
        return np.array_equal(simulate(p, a).trades, simulate(p, replace(a, **changes)).trades)

    assert same("volume_surge", **strict) and same("momentum_continuation", **strict)
    assert same("trend_pullback", surge_min=0.30, consol_days=10) and not same("trend_pullback", rvol=2.0)
    assert not any(same("breakout", **{k: v}) for k, v in strict.items())


def test_no_setups_means_no_trades(synth):
    s = simulate(panel_of(synth(0)), replace(DEFAULT, setups=frozenset()))
    assert len(s.trades) == 0 and not s.net.any() and not s.gross.any() and not s.n_open.any()


# --- look-ahead ------------------------------------------------------------

def test_no_lookahead(synth):
    df = synth(3); cut = 400; changed = df.copy(); changed.iloc[cut:] *= 3
    a, b = (simulate(panel_of(x), DEFAULT) for x in (df, changed))
    np.testing.assert_array_equal(a.net[:cut], b.net[:cut])


@pytest.mark.parametrize("fill", FILL_MODES)
def test_no_lookahead_at_any_cut(crowd, fill):
    """Replacing everything from day `cut` on leaves every earlier day untouched."""
    a = simulate(crowd, DEFAULT, fill=fill)
    rng = np.random.default_rng(0)
    for cut in range(100, 540, 11):
        changed = {}
        for name in ("open", "high", "low", "close", "volume", "quote_volume"):
            x = getattr(crowd, name).copy()
            x[cut:] *= rng.uniform(0.3, 3.0, x[cut:].shape)
            changed[name] = x
        member = crowd.member.copy()
        member[cut:] &= rng.random(member[cut:].shape) < 0.5
        b = simulate(replace(crowd, member=member, **changed), DEFAULT, fill=fill)
        for field in ("net", "gross", "n_open"):
            x, y = getattr(a, field), getattr(b, field)
            np.testing.assert_array_equal(x[:cut], y[:cut])
        assert (a.net[cut:] != b.net[cut:]).any()


# --- portfolio arithmetic --------------------------------------------------

def test_exposure_cap_and_costs(synth):
    s = simulate(panel_of(*[synth(i) for i in range(60)]), DEFAULT)
    assert s.n_open.max() > 20 and s.net.sum() < s.gross.sum()


def test_close_fill_by_hand():
    p = panel_of(bars(*WINNER, STOPPED, AFTER, QUIET))
    s = simulate(p, SURGE_ONLY)
    assert s.trades.tolist() == [(0, 30, 33, "stop_loss")]
    gross, cost = np.zeros(36), np.zeros(36)
    gross[31:34] = np.array([110 / 104 - 1, 121 / 110 - 1, 99 / 121 - 1]) / 20
    cost[[30, 33]] = 0.002 / 20
    np.testing.assert_allclose(s.gross, np.log1p(gross), atol=1e-15)
    np.testing.assert_allclose(s.net, np.log1p(gross - cost), atol=1e-15)
    assert s.n_open.tolist() == [0] * 31 + [1] * 3 + [0] * 2


def test_next_open_fill_by_hand():
    p = panel_of(bars(*WINNER, STOPPED, AFTER, QUIET))
    s = simulate(p, SURGE_ONLY, fill="next_open")
    assert s.trades.tolist() == [(0, 31, 34, "stop_loss")]
    gross, cost = np.zeros(36), np.zeros(36)
    gross[31:35] = np.array([110 / 105 - 1, 121 / 110 - 1, 99 / 121 - 1, 98 / 99 - 1]) / 20
    cost[[31, 34]] = 0.002 / 20
    np.testing.assert_allclose(s.gross, np.log1p(gross), atol=1e-15)
    np.testing.assert_allclose(s.net, np.log1p(gross - cost), atol=1e-15)
    assert s.n_open.tolist() == [0] * 31 + [1] * 4 + [0]


def test_ema_exit_and_doubled_slippage_by_hand():
    # Closes at 100.5, above the stop but below an EMA20 of about 102.6
    fade = (110, 111, 100.2, 100.5, 1000)
    s = simulate(panel_of(bars(*WINNER, fade, AFTER)), SURGE_ONLY, slippage=0.002)
    assert s.trades.tolist() == [(0, 30, 33, "ema_20_exit")]
    np.testing.assert_allclose(s.net[30], np.log1p(-0.003 / 20), atol=1e-15)


@pytest.mark.parametrize("fill, shift", [("close", 0), ("next_open", 1)])
def test_two_coin_weights_and_costs_by_hand(monkeypatch, fill, shift):
    """One slot, so A goes 0, 1, 1/2, 1/2, 1, 0 while B is held for two days."""
    monkeypatch.setattr(settings, "MIN_SLOTS", 1)
    flat = (104, 105, 103, 104, 1000)
    a = bars(SIGNAL, flat, flat, flat, flat, (104, 104, 90, 104, 1000), flat, flat)
    b = bars(QUIET, SIGNAL, flat, (104, 104, 90, 104, 1000), flat, flat, flat, flat)
    s = simulate(panel_of(a, b), SURGE_ONLY, fill=fill)
    assert s.trades.tolist() == [(0, 30 + shift, 35 + shift, "stop_loss"),
                                 (1, 31 + shift, 33 + shift, "stop_loss")]
    turnover = np.zeros(38)
    if fill == "close":     # A held 31-35, B held 32-33
        assert s.n_open[30:38].tolist() == [0, 1, 2, 2, 1, 1, 0, 0]
        turnover[[30, 31, 33, 35]] = [1, 0.5 + 0.5, 0.5 + 0.5, 1]
    else:                   # A held 31-36, B held 32-34; B leaves at the open of 34
        assert s.n_open[30:38].tolist() == [0, 1, 2, 2, 2, 1, 1, 0]
        turnover[[31, 32, 34, 35, 36]] = [1, 0.5 + 0.5, 0.5, 0.5, 1]
    assert not s.gross.any()
    np.testing.assert_allclose(s.net, np.log1p(-0.002 * turnover), atol=1e-15)


@pytest.mark.parametrize("slippage", [settings.SLIPPAGE, settings.STRESS_SLIPPAGE])
@pytest.mark.parametrize("fill", FILL_MODES)
def test_returns_match_plain_definitions(crowd, fill, slippage):
    s = simulate(crowd, DEFAULT, fill=fill, slippage=slippage)
    assert s.n_open.max() > 20 and set(s.trades["reason"]) == {"stop_loss", "ema_20_exit", "segment_end"}
    gross, net, count = oracle(crowd, s, fill, slippage)
    np.testing.assert_allclose(s.gross, gross, atol=1e-14)
    np.testing.assert_allclose(s.net, net, atol=1e-14)
    np.testing.assert_array_equal(s.n_open, count)


# --- the ends of a coin's life ---------------------------------------------

def test_delisting_pays_its_own_slippage():
    other = bars(*[QUIET] * 6)
    p = panel_of(bars(*WINNER), other)      # the last bar is 32, the panel ends at 35
    for fill, entry in (("close", 30), ("next_open", 31)):
        for slippage in (0.001, 0.002):     # the delisting slippage does not depend on it
            s = simulate(p, SURGE_ONLY, fill=fill, slippage=slippage)
            assert s.trades.tolist() == [(0, entry, 32, "segment_end")]
            np.testing.assert_allclose(s.net[32], np.log1p((121 / 110 - 1 - 0.051) / 20), atol=1e-15)
            assert not s.net[33:].any()


def test_position_open_at_panel_end_pays_normal_costs():
    s = simulate(panel_of(bars(*WINNER)), SURGE_ONLY)
    assert s.trades.tolist() == [(0, 30, 32, "segment_end")]
    np.testing.assert_allclose(s.net[32], np.log1p((121 / 110 - 1 - 0.002) / 20), atol=1e-15)


def test_next_open_exit_pending_at_segment_end_fills_at_last_close():
    p = panel_of(bars(*WINNER, STOPPED), bars(*[QUIET] * 6))
    s = simulate(p, SURGE_ONLY, fill="next_open")
    assert s.trades.tolist() == [(0, 31, 33, "segment_end")]
    np.testing.assert_allclose(s.net[33], np.log1p((99 / 121 - 1 - 0.051) / 20), atol=1e-15)


def test_signal_on_last_bar():
    p = panel_of(bars(SIGNAL))
    assert len(simulate(p, SURGE_ONLY, fill="next_open").trades) == 0
    s = simulate(p, SURGE_ONLY)             # the engine books this zero-day trade
    assert s.trades.tolist() == [(0, 30, 30, "segment_end")] and not s.net.any()


def test_late_listing_starts_its_own_indicators(synth):
    """A coin trades the same whether or not the panel starts before it lists."""
    old, new = synth(1), synth(2)
    new = new.set_axis(new.index + pd.Timedelta(days=123))
    together, alone = panel_of(old, new), panel_of(new)
    for fill in FILL_MODES:
        a = simulate(together, DEFAULT, fill=fill).trades
        b = simulate(alone, DEFAULT, fill=fill).trades
        a = a[a["asset"] == 1]
        assert len(b) > 5
        assert (a["t0"] - 123).tolist() == b["t0"].tolist() and (a["t1"] - 123).tolist() == b["t1"].tolist()
        assert a["reason"].tolist() == b["reason"].tolist()
    late, own = prepare(together), prepare(alone)
    np.testing.assert_array_equal(late.stop[1, 123:], own.stop[0])
    np.testing.assert_array_equal(late.exit_ema[1, 123:], own.exit_ema[0])
    np.testing.assert_array_equal(late.rvol[1, 123:], own.rvol[0])


# --- membership ------------------------------------------------------------

def test_membership_gates_entries_but_not_holdings():
    p = panel_of(bars(*WINNER, STOPPED, AFTER))
    only_signal_bar = np.zeros_like(p.member); only_signal_bar[30] = True
    for fill in FILL_MODES:
        full = simulate(p, SURGE_ONLY, fill=fill)
        np.testing.assert_array_equal(
            simulate(replace(p, member=only_signal_bar), SURGE_ONLY, fill=fill).trades, full.trades)
        assert len(simulate(replace(p, member=~only_signal_bar), SURGE_ONLY, fill=fill).trades) == 0


# --- prepare and input checks ----------------------------------------------

@pytest.mark.parametrize("fill", FILL_MODES)
def test_prepared_changes_nothing(crowd, fill):
    shared = prepare(crowd)
    for cand in GRID[::9]:
        a, b = simulate(crowd, cand, fill=fill), simulate(crowd, cand, fill=fill, prepared=shared)
        for field in ("trades", "gross", "net", "n_open"):
            np.testing.assert_array_equal(getattr(a, field), getattr(b, field))


def test_bad_inputs_are_refused(synth):
    p, q = panel_of(synth(0)), panel_of(synth(1))
    with pytest.raises(ValueError, match="another panel"):
        simulate(p, DEFAULT, prepared=prepare(q))
    with pytest.raises(ValueError, match="fill"):
        simulate(p, DEFAULT, fill="open")
    with pytest.raises(ValueError, match="setup"):
        simulate(p, replace(DEFAULT, setups=frozenset({"brakeout"})))
    p.close[200, 0] = np.nan
    with pytest.raises(ValueError, match="C0"):
        prepare(p)


# --- purging ---------------------------------------------------------------

def test_purging_everything_leaves_zero(synth):
    p = panel_of(synth(0)); s = simulate(p, DEFAULT)
    assert not net_excluding(s, p, [(0, len(p.dates) - 1)]).any()
    np.testing.assert_allclose(net_excluding(s, p, []), s.net)


@pytest.mark.parametrize("fill", FILL_MODES)
def test_purged_returns_match_plain_definitions(crowd, fill):
    s = simulate(crowd, DEFAULT, fill=fill)
    before = s.net.copy()
    windows = [(150, 160), (300, 300), (420, 480)]
    kept = np.array([all(t["t1"] < a or t["t0"] > b for a, b in windows) for t in s.trades])
    assert 0 < kept.sum() < len(kept)
    _, net, _ = oracle(crowd, s, fill, settings.SLIPPAGE, kept)
    np.testing.assert_allclose(net_excluding(s, crowd, windows), net, atol=1e-14)
    np.testing.assert_array_equal(net_excluding(s, crowd, []), before)
    np.testing.assert_array_equal(s.net, before)


def test_window_edges_are_inclusive():
    p = panel_of(bars(*WINNER, STOPPED, AFTER)); s = simulate(p, SURGE_ONLY)     # trade 30 to 33
    for window, touched in [((0, 29), False), ((0, 30), True), ((33, 34), True), ((34, 34), False)]:
        assert net_excluding(s, p, [window]).any() != touched
