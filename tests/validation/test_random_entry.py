import json

import numpy as np
import pandas as pd
import pytest

from conftest import DEFAULT, panel_of
from validation import random_entry, settings
from validation.kernel import TRADE_DTYPE, prepare, simulate
from validation.metrics import profit_factor


@pytest.fixture(scope="module")
def panel(synth):
    return panel_of(*(synth(seed) for seed in range(24)))


@pytest.fixture(scope="module")
def real(panel):
    """All-setups trades of every tenth signal day.

    Classic breakouts alone are too rare on synthetic prices, and all trades of all
    setups would leave no free coins to draw.
    """
    return {fill: _every_tenth_day(simulate(panel, DEFAULT, fill=fill).trades) for fill in settings.FILL_MODES}


def _every_tenth_day(trades):
    return trades[np.isin(trades["t0"], np.unique(trades["t0"])[::10])]


def _ids(entries):
    return set(zip(entries["asset"].tolist(), entries["signal"].tolist()))


def test_candidate_is_the_configured_classic_breakout():
    assert random_entry.CANDIDATE.setups == {"breakout"}
    assert random_entry.CANDIDATE in settings.GRID
    assert (random_entry.CANDIDATE.surge_min, random_entry.CANDIDATE.consol_days,
            random_entry.CANDIDATE.rvol) == (DEFAULT.surge_min, DEFAULT.consol_days, DEFAULT.rvol)


@pytest.mark.parametrize("fill", settings.FILL_MODES)
def test_exits_and_score_equal_the_simulator(panel, fill):
    sim = simulate(panel, DEFAULT, fill=fill)
    lead = int(fill == "next_open")
    prepared = prepare(panel)
    end, reason = random_entry.exits(prepared, sim.trades["asset"], sim.trades["t0"] - lead, fill)
    assert np.array_equal(end, sim.trades["t1"])
    assert np.array_equal(random_entry.REASONS[reason], sim.trades["reason"])
    net = random_entry.net_returns(prepared, sim.trades["asset"], sim.trades["t0"] - lead, fill)
    np.testing.assert_allclose(net, sim.net, rtol=0, atol=1e-15)


@pytest.mark.parametrize("matched", [True, False])
def test_draw_keeps_month_clusters_and_similarity(panel, real, matched):
    test = random_entry.RandomEntry(panel, real["close"], start=100, matched=matched)
    original = test.real
    assert (original["signal"] >= 100).all()
    months = panel.dates.year * 12 + panel.dates.month
    moved = 0
    for i in range(1, 21):
        drawn = test.draw(np.random.default_rng([1, i]))
        assert len(drawn) == len(original)
        assert np.array_equal(months[drawn["signal"]], months[original["signal"]])
        # Trades that share a day still share one
        for day in np.unique(original["signal"]):
            assert len(np.unique(drawn["signal"][original["signal"] == day])) == 1
        assert panel.member[drawn["signal"], drawn["asset"]].all()
        if matched:
            close = pd.DataFrame(panel.close)
            above = (close > close.ewm(span=20, adjust=False).mean()).to_numpy()
            surge = (close / close.shift(63) - 1).to_numpy()
            exact = test.fallback == 0
            rows, columns = drawn["signal"][exact], drawn["asset"][exact]
            assert exact.any() and above[rows, columns].all() and (surge[rows, columns] >= 0.1).all()
            assert np.array_equal(test.group[columns, rows], test.real_group[exact])
        moved += _ids(drawn) != _ids(original)
    assert moved == 20


@pytest.mark.parametrize("fill", settings.FILL_MODES)
def test_no_coin_is_held_twice(panel, real, fill):
    test = random_entry.RandomEntry(panel, real[fill], start=100, fill=fill)
    for i in range(1, 21):
        drawn = np.sort(test.draw(np.random.default_rng([2, i])), order=["asset", "signal"])
        same = drawn["asset"][1:] == drawn["asset"][:-1]
        # the engine may re-enter on the bar whose close triggers the exit
        assert (drawn["signal"][1:][same] >= drawn["exit"][:-1][same]).all()


def test_more_draws_keep_the_earlier_ones(panel, real):
    test = random_entry.RandomEntry(panel, real["close"], start=100)
    first, second = test.run(5), test.run(8)
    assert first["random"] == second["random"][:5]
    assert first["real"] == second["real"]


def test_scores_and_p_value(panel, real):
    test = random_entry.RandomEntry(panel, real["close"], start=100)
    result = test.run(30)
    net = random_entry.net_returns(test.prepared, test.real["asset"], test.real["signal"], "close")
    assert result["real"] == profit_factor(net[100:])
    drawn = test.draw(np.random.default_rng([settings.SEED, 1, 2]))
    expected = random_entry.net_returns(test.prepared, drawn["asset"], drawn["signal"], "close")
    assert result["random"][0] == profit_factor(expected[100:])
    assert result["p"] == (1 + sum(s >= result["real"] for s in result["random"])) / 31
    assert result["trades"] == len(test.real)
    assert result["needed"] == pytest.approx(np.quantile(result["random"], 0.99, method="higher"))
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize("days, earliest, latest", [("same_day", 0, 0), ("after", 0, 29)])
def test_draws_without_hindsight(panel, real, days, earliest, latest):
    trades = _every_tenth_day(real["close"])    # few enough to leave free coins on each day
    test = random_entry.RandomEntry(panel, trades, start=100, days=days)
    shifts = np.concatenate([test.draw(np.random.default_rng([3, i]))["signal"] - test.real["signal"]
                             for i in range(1, 101)])
    assert shifts.min() == earliest and shifts.max() == latest


def test_unknown_days_are_refused(panel, real):
    with pytest.raises(ValueError, match="days"):
        random_entry.RandomEntry(panel, real["close"], start=100, days="week")


def test_mean_trade_is_the_price_move_less_both_sides_of_cost():
    frame = _walk(1)
    panel = panel_of(frame, _walk(2))
    test = random_entry.RandomEntry(panel, _trades([(0, 200)]), start=100)
    end = test.real["exit"][0]
    expected = frame["close"].iloc[end] / frame["close"].iloc[200] - 1 - 0.004
    assert test.run(1)["real_mean_trade"] == pytest.approx(expected)


def _walk(seed, n=540):
    close = np.exp(np.cumsum(0.002 + 0.03 * np.random.default_rng(seed).standard_normal(n)))
    return pd.DataFrame({"open": close, "high": close * 1.01, "low": close * 0.99, "close": close,
                         "volume": np.full(n, 1e6)}, index=pd.date_range("2024-01-01", periods=n))


def _trades(entries):
    trades = np.zeros(len(entries), dtype=TRADE_DTYPE)
    trades["asset"], trades["t0"] = np.array(entries).T
    trades["t1"] = trades["t0"] + 1
    return trades


def test_finds_a_planted_edge_and_no_edge_without_one():
    frames = [_walk(seed) for seed in range(30)]
    pool = random_entry.RandomEntry(panel_of(*frames), _trades([(0, d) for d in range(120, 520, 10)]), start=100).group
    rng = np.random.default_rng(5)
    entries = [(int(rng.choice(np.flatnonzero(pool[:, day]))), day) for day in range(120, 520, 10)]
    plain = random_entry.RandomEntry(panel_of(*frames), _trades(entries), start=100).run(200)
    assert plain["p"] > 0.05
    for asset, day in entries:      # each entry is followed by a 12% jump
        frames[asset].iloc[day + 1:, :4] *= 1.12
    planted = random_entry.RandomEntry(panel_of(*frames), _trades(entries), start=100).run(200)
    assert planted["p"] == pytest.approx(1 / 201)
    assert planted["real_mean_trade"] > planted["random_mean_trade"] + 0.03


def test_entries_without_an_edge_give_evenly_spread_p_values():
    """Each round takes entries drawn at random as the real ones, up to 4 on one day."""
    panel = panel_of(*(_walk(seed) for seed in range(40)))
    group = random_entry.RandomEntry(panel, _trades([(0, d) for d in range(120, 520, 20)]), start=100).group
    p_values = []
    for i in range(60):
        rng = np.random.default_rng([9, i])
        entries = [(int(j), day) for day in range(125, 520, 30)
                   for j in rng.choice(np.flatnonzero(group[:, day]), rng.integers(1, 5), replace=False)]
        p_values.append(random_entry.RandomEntry(panel, _trades(sorted(entries)), start=100).run(40)["p"])
    assert 0.35 < np.mean(p_values) < 0.65
    assert np.mean(np.array(p_values) < 0.1) < 0.25


def test_unmatched_trade_falls_back_and_is_counted(panel, real):
    test = random_entry.RandomEntry(panel, real["close"], start=100)
    counts = test.run(1)["fallbacks"]
    assert set(counts) == {"similar", "any_volatility", "any_member"}
    assert sum(counts.values()) == len(test.real)
    loose = random_entry.RandomEntry(panel, real["close"], start=100, matched=False)
    assert loose.run(1)["fallbacks"]["any_member"] == len(loose.real)
