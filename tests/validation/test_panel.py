import numpy as np
import pandas as pd
import pytest

from validation import settings, universe
from validation.panel import build_panel, load_panel, qa_report


def frame(start, n, qv=5e6):
    """Flat OHLCV bars on consecutive UTC days."""
    index = pd.date_range(start, periods=n, freq="D", tz="UTC", name="date")
    return pd.DataFrame({"open": 1.0, "high": 1.0, "low": 1.0, "close": 1.0,
                         "volume": 10.0, "quote_volume": float(qv)}, index=index)


def day(date):
    return pd.Timestamp(date, tz="UTC")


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


@pytest.mark.parametrize("missing,names", [(6, ["A"]), (7, ["A#1", "A#2"])])
def test_gap_length_that_splits(missing, names):
    second = day("2022-01-11") + pd.Timedelta(days=missing)
    f = pd.concat([frame("2022-01-01", 10), frame(second.tz_localize(None), 10)])
    assert build_panel({"A": f}, "2022-01-01", "2022-03-01").names == names


def test_carried_bars_are_flat_at_previous_close_with_no_volume():
    f = frame("2022-01-01", 10)
    f.loc[day("2022-01-04"), ["open", "high", "low", "close"]] = [2.0, 4.0, 1.5, 3.0]
    p = build_panel({"A": f.drop([day("2022-01-05"), day("2022-01-06")])},
                    "2022-01-01", "2022-01-12")
    for field in (p.open, p.high, p.low, p.close):
        assert list(field[4:6, 0]) == [3.0, 3.0]
    assert not p.volume[4:6].any() and not p.quote_volume[4:6].any()
    assert np.isnan(p.close[10:]).all() and np.isnan(p.volume[10:]).all()


def test_clips_before_segments_history_and_membership():
    old = frame("2021-01-01", 30)                           # an earlier segment, clipped away
    f = pd.concat([old, frame("2021-06-01", 700)])
    p = build_panel({"A": f, "GONE": old}, "2022-01-01", "2022-06-30")
    assert p.names == ["A"]
    assert p.dates.equals(pd.date_range("2022-01-01", "2022-06-30", tz="UTC"))
    # 100 bars counted from the clipped start: the first eligible month is May
    assert p.dates[p.member[:, 0]][0] == day("2022-05-01")


def test_new_segment_starts_its_history_again():
    f = pd.concat([frame("2022-01-01", 150), frame("2022-07-01", 184)])
    p = build_panel({"A": f}, "2022-01-01", "2022-12-31")
    second = p.dates[p.member[:, 1]]
    assert second[0] == day("2022-11-01")                   # 92 bars on 1 Oct, 123 on 1 Nov


def test_hundredth_bar_must_precede_the_month():
    on_time = frame("2022-01-21", 200)                      # 100 bars before 1 May
    late = frame("2022-01-22", 200)                         # 99 bars before 1 May
    p = build_panel({"A": on_time, "B": late}, "2022-01-01", "2022-05-31")
    may = p.dates >= "2022-05-01"
    assert p.member[may, 0].all() and not p.member[may, 1].any()


def test_member_is_false_without_a_bar():
    p = build_panel({"A": frame("2022-01-01", 135)}, "2022-01-01", "2022-06-30")
    assert p.member[:, 0].sum() == 15                       # May, until the last bar


def test_universe_is_capped_by_volume_with_ties_broken_by_name(monkeypatch):
    monkeypatch.setattr(settings, "UNIVERSE_SIZE", 2)
    p = build_panel({"C": frame("2022-01-01", 200), "B": frame("2022-01-01", 200),
                     "A": frame("2022-01-01", 200, 2e6), "D": frame("2022-01-01", 200, 9e6)},
                    "2022-01-01", "2022-07-19")
    assert p.names == ["A", "B", "C", "D"]
    assert list(p.member[-1]) == [False, True, False, True]


def test_duplicate_dates_raise():
    f = frame("2022-01-01", 10)
    with pytest.raises(ValueError, match="duplicate"):
        build_panel({"A": pd.concat([f, f.iloc[[3]]])}, "2022-01-01", "2022-02-01")


def test_qa_report_lists_each_problem():
    f = pd.concat([frame("2022-01-01", 10), frame("2022-02-01", 10)])
    f.loc[day("2022-02-03"), "low"] = 1.5                                   # low above open
    f.loc[day("2022-02-05"), ["open", "high", "low", "close"]] = 2.5        # +150% at the open
    f = f.drop(day("2022-01-05"))
    p = build_panel({"A": f}, "2022-01-01", "2022-03-01")
    got = [(r.kind, r.name, r.date, r.value) for r in qa_report(p).itertuples(index=False)]
    assert got == [
        ("split", "A#2", day("2022-02-01"), 21),
        ("carried", "A#1", day("2022-01-05"), 0),
        ("invalid_bar", "A#2", day("2022-02-03"), 0),
        ("overnight_move", "A#2", day("2022-02-05"), 1.5),
        ("overnight_move", "A#2", day("2022-02-06"), pytest.approx(-0.6)),
    ]


def test_qa_report_of_clean_data_is_empty():
    report = qa_report(build_panel({"A": frame("2022-01-01", 10)}, "2022-01-01", "2022-01-31"))
    assert report.empty and list(report.columns) == ["kind", "name", "date", "value"]


def test_load_panel_reads_only_eligible_symbols(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "KLINES_DIR", tmp_path)
    for symbol in ("BTCUSDT", "USDCUSDT"):
        frame("2018-12-01", 60).to_parquet(tmp_path / f"{symbol}.parquet")
    manifest = {s: {f"x/{s}-1d-2018-12.zip": "e"} for s in ("BTCUSDT", "USDCUSDT")}
    monkeypatch.setattr(universe, "read_manifest", lambda: manifest)
    p = load_panel()
    assert p.names == ["BTCUSDT"]
    assert p.dates[0] == day(settings.DATA_START) and p.dates[-1] == day(settings.DATA_END)
    assert np.isfinite(p.close[:, 0]).sum() == 29


def redenominated(ratios, gap=3, n=10):
    """Flat blocks of `n` bars, `gap` days apart, each priced `ratio` times the one before."""
    blocks, start, price = [], day("2022-01-01"), 1.0
    for ratio in (1.0, *ratios):
        price *= ratio
        block = frame(start.tz_localize(None), n)
        block[["open", "high", "low", "close"]] = price
        blocks.append(block)
        start = block.index[-1] + pd.Timedelta(days=gap + 1)
    return pd.concat(blocks)


def events(panel):
    report = qa_report(panel)
    rows = report[report.kind == "redenomination"]
    return [(r.name, r.date, r.value) for r in rows.itertuples(index=False)]


@pytest.mark.parametrize("ratio,k", [(100.0, 2), (0.001, -3)])
def test_redenomination_back_adjusts_earlier_bars(ratio, k):
    p = build_panel({"A": redenominated([ratio])}, "2022-01-01", "2022-01-23")
    assert p.names == ["A"]
    for field in (p.open, p.high, p.low, p.close):
        np.testing.assert_allclose(field[:, 0], ratio)          # carried bars included
    np.testing.assert_allclose(p.volume[:10, 0], 10.0 / ratio)
    np.testing.assert_allclose(p.volume[13:, 0], 10.0)
    assert not p.volume[10:13].any()
    assert events(p) == [("A", day("2022-01-14"), k)]


def test_two_redenominations_compound():
    p = build_panel({"A": redenominated([100.0, 0.1])}, "2022-01-01", "2022-02-05")
    np.testing.assert_allclose(p.close[:, 0], 10.0)
    np.testing.assert_allclose(p.volume[[0, 13, 26], 0], [1.0, 100.0, 10.0])
    assert events(p) == [("A", day("2022-01-14"), 2), ("A", day("2022-01-27"), -1)]


@pytest.mark.parametrize("ratio,adjusted", [(10.09, True), (9.91, True), (10.2, False),
                                            (9.8, False), (3.0, False), (0.3, False)])
def test_only_near_powers_of_ten_are_adjusted(ratio, adjusted):
    p = build_panel({"A": redenominated([ratio])}, "2022-01-01", "2022-01-23")
    assert bool(events(p)) == adjusted
    assert p.close[0, 0] == pytest.approx(10.0 if adjusted else 1.0)


def test_tenfold_move_without_a_gap_is_left_alone():
    p = build_panel({"A": redenominated([10.0], gap=0)}, "2022-01-01", "2022-01-20")
    assert not events(p) and p.close[0, 0] == 1.0 and p.close[10, 0] == 10.0


def test_adjustment_leaves_quote_volume_and_membership():
    def build(ratio):
        f = redenominated([ratio], n=150)
        return build_panel({"A": f}, "2022-01-01", "2022-10-30")

    adjusted, plain = build(100.0), build(1.0)
    assert events(adjusted) and plain.member.any()
    np.testing.assert_array_equal(adjusted.quote_volume, plain.quote_volume)
    np.testing.assert_array_equal(adjusted.member, plain.member)


@pytest.mark.parametrize("ratio,flagged", [(2.1, True), (1.9, False), (0.45, True), (0.55, False)])
def test_overnight_moves_are_flagged_both_ways(ratio, flagged):
    p = build_panel({"A": redenominated([ratio], gap=0)}, "2022-01-01", "2022-01-20")
    report = qa_report(p)
    assert list(report.kind) == ["overnight_move"] * flagged
