import math

import numpy as np
import pandas as pd
import pytest
from hypothesis import given
from hypothesis import strategies as st
from pandas.testing import assert_frame_equal

from alphatonic import CausalityReport, assert_causal, check_causal
from alphatonic.checks import Mismatch

ASSETS = ["a", "b", "c"]
CUTS = (10, 20, 30)


def price_table(n=40, seed=7, **index):
    rng = np.random.default_rng(seed)
    values = 100 * np.exp(np.cumsum(0.02 * rng.normal(size=(n, len(ASSETS))), axis=0))
    stamps = pd.date_range("2024-01-01", periods=n, freq="D", **index)
    return pd.DataFrame(values, index=stamps, columns=ASSETS)


def momentum(prices, window=5):
    return prices / prices.shift(window) - 1


def same(actual, expected):
    assert actual == pytest.approx(expected, rel=1e-12, abs=0)


# Each case: the factor, the bars before a cut it reads ahead, and the expected first mismatch
# at cut 10 of a 40-bar table as (row, value from all the data, value from the first 10 bars).
LOOKAHEAD = {
    "next_return": (
        lambda p: p.shift(-1) / p - 1,
        1,
        lambda v: (9, v[10, 0] / v[9, 0] - 1, math.nan),
    ),
    "three_bars_ahead": (
        lambda p: p.shift(-3) / p - 1,
        3,
        lambda v: (7, v[10, 0] / v[7, 0] - 1, math.nan),
    ),
    # A centred 5-bar window at row t reads rows t - 2 to t + 2, so rows 8 and 9 need row 10.
    "centred_window": (
        lambda p: p.rolling(5, center=True).mean(),
        2,
        lambda v: (8, v[6:11, 0].mean(), math.nan),
    ),
    # The full-sample mean changes every score, from the first row on.
    "full_sample_demeaning": (
        lambda p: p - p.mean(),
        None,
        lambda v: (0, v[0, 0] - v[:, 0].mean(), v[0, 0] - v[:10, 0].mean()),
    ),
}


@pytest.mark.parametrize("name", LOOKAHEAD)
def test_lookahead_factor_fails_at_first_row_that_reads_past_cut(name):
    compute, ahead, first = LOOKAHEAD[name]
    prices = price_table()
    values = prices.to_numpy()
    report = check_causal(compute, prices, cuts=CUTS)
    row, expected, found = first(values)
    assert not report.causal and report.bounded is None
    assert report.first_lookahead == Mismatch(
        check="look-ahead",
        cut=10,
        row=row,
        timestamp=prices.index[row],
        asset="a",
        expected=pytest.approx(expected, rel=1e-12),
        found=pytest.approx(found, rel=1e-12, nan_ok=True),
    )
    if ahead is None:
        assert report.lookahead_mismatches == sum(CUTS) * len(ASSETS)
        assert report.lookahead_difference == pytest.approx(
            max(abs(values[:c].mean(axis=0) - values.mean(axis=0)).max() for c in CUTS),
            rel=1e-12,
        )
    else:
        assert report.lookahead_mismatches == ahead * len(CUTS) * len(ASSETS)
        assert report.lookahead_difference == math.inf
    assert report.first_lookback is None and report.lookback_mismatches is None


@pytest.mark.property
@given(st.data())
def test_reading_k_bars_ahead_fails_at_exactly_the_k_bars_before_each_cut(data):
    bars = data.draw(st.integers(2, 80), label="bars")
    ahead = data.draw(st.integers(1, min(6, bars - 1)), label="ahead")
    cuts = data.draw(st.lists(st.integers(1, bars - 1), min_size=1, max_size=4), label="cuts")
    prices = price_table(n=bars)
    # From the first c bars, the scores of rows c - k to c - 1 are missing; from all of them,
    # those up to row bars - 1 - k exist.
    rows = {c: range(max(0, c - ahead), min(c, bars - ahead)) for c in set(cuts)}
    first_row = min(r[0] for r in rows.values())
    report = check_causal(lambda p: p.shift(-ahead) / p - 1, prices, cuts=cuts)
    assert not report.causal
    assert report.cuts == tuple(sorted(rows))
    assert report.lookahead_mismatches == sum(map(len, rows.values())) * len(ASSETS)
    first = report.first_lookahead
    assert (first.row, first.cut, first.asset) == (
        first_row,
        min(c for c, r in rows.items() if first_row in r),
        "a",
    )
    later = [c for c in cuts if c > ahead]
    if later:
        report = check_causal(lambda p: momentum(p, ahead), prices, cuts=later, lookback=ahead + 1)
        assert report.causal and report.bounded


def test_backward_fill_reads_ahead_across_a_gap_before_a_cut():
    prices = price_table()
    prices.iloc[8:10, 0] = np.nan  # Filled from row 10, which the first cut removes.
    report = check_causal(lambda p: p.bfill(), prices, cuts=CUTS)
    assert not report.causal and report.lookahead_mismatches == 2
    first = report.first_lookahead
    assert (first.cut, first.row, first.asset, first.expected) == (10, 8, "a", prices.iloc[10, 0])
    assert math.isnan(first.found)


def test_choosing_assets_by_their_last_price_reads_ahead():
    # Asset c stops trading at row 25: it survives the cuts at 10 and 20 but not the full data.
    prices = price_table()
    prices.iloc[25:, 2] = np.nan
    report = check_causal(lambda p: p.loc[:, p.iloc[-1].notna()], prices, cuts=CUTS)
    assert not report.causal and report.lookahead_mismatches == 10 + 20
    first = report.first_lookahead
    assert (first.cut, first.row, first.asset, first.found) == (10, 0, "c", prices.iloc[0, 2])
    assert math.isnan(first.expected)


def test_causal_momentum_passes_both_checks_with_exact_agreement():
    prices = price_table()
    report = check_causal(momentum, prices, cuts=CUTS, lookback=6)
    assert report == CausalityReport(
        causal=True,
        bounded=True,
        bars=40,
        cuts=CUTS,
        lookback=6,
        rtol=1e-9,
        atol=1e-12,
        lookahead_mismatches=0,
        lookahead_difference=0.0,
        first_lookahead=None,
        lookback_mismatches=0,
        lookback_difference=0.0,
        first_lookback=None,
    )


def test_lookback_counts_the_scored_bar_so_one_bar_short_fails():
    # A 5-bar momentum at row 9 reads rows 4 and 9: six bars. Five bars end at row 9 from row 5.
    prices = price_table()
    values = prices.to_numpy()
    report = check_causal(momentum, prices, cuts=CUTS, lookback=5)
    assert report.causal and report.bounded is False
    assert report.lookback_mismatches == len(CUTS) * len(ASSETS)
    assert report.lookback_difference == math.inf
    first = report.first_lookback
    assert (first.check, first.cut, first.row, first.asset) == ("lookback", 10, 9, "a")
    same(first.expected, values[9, 0] / values[4, 0] - 1)
    assert math.isnan(first.found)


def test_expanding_mean_passes_lookahead_and_fails_lookback():
    prices = price_table()
    values = prices.to_numpy()
    report = check_causal(lambda p: p.expanding().mean(), prices, cuts=CUTS, lookback=6)
    assert report.causal and report.lookahead_difference == 0.0
    assert report.bounded is False
    assert report.lookback_mismatches == len(CUTS) * len(ASSETS)
    first = report.first_lookback
    assert (first.check, first.cut, first.row, first.timestamp) == (
        "lookback",
        10,
        9,
        prices.index[9],
    )
    same(first.expected, values[:10, 0].mean())
    same(first.found, values[4:10, 0].mean())
    differences = [
        abs(values[:c].mean(axis=0) - values[c - 6 : c].mean(axis=0)).max() for c in CUTS
    ]
    assert report.lookback_difference == pytest.approx(max(differences), rel=1e-12)


def _ewm_mean(values, decay):
    weights = decay ** np.arange(len(values) - 1, -1, -1)
    return np.dot(weights, values) / weights.sum()


def test_exponentially_weighted_mean_needs_a_lookback_where_old_weights_are_negligible():
    # span=10 gives smoothing 2 / 11, so a bar k bars back weighs (9 / 11) ** k. Bars beyond a
    # lookback of L carry at most (9 / 11) ** L of the weight, which bounds the difference by
    # that share of the range of the prices.
    prices = price_table(n=400, seed=3)
    values = prices.to_numpy()
    decay = 9 / 11
    cuts = (200, 300)

    def ewm(p):
        return p.ewm(span=10).mean()

    short = check_causal(ewm, prices, cuts=cuts, lookback=30)
    assert short.causal and short.bounded is False
    assert short.lookback_mismatches == len(cuts) * len(ASSETS)
    first = short.first_lookback
    assert (first.cut, first.row, first.asset) == (200, 199, "a")
    same(first.expected, _ewm_mean(values[:200, 0], decay))
    same(first.found, _ewm_mean(values[170:200, 0], decay))

    long = check_causal(ewm, prices, cuts=cuts, lookback=150)
    assert long.causal and long.bounded
    bound = decay**150 * (values[:300].max() - values[:300].min())
    assert 0 < long.lookback_difference <= bound + 1e-12
    exact = check_causal(ewm, prices, cuts=cuts, lookback=150, rtol=0, atol=0)
    assert exact.causal and exact.bounded is False


@pytest.mark.parametrize(
    ("expected", "found", "rtol", "atol", "agree"),
    [
        (1.0, 1.0 + 0.9e-9, 1e-9, 0.0, True),
        (1.0, 1.0 + 1.1e-9, 1e-9, 0.0, False),
        # The relative tolerance is taken from the score computed from all the data.
        (2.0, 1.0, 0.6, 0.0, True),
        (1.0, 2.0, 0.6, 0.0, False),
        (0.0, 0.9e-12, 1e-9, 1e-12, True),
        (0.0, 1.1e-12, 1e-9, 1e-12, False),
    ],
    ids=[
        "within_rtol",
        "beyond_rtol",
        "rtol_of_expected",
        "not_rtol_of_found",
        "within_atol",
        "beyond_atol",
    ],
)
def test_tolerance_is_atol_plus_rtol_times_full_history_score(expected, found, rtol, atol, agree):
    prices = price_table()

    def compute(p):
        value = expected if len(p) == len(prices) else found
        return pd.DataFrame(value, index=p.index, columns=["a"])

    report = check_causal(compute, prices, cuts=(10,), rtol=rtol, atol=atol)
    assert report.causal is agree
    same(report.lookahead_difference, abs(found - expected))
    assert report.lookahead_mismatches == (0 if agree else 10)


@pytest.mark.parametrize("missing_in", ["truncated", "full"])
def test_score_missing_on_one_side_only_is_a_mismatch(missing_in):
    prices = price_table()
    prices.iloc[3, 2] = np.nan  # Missing on both sides: not a difference.

    def compute(p):
        scores = p.copy()
        if (len(p) < len(prices)) == (missing_in == "truncated"):
            scores.iloc[4, 1] = np.nan
        return scores

    report = check_causal(compute, prices, cuts=CUTS)
    assert not report.causal
    assert report.lookahead_mismatches == len(CUTS)
    assert report.lookahead_difference == math.inf
    first = report.first_lookahead
    assert (first.cut, first.row, first.asset) == (10, 4, "b")
    value = prices.iloc[4, 1]
    assert (first.expected, first.found) == pytest.approx(
        (math.nan, value) if missing_in == "full" else (value, math.nan), nan_ok=True
    )


def outcome(report):
    """The report as plain values, with missing scores as None so that equal reports compare."""
    firsts = [
        None
        if first is None
        else (first.check, first.cut, first.row, first.timestamp, first.asset)
        + tuple(None if math.isnan(v) else v for v in (first.expected, first.found))
        for first in (report.first_lookahead, report.first_lookback)
    ]
    return (
        report.causal,
        report.bounded,
        report.cuts,
        report.lookahead_mismatches,
        report.lookahead_difference,
        report.lookback_mismatches,
        report.lookback_difference,
        *firsts,
    )


@pytest.mark.parametrize("swap", [False, True], ids=["timestamp_asset", "asset_timestamp"])
def test_series_scores_in_either_level_order_match_wide_scores(swap):
    def to_long(scores):
        long = scores.stack()
        return long.swaplevel() if swap else long

    prices = price_table()
    peeking = LOOKAHEAD["next_return"][0]
    wide = check_causal(peeking, prices, cuts=CUTS, lookback=6)
    assert not wide.causal and wide.bounded is False
    long = check_causal(lambda p: to_long(peeking(p)), prices, cuts=CUTS, lookback=6)
    assert outcome(long) == outcome(wide)
    assert check_causal(lambda p: to_long(momentum(p)), prices, cuts=CUTS, lookback=6).bounded


def test_candles_and_long_tables_cut_whole_bars():
    prices = price_table()
    volume = prices * 0 + 1000.0
    candles = pd.concat({"close": prices, "volume": volume}, axis=1)
    report = check_causal(lambda c: momentum(c["close"]), candles, cuts=CUTS, lookback=6)
    assert (report.causal, report.bounded, report.bars) == (True, True, 40)

    long = pd.DataFrame({"close": prices.stack(), "volume": volume.stack()})
    sizes = []

    def rank(table):
        sizes.append(len(table))
        return table["close"].groupby(level=0).rank()

    # A cross-sectional rank changes if a cut splits a bar, keeping some of its assets only.
    report = check_causal(rank, long, cuts=CUTS, lookback=6)
    assert (report.causal, report.bounded, report.bars, report.cuts) == (True, True, 40, CUTS)
    assert sizes == [120, 30, 60, 90, 18, 18, 18]
    report = check_causal(lambda t: t["close"].groupby(level=1).shift(-1), long, cuts=CUTS)
    assert (report.first_lookahead.row, report.first_lookahead.asset) == (9, "a")
    assert report.lookahead_mismatches == len(CUTS) * len(ASSETS)

    close = prices.stack()  # A long Series works the same way.
    report = check_causal(
        lambda s: s / s.groupby(level=1).shift(5) - 1, close, cuts=CUTS, lookback=6
    )
    assert (report.causal, report.bounded, report.bars) == (True, True, 40)


def test_compute_gets_copies_of_the_bars_before_each_cut_and_the_lookback_windows():
    prices = price_table()
    original = prices.copy(deep=True)
    calls = []

    def mutating(p):
        calls.append((len(p), p.index[0], p.index[-1]))
        scores = momentum(p)
        p.iloc[:, 0] = -1.0  # Must change neither the data nor the later calls.
        return scores

    report = check_causal(mutating, prices, cuts=CUTS, lookback=6)
    assert report.causal and report.bounded
    assert_frame_equal(prices, original)
    t = prices.index
    assert calls == [
        (40, t[0], t[39]),
        (10, t[0], t[9]),
        (20, t[0], t[19]),
        (30, t[0], t[29]),
        (6, t[4], t[9]),
        (6, t[14], t[19]),
        (6, t[24], t[29]),
    ]


@pytest.mark.parametrize(
    ("bars", "lookback", "cuts"),
    [
        (400, None, (100, 200, 300)),
        (40, None, (10, 20, 30)),
        (40, 6, (14, 23, 31)),
        (300, 21, (90, 160, 230)),
        (3, None, (1, 2)),
        (2, None, (1,)),
        (2, 1, (1,)),
    ],
)
def test_default_cuts_spread_evenly_from_lookback_to_last_bar(bars, lookback, cuts):
    report = check_causal(lambda p: p, price_table(n=bars), lookback=lookback)
    assert report.cuts == cuts and report.causal


def test_explicit_cuts_are_sorted_and_deduplicated():
    report = check_causal(momentum, price_table(), cuts=[np.int64(30), 10, 30, 20])
    assert report.cuts == CUTS


def test_mismatch_timestamp_keeps_the_data_timezone():
    prices = price_table(tz="Europe/Berlin")
    report = check_causal(LOOKAHEAD["next_return"][0], prices, cuts=CUTS)
    assert report.first_lookahead.timestamp == prices.index[9]
    assert str(report.first_lookahead.timestamp.tz) == "Europe/Berlin"


def test_summary_names_each_outcome_and_the_first_mismatch():
    prices = price_table()
    values = prices.to_numpy()
    failed = check_causal(lambda p: p.expanding().mean(), prices, cuts=CUTS, lookback=6)
    largest = max(abs(values[:c].mean(axis=0) - values[c - 6 : c].mean(axis=0)).max() for c in CUTS)
    assert str(failed).splitlines() == [
        "Causality check of 40 bars at cuts 10, 20, 30 (rtol 1e-09, atol 1e-12)",
        "look-ahead: passed. No score before a cut changed when the bars from the cut on were "
        "removed (largest difference 0).",
        f"lookback: failed. 9 scores at the bar before a cut differed when computed from their "
        f"last 6 bars alone; largest difference {largest:.3g}.",
        f"  first: row 9 (2024-01-10 00:00:00), asset 'a', cut 10: {values[:10, 0].mean():.10g} "
        f"from all the data, {values[4:10, 0].mean():.10g} from the last 6 bars",
    ]
    peeking = check_causal(LOOKAHEAD["next_return"][0], prices, cuts=CUTS)
    assert str(peeking).splitlines()[1:] == [
        "look-ahead: failed. 9 scores before a cut changed when the bars from the cut on were "
        "removed; largest difference inf (a score present on one side only).",
        f"  first: row 9 (2024-01-10 00:00:00), asset 'a', cut 10: "
        f"{values[10, 0] / values[9, 0] - 1:.10g} from all the data, nan from the first 10 bars",
        "lookback: not checked. Pass lookback to check it.",
    ]


def test_assert_causal_returns_report_or_raises_with_the_summary():
    prices = price_table()
    report = assert_causal(momentum, prices, cuts=CUTS, lookback=6)
    assert report == check_causal(momentum, prices, cuts=CUTS, lookback=6)
    with pytest.raises(AssertionError, match=r"look-ahead: failed[\s\S]*first: row 9 "):
        assert_causal(LOOKAHEAD["next_return"][0], prices, cuts=CUTS)
    with pytest.raises(AssertionError, match=r"lookback: failed[\s\S]*first: row 9 "):
        assert_causal(lambda p: p.expanding().mean(), prices, cuts=CUTS, lookback=6)


@pytest.mark.parametrize(
    ("data", "error", "match"),
    [
        ([1, 2, 3], TypeError, "DataFrame or a Series"),
        (pd.DataFrame({"a": [1.0, 2.0]}), TypeError, "indexed by timestamps"),
        (price_table().iloc[::-1], ValueError, "sorted by time"),
        (pd.concat([price_table(), price_table()]), ValueError, "duplicate timestamps"),
        (price_table(n=1), ValueError, "at least two"),
        (
            price_table().set_axis(pd.DatetimeIndex([pd.NaT, *price_table().index[1:]])),
            ValueError,
            "NaT",
        ),
        (price_table().stack().swaplevel().sort_index(), ValueError, "sorted by time"),
        (
            price_table().set_axis(pd.MultiIndex.from_product([range(40), ["x"]])),
            TypeError,
            "one level",
        ),
        (
            price_table().set_axis(pd.MultiIndex.from_arrays([price_table().index] * 2)),
            TypeError,
            "one level",
        ),
    ],
    ids=[
        "list",
        "range_index",
        "unsorted",
        "duplicates",
        "one_bar",
        "nat",
        "long_unsorted",
        "no_time_level",
        "two_time_levels",
    ],
)
def test_invalid_data_is_rejected(data, error, match):
    with pytest.raises(error, match=match):
        check_causal(lambda p: p, data, cuts=(1,))


@pytest.mark.parametrize(
    ("options", "error", "match"),
    [
        ({"cuts": [0]}, ValueError, "out of range"),
        ({"cuts": [40]}, ValueError, "out of range"),
        ({"cuts": [-5]}, ValueError, "out of range"),
        ({"cuts": [10, 55]}, ValueError, "cut 55 is out of range"),
        ({"cuts": [1.5]}, TypeError, "whole number"),
        ({"cuts": [True]}, TypeError, "whole number"),
        ({"cuts": 10}, TypeError, "numbers of bars"),
        ({"cuts": "10"}, TypeError, "numbers of bars"),
        ({"cuts": []}, ValueError, "empty"),
        ({"cuts": [5], "lookback": 6}, ValueError, "fewer bars than lookback"),
        ({"lookback": 0}, ValueError, "at least 1"),
        ({"lookback": 2.0}, TypeError, "whole number"),
        ({"lookback": True}, TypeError, "whole number"),
        ({"lookback": 40}, ValueError, "only 40"),
        ({"rtol": -1e-9}, ValueError, "rtol must be finite"),
        ({"atol": math.nan}, ValueError, "atol must be finite"),
        ({"rtol": "1e-9"}, TypeError, "rtol must be a number"),
    ],
)
def test_invalid_options_are_rejected(options, error, match):
    with pytest.raises(error, match=match):
        check_causal(momentum, price_table(), **options)


def test_compute_must_be_callable():
    with pytest.raises(TypeError, match="callable"):
        check_causal(None, price_table())


@pytest.mark.parametrize(
    ("compute", "error", "match"),
    [
        (lambda p: p.to_numpy(), TypeError, "all 40 bars of data returned scores that evaluate"),
        (lambda p: p.reset_index(drop=True), TypeError, "DatetimeIndex"),
        (lambda p: p["a"], ValueError, "two-level"),
        (lambda p: p.astype(str).mask(p.notna(), "x"), ValueError, "numeric"),
        (lambda p: pd.concat([p, p], axis=1), ValueError, "duplicate asset"),
        (
            lambda p: p.set_axis(p.index + pd.Timedelta(1, "D")),
            ValueError,
            r"1 timestamps that are not among the bars it was given, the first at "
            r"2024-02-10 00:00:00\+00:00",
        ),
    ],
    ids=["array", "no_timestamps", "series_by_time", "text", "duplicate_assets", "off_the_bars"],
)
def test_scores_in_a_shape_evaluate_rejects_raise(compute, error, match):
    with pytest.raises(error, match=match):
        check_causal(compute, price_table(), cuts=CUTS)


def test_empty_rows_beyond_the_bars_given_are_ignored():
    prices = price_table()
    calendar = pd.date_range("2023-12-01", "2024-03-01", freq="D")
    report = check_causal(lambda p: momentum(p).reindex(calendar), prices, cuts=CUTS)
    assert report.causal


def test_error_raised_by_compute_names_the_call():
    prices = price_table()

    def needs_history(p):
        if len(p) < 15:
            raise RuntimeError("too short")
        return momentum(p)

    with pytest.raises(RuntimeError, match="too short") as raised:
        check_causal(needs_history, prices, cuts=CUTS)
    assert raised.value.__notes__ == [
        "alphatonic.check_causal: raised by compute on the first 10 of the 40 bars of data"
    ]


def test_checks_that_compare_no_score_raise():
    prices = price_table()
    with pytest.raises(ValueError, match="look-ahead check compared nothing"):
        check_causal(lambda p: p * np.nan, prices, cuts=CUTS)
    with pytest.raises(ValueError, match="look-ahead check compared nothing"):
        check_causal(lambda p: momentum(p, 25), prices, cuts=(10, 20))

    # Scores on every other bar from the first one given: bars 9, 19 and 29 have none.
    with pytest.raises(ValueError, match=r"lookback check compared nothing: .*\(9, 19, 29\)"):
        check_causal(lambda p: momentum(p).iloc[::2], prices, cuts=CUTS, lookback=6)
