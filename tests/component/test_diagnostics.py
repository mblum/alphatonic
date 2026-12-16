from math import floor, fsum, sqrt

import numpy as np
import pandas as pd
import pytest

from alphatonic import EvaluationConfig, evaluate
from alphatonic.diagnostics import concentration, data_quality
from tests.support import oracles
from tests.support.panels import market


def _lags(horizon, valid):
    """The main summary's default lag count, written out: max(h - 1, floor(4 (n / 100)^(2/9)))."""
    return max(horizon - 1, floor(4 * (valid / 100) ** (2 / 9)))


def _hourly(n=24 * 14, k=6, seed=7):
    factor, prices = market(n=n, k=k, seed=seed)
    hours = pd.date_range("2024-01-01", periods=n, freq="h", tz="UTC", name="timestamp")
    return factor.set_axis(hours), prices.set_axis(hours)


def _config(**options):
    return EvaluationConfig(
        **{
            "horizons": (1, 3),
            "min_assets": 3,
            "time_series": {
                "target": "return",
                "min_pairs": 3,
                "min_horizons": 1,
                "min_coverage": 0.5,
                "rolling_window": "20D",
                "rolling_step": "10D",
                "bootstrap_samples": 0,
            },
            **options,
        }
    )


def test_cross_sectional_concentration_top_share_ties_small_samples_and_signs_by_hand():
    january = pd.date_range("2024-01-01", periods=100, freq="h", tz="UTC")
    february = pd.date_range("2024-02-01", periods=100, freq="h", tz="UTC")
    march = pd.date_range("2024-03-01", periods=60, freq="h", tz="UTC")
    stamps = january.append(february).append(march)
    # Horizon 1: 250 valid ICs; three tie at the maximum, of which the top 1% takes two.
    # The last ten March timestamps have no IC and must not count.
    first = [0.01] * 100 + [0.02] * 97 + [0.5] * 3 + [-0.01] * 50 + [np.nan] * 10
    # Horizon 2: 99 valid ICs, too few for a top 1%; horizon 3: a negative sum; horizon 4: none.
    second = [0.01] * 99 + [np.nan] * 161
    third = [-0.01] * 100 + [np.nan] * 100 + [-0.03] + [np.nan] * 59
    fourth = [np.nan] * 260
    periods = pd.DataFrame(
        {
            "timestamp": np.tile(stamps, 4),
            "horizon": np.repeat([1, 2, 3, 4], len(stamps)),
            "spearman": first + second + third + fourth,
        }
    )
    table = concentration(periods, (4, 3, 2, 1)).set_index("horizon")
    assert table.analysis.eq("cs").all() and table.index.tolist() == [1, 2, 3, 4]

    one = table.loc[1]
    total = 100 * 0.01 + 97 * 0.02 + 3 * 0.5 - 50 * 0.01  # 3.94
    assert (one.n_periods, one.n_top, one.n_months) == (250, 2, 3)
    assert one["mean"] == pytest.approx(total / 250, rel=1e-12)
    assert one.mean_without_top == pytest.approx((total - 1.0) / 248, rel=1e-12)
    assert one.top_share == pytest.approx(1.0 / total, rel=1e-12)
    assert one.best_month == pd.Timestamp("2024-02-01", tz="UTC")
    assert one.best_month_share == pytest.approx((97 * 0.02 + 1.5) / total, rel=1e-12)
    assert (one.top_status, one.month_status) == ("valid", "valid")

    two = table.loc[2]
    assert (two.n_periods, two.n_top, two.top_status, two.month_status) == (
        99,
        0,
        "too_few_periods",
        "valid",
    )
    assert np.isnan(two.mean_without_top) and np.isnan(two.top_share)
    assert two.best_month == pd.Timestamp("2024-01-01", tz="UTC")
    assert two.best_month_share == pytest.approx(1, rel=1e-12)

    three = table.loc[3]
    assert (three.n_periods, three.n_top) == (101, 1)
    assert (three.top_status, three.month_status) == ("nonpositive_total", "nonpositive_total")
    # The mean without the top 1% (one -0.01) is defined; the shares of a negative sum are not.
    assert three.mean_without_top == pytest.approx((-1.03 + 0.01) / 100, rel=1e-12)
    assert np.isnan(three.top_share) and np.isnan(three.best_month_share)
    # The largest monthly sum is the least negative: March's single -0.03 against 100 x -0.01.
    assert three.best_month == pd.Timestamp("2024-03-01", tz="UTC")

    four = table.loc[4]
    assert (four.n_periods, four.n_months, four.top_status) == (0, 0, "no_valid_periods")
    assert np.isnan(four["mean"]) and pd.isna(four.best_month)


def test_time_series_concentration_uses_bar_contributions_that_add_up_to_the_mean_ic():
    factor, prices = market(n=130, k=5, seed=11)
    factor.iloc[::7, 1] = np.nan  # gaps: bars without a pair contribute nothing
    factor.iloc[:, 4] = 1.0  # a constant score: not eligible for the rank IC
    config = _config(horizons=(1,))
    result = evaluate(factor, prices, config)

    scores, values = factor.to_numpy(), prices.to_numpy()
    labels = oracles.returns(values, 1)
    mature = len(values) - 1  # the last bar's label ends outside the window
    eligible = [0, 1, 2, 3]
    contributions = np.zeros((mature, len(eligible)))
    paired = np.zeros(mature, dtype=bool)
    for column, asset in enumerate(eligible):
        rows = [
            t
            for t in range(mature)
            if np.isfinite(scores[t, asset]) and np.isfinite(labels[t, asset])
        ]
        paired[rows] = True
        u = oracles.ranks([scores[t, asset] for t in rows])
        v = oracles.ranks([labels[t, asset] for t in rows])
        n = len(rows)
        mu, mv = fsum(u) / n, fsum(v) / n
        su = sqrt(fsum((a - mu) ** 2 for a in u) / n)
        sv = sqrt(fsum((b - mv) ** 2 for b in v) / n)
        for t, a, b in zip(rows, u, v, strict=True):
            contributions[t, column] = (a - mu) / su * (b - mv) / sv / n
    bars = contributions.mean(axis=1)[paired]
    stamps = factor.index[:mature][paired]
    total = fsum(bars)

    assets = result.time_series.assets
    spearman = assets.loc[assets.method == "spearman"].set_index("asset").ic
    assert spearman.notna().tolist() == [True, True, True, True, False]
    row = result.concentration.set_index("analysis").loc["ts"]
    summary = result.time_series.summary
    ts_mean = summary.loc[summary.method == "spearman", "mean"].iloc[0]
    assert total > 0 and total == pytest.approx(ts_mean, rel=1e-10)
    assert row["mean"] == pytest.approx(total, rel=1e-10)
    assert (row.n_periods, row.n_top) == (len(bars), 1)
    assert row.mean_without_top == pytest.approx(total - max(bars), rel=1e-10)
    assert row.top_share == pytest.approx(max(bars) / total, rel=1e-10)
    months = {}
    for stamp, value in zip(stamps, bars, strict=True):
        months.setdefault((stamp.year, stamp.month), []).append(value)
    best = max(months, key=lambda key: fsum(months[key]))
    assert row.n_months == len(months) == 5
    assert row.best_month == pd.Timestamp(year=best[0], month=best[1], day=1, tz="UTC")
    assert row.best_month_share == pytest.approx(fsum(months[best]) / total, rel=1e-10)


def test_time_series_concentration_without_eligible_assets_is_missing_with_a_status(panel):
    factor, prices = panel
    result = evaluate(factor, prices, _config(time_series={"min_pairs": 1000}))
    rows = result.concentration.loc[result.concentration.analysis == "ts"]
    assert rows.top_status.eq("no_eligible_assets").all()
    assert rows.month_status.eq("no_eligible_assets").all()
    assert rows.n_periods.eq(0).all() and rows["mean"].isna().all()


def test_calendar_means_and_newey_west_standard_errors_by_hour_and_weekday():
    factor, prices = _hourly()
    result = evaluate(factor, prices, _config())
    table = result.calendar
    assert table.method.eq("spearman").all()
    assert table.horizon.unique().tolist() == [1, 3]
    for horizon in (1, 3):
        periods = result.periods.loc[result.periods.horizon == horizon]
        ic = periods.spearman.tolist()
        stamps = pd.DatetimeIndex(periods.timestamp)
        lags = _lags(horizon, sum(np.isfinite(ic)))
        cells = table.loc[table.horizon == horizon]
        # Fourteen days of hourly bars: 24 hours, then all 7 weekdays.
        assert cells.dimension.tolist() == ["hour"] * 24 + ["weekday"] * 7
        assert cells.value.tolist() == [*range(24), *range(7)]
        for row in cells.itertuples():
            keys = stamps.hour if row.dimension == "hour" else stamps.day_of_week
            masked = [v if key == row.value else np.nan for v, key in zip(ic, keys, strict=True)]
            valid = [v for v in masked if np.isfinite(v)]
            assert row.total_periods == sum(keys == row.value)
            assert row.n_periods == len(valid) and row.hac_lags == lags
            assert row.mean == pytest.approx(fsum(valid) / len(valid), rel=1e-12)
            if len(valid) > lags + 1:
                assert row.status == "valid"
                assert row.hac_se == pytest.approx(oracles.hac(masked, lags), rel=1e-10)
            else:
                assert row.status == "too_few_periods" and np.isnan(row.hac_se)


def test_calendar_lists_hours_only_for_bars_shorter_than_a_day_and_dimensions_that_vary(result):
    # Daily bars on every day of the week: weekdays only.
    assert result.calendar.dimension.unique().tolist() == ["weekday"]
    assert result.calendar.value.unique().tolist() == list(range(7))

    factor, prices = market(n=60, k=5)
    business = pd.bdate_range("2024-01-01", periods=60, tz="UTC", name="timestamp")
    weekdays = evaluate(factor.set_axis(business), prices.set_axis(business), _config()).calendar
    assert weekdays.value.unique().tolist() == [0, 1, 2, 3, 4]

    weekly = pd.date_range("2024-01-01", periods=60, freq="7D", tz="UTC", name="timestamp")
    single = evaluate(factor.set_axis(weekly), prices.set_axis(weekly), _config()).calendar
    assert single.empty and list(single) == list(result.calendar)


def test_group_ics_within_static_and_point_in_time_groups_match_scalar_oracles(panel):
    factor, prices = market(n=60, k=9, seed=3)
    assets = list(prices)
    static = {asset: "a" if j < 4 else "b" for j, asset in enumerate(assets)}
    static[assets[7]] = "c"  # a group of one asset never has an IC
    static[assets[8]] = None  # no label: in no group, still in the main IC
    moving = pd.DataFrame(
        [[static[a] for a in assets]] * len(prices), index=prices.index, columns=assets
    )
    moving.iloc[30:, 0] = "b"  # the asset moves from a to b halfway through
    config = _config(horizons=(1, 2))
    labels = {h: oracles.returns(prices.to_numpy(), h) for h in config.horizons}
    scores = factor.to_numpy()
    for groups in (static, moving):
        table = evaluate(factor, prices, config, groups=groups).groups
        assert table.group.unique().tolist() == ["a", "b", "c"]
        assert table.method.tolist() == ["spearman", "pearson"] * 6
        frame = moving if isinstance(groups, pd.DataFrame) else None
        for row in table.itertuples():
            ics = []
            for t in range(len(prices)):
                members = [
                    j
                    for j, a in enumerate(assets)
                    if (frame.iloc[t, j] if frame is not None else static[a]) == row.group
                ]
                x, y = scores[t, members], labels[row.horizon][t, members]
                pairs = np.isfinite(x) & np.isfinite(y)
                ics.append(oracles.correlation(x, y, row.method) if pairs.sum() >= 3 else np.nan)
            valid = [v for v in ics if np.isfinite(v)]
            assert row.total_periods == len(prices) and row.n_periods == len(valid)
            if row.group == "c":
                assert row.status == "insufficient_assets" and np.isnan(row.mean)
                continue
            lags = _lags(row.horizon, len(valid))
            assert row.hac_lags == lags and row.status == "valid"
            assert row.mean == pytest.approx(fsum(valid) / len(valid), rel=1e-10)
            assert row.hac_se == pytest.approx(oracles.hac(ics, lags), rel=1e-9)


def test_labels_are_compared_as_text_and_missing_labels_leave_an_asset_out(panel):
    factor, prices = panel
    assets = list(prices)
    groups = pd.Series({assets[0]: 1, assets[1]: "1", assets[2]: 1.0, assets[3]: np.nan})
    table = evaluate(factor, prices, _config(), groups=groups).groups
    # 1 and "1" are one group; 1.0 is "1.0"; the asset without a label is in no group.
    assert table.group.unique().tolist() == ["1", "1.0"]
    assert table.loc[table.group == "1.0", "status"].eq("insufficient_assets").all()


def test_regime_means_and_standard_errors_match_scalar_oracles(panel):
    factor, prices = panel
    regimes = pd.Series(["calm"] * 50 + ["volatile"] * 50, index=prices.index, dtype=object)
    regimes.iloc[[3, 40, 77]] = None  # timestamps without a label are in no regime
    result = evaluate(factor, prices, _config(), regimes=regimes)
    table = result.regimes
    assert table[["horizon", "regime"]].values.tolist() == [
        [1, "calm"],
        [1, "volatile"],
        [3, "calm"],
        [3, "volatile"],
    ]
    for row in table.itertuples():
        ic = result.periods.loc[result.periods.horizon == row.horizon, "spearman"].tolist()
        lags = _lags(row.horizon, sum(np.isfinite(ic)))
        masked = [v if r == row.regime else np.nan for v, r in zip(ic, regimes, strict=True)]
        valid = [v for v in masked if np.isfinite(v)]
        assert row.total_periods == sum(r == row.regime for r in regimes)
        assert row.n_periods == len(valid)
        assert row.hac_lags == lags and row.status == "valid"
        assert row.mean == pytest.approx(fsum(valid) / len(valid), rel=1e-12)
        assert row.hac_se == pytest.approx(oracles.hac(masked, lags), rel=1e-10)


def test_data_quality_counts_stale_runs_and_gaps_by_hand():
    nan = np.nan
    index = pd.date_range("2024-01-01", periods=10, freq="D", tz="UTC")
    prices = pd.DataFrame(
        {
            # Stale at rows 2, 3, 5 (across the gap at 4) and 9 (across the gap at 7-8).
            "A": [1, 2, 2, 2, nan, 2, 3, nan, nan, 3],
            "B": [nan, nan, 5, 6, 7, nan, nan, nan, nan, nan],  # listed late, delisted early
            "C": [nan] * 10,
            "D": [nan] * 5 + [4] + [nan] * 4,
            "E": [4.0] * 10,
        },
        index=index,
        dtype=float,
    )
    table = data_quality(prices).set_index("asset")
    assert table.n_bars.eq(10).all()
    assert table.n_priced.tolist() == [7, 3, 0, 1, 10]
    np.testing.assert_allclose(table.missing_fraction, [0.3, 0.7, 1.0, 0.9, 0.0], rtol=1e-12)
    np.testing.assert_allclose(table.stale_fraction, [4 / 6, 0.0, nan, nan, 1.0], rtol=1e-12)
    np.testing.assert_array_equal(table.longest_unchanged, [3, 0, nan, 0, 9])
    np.testing.assert_array_equal(table.longest_gap, [2, 0, nan, 0, 0])
    assert table.status.tolist() == ["valid", "valid", "no_prices", "single_price", "valid"]
    assert table.first_priced.tolist()[:2] == [index[0], index[2]]
    assert table.last_priced.tolist()[:2] == [index[9], index[4]]
    assert pd.isna(table.first_priced["C"]) and pd.isna(table.last_priced["C"])
    assert table.first_priced["D"] == table.last_priced["D"] == index[5]


def test_data_quality_covers_the_evaluation_window_only(panel):
    factor, prices = panel
    prices = prices.copy()
    prices.iloc[:20, 0] = np.nan  # before the window: not counted
    result = evaluate(factor, prices, _config(start=prices.index[20], end=prices.index[90]))
    table = result.data_quality.set_index("asset")
    assert table.index.tolist() == list(prices) and table.n_bars.eq(70).all()
    assert table.n_priced.eq(70).all() and table.first_priced.eq(prices.index[20]).all()


def test_diagnostics_leave_the_main_tables_unchanged(panel):
    factor, prices = panel
    regimes = pd.Series("all", index=prices.index)
    plain = evaluate(factor, prices, _config())
    labelled = evaluate(factor, prices, _config(), groups={a: "g" for a in prices}, regimes=regimes)
    pd.testing.assert_frame_equal(plain.periods, labelled.periods)
    pd.testing.assert_frame_equal(plain.summary, labelled.summary)
    assert plain.groups is None and plain.regimes is None
    # One group holding every asset reproduces the main IC; one regime holding every timestamp
    # reproduces its mean.
    spearman = plain.summary.loc[plain.summary.method == "spearman"].set_index("horizon")
    groups = labelled.groups.loc[labelled.groups.method == "spearman"].set_index("horizon")
    np.testing.assert_allclose(groups["mean"], spearman["mean"], rtol=1e-12)
    np.testing.assert_allclose(groups.hac_se, spearman.hac_se, rtol=1e-12)
    regime = labelled.regimes.set_index("horizon")
    np.testing.assert_allclose(regime["mean"], spearman["mean"], rtol=1e-12)
    np.testing.assert_allclose(regime.hac_se, spearman.hac_se, rtol=1e-12)
