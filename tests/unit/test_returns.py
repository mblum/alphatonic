import numpy as np
import pandas as pd
import pytest

from alphatonic.returns import (
    bar_beta,
    bar_volatility,
    forward_returns,
    label_endpoints,
    residual_returns,
    residual_volatility,
    scale_by_volatility,
)
from tests.support import oracles
from tests.support.assertions import same_numbers
from tests.support.oracles import returns, volatility


@pytest.mark.parametrize("h", [1, 3, 20])
@pytest.mark.parametrize("delay", [0, 2])
def test_forward_returns_irregular_grid_and_every_gap(h, delay):
    index = pd.to_datetime(
        ["2024-01-01", "2024-01-03", "2024-01-04", "2024-02-01", "2024-02-02", "2024-02-09"]
    )
    base = np.array([[10, 20], [11, 21], [9, 23], [12, 25], [14, 24], [16, 28]], float)
    for gap in range(-1, len(base)):
        prices = base.copy()
        if gap >= 0:
            prices[gap, 0] = np.nan
        actual = forward_returns(pd.DataFrame(prices, index=index), h, delay)
        same_numbers(actual, returns(prices, h, delay))
    endpoints = label_endpoints(index, h + delay)
    for i, stamp in enumerate(endpoints):
        assert pd.isna(stamp) if i + h + delay >= len(index) else stamp == index[i + h + delay]


def test_volatility_direct_exponential_weights_and_ex_ante():
    prices = pd.DataFrame({"a": [100.0, 110.0, 99.0, 108.9, 130.0, 120.0]})
    vol = bar_volatility(prices, span=3, min_bars=2)
    assert vol.iloc[:2].isna().all().all()
    observations = [0.1, -0.1, 0.1, 130 / 108.9 - 1, 120 / 130 - 1]
    for t in range(2, len(prices)):
        weights = 0.5 ** np.arange(t - 1, -1, -1)
        values = np.array(observations[:t])
        mean = np.dot(weights, values) / weights.sum()
        variance = np.dot(weights, (values - mean) ** 2) / (
            weights.sum() - np.dot(weights, weights) / weights.sum()
        )
        assert vol.iloc[t, 0] == pytest.approx(np.sqrt(variance))
    changed = prices.copy()
    changed.iloc[4:] *= 2
    same_numbers(bar_volatility(changed, 3, 2).iloc[:4], vol.iloc[:4])
    assert bar_volatility(prices * 0 + 100, 3, 2).isna().all().all()


def _weighted_std(values, decay):
    weights = decay ** np.arange(len(values) - 1, -1, -1)
    values = np.array(values)
    mean = np.dot(weights, values) / weights.sum()
    variance = np.dot(weights, (values - mean) ** 2) / (
        weights.sum() - np.dot(weights, weights) / weights.sum()
    )
    return np.sqrt(variance)


def test_volatility_limits_a_return_to_a_multiple_of_the_estimate_before_it():
    # Span 3: a return k rows back weighs 0.5 ** k. Returns of 0.1 and -0.1 give an estimate of
    # 0.1 * sqrt(2) at row 2, so with clip=2 the 50% return of row 3 counts as 0.2 * sqrt(2).
    prices = pd.DataFrame([100.0, 110.0, 99.0, 148.5, 163.35])
    limit = 0.2 * np.sqrt(2)
    clipped = bar_volatility(prices, span=3, min_bars=2, clip=2)[0]
    assert clipped[2] == pytest.approx(0.1 * np.sqrt(2))
    assert clipped[3] == pytest.approx(_weighted_std([0.1, -0.1, limit], 0.5))
    # Row 4's return of 0.1 is inside its own limit, and the earlier return stays limited.
    assert clipped[4] == pytest.approx(_weighted_std([0.1, -0.1, limit, 0.1], 0.5))
    unclipped = bar_volatility(prices, span=3, min_bars=2, clip=None)[0]
    assert unclipped[3] == pytest.approx(_weighted_std([0.1, -0.1, 0.5], 0.5))
    assert clipped[3] < unclipped[3]
    values = prices[0].to_numpy()
    assert clipped.to_numpy() == pytest.approx(volatility(values, 3, 2, 2), rel=1e-12, nan_ok=True)


def test_volatility_does_not_limit_a_return_without_an_estimate_before_it():
    # The 50% return comes second: no estimate exists at row 1, so it enters as it is.
    prices = pd.DataFrame([100.0, 110.0, 165.0, 181.5])
    vol = bar_volatility(prices, span=3, min_bars=2, clip=2)[0]
    assert vol[2] == pytest.approx(_weighted_std([0.1, 0.5], 0.5))
    assert vol[3] == pytest.approx(_weighted_std([0.1, 0.5, 0.1], 0.5))


def test_volatility_limit_follows_the_oracle_with_heavy_tails_gaps_and_unchanged_prices():
    rng = np.random.default_rng(8)
    returns = 0.01 * rng.standard_t(2, 300)
    returns[200:230] = 0
    returns[60] = 0.4  # far beyond five times any estimate before it
    prices = 100 * np.cumprod(1 + returns)
    prices[100:140] = np.nan
    vol = bar_volatility(pd.DataFrame(prices))[0].to_numpy()
    unclipped = bar_volatility(pd.DataFrame(prices), clip=None)[0].to_numpy()
    assert np.array_equal(np.isnan(vol), np.isnan(unclipped))
    assert np.nanmax(unclipped / vol) > 1.5  # the limit matters in this sample
    assert vol == pytest.approx(volatility(prices, 60, 20), rel=1e-9, nan_ok=True)
    assert unclipped == pytest.approx(volatility(prices, 60, 20, None), rel=1e-9, nan_ok=True)


def test_scaling_missing_zero_and_overflow():
    labels = pd.DataFrame([2.0, 3.0, np.nan, 1e308])
    vol = pd.DataFrame([0.5, 0.0, 1.0, 1e-300])
    same_numbers(scale_by_volatility(labels, vol, 4), [[2], [np.nan], [np.nan], [np.nan]])


# With span 9 a return k rows back weighs 0.8 ** k, and min_bars=2 needs the weight of two
# consecutive latest bars: 1 + 0.8 = 1.8. Five returns weigh 3.3616 at row 5; every row without
# a new moving return multiplies that by 0.8: 2.689, 2.151, then 1.721, which is too little.
MOVING = [100.0, 110.0, 99.0, 108.9, 130.0, 120.0]


def test_volatility_gap_carries_estimate_only_while_recent_returns_outweigh_it():
    prices = [*MOVING, np.nan, np.nan, np.nan, np.nan, 125.0, 120.0, 126.0]
    # Row 10 has a price but no return. Row 11 adds one: 3.3616 * 0.8**6 + 1 = 1.881.
    available = [False, False, True, True, True, True, True, True, False, False, False, True, True]
    vol = bar_volatility(pd.DataFrame(prices), span=9, min_bars=2)[0]
    assert vol.notna().tolist() == available
    assert vol[6] == vol[7] == vol[5]
    assert vol.to_numpy() == pytest.approx(volatility(prices, 9, 2), rel=1e-12, nan_ok=True)


def test_volatility_unchanged_prices_expire_like_a_gap():
    prices = [*MOVING, 120.0, 120.0, 120.0, 120.0, 126.0, 120.0]
    # The zero returns of rows 6 to 9 add no weight. Row 10 moves: 3.3616 * 0.8**5 + 1 = 2.102.
    available = [False, False, True, True, True, True, True, True, False, False, True, True]
    vol = bar_volatility(pd.DataFrame(prices), span=9, min_bars=2)[0]
    assert vol.notna().tolist() == available
    assert vol[7] < vol[6] < vol[5]  # the zeros are returns: they lower the estimate
    assert vol.to_numpy() == pytest.approx(volatility(prices, 9, 2), rel=1e-12, nan_ok=True)


def test_volatility_after_long_gap_needs_min_bars_new_returns():
    rng = np.random.default_rng(5)
    prices = 100 * np.cumprod(1 + rng.normal(0, 0.01, 400))
    prices[150:350] = np.nan
    vol = bar_volatility(pd.DataFrame(prices))[0]
    # Row 350 has the first price after the gap, so row 350 + k has seen k new returns. What
    # was seen before the gap weighs 30.5 * (59 / 61) ** 200, about 0.04: it cannot stand in
    # for one of the 20 returns the estimate needs.
    assert vol[149:172].notna().tolist() == [True] * 22 + [False]
    assert vol[172:370].isna().all()
    assert vol[370:].notna().all()
    assert vol.to_numpy() == pytest.approx(volatility(prices, 60, 20), rel=1e-9, nan_ok=True)


def test_volatility_without_gaps_or_unchanged_prices_starts_after_min_bars_returns():
    rng = np.random.default_rng(6)
    prices = 100 * np.cumprod(1 + rng.normal(0, 0.01, 90))
    vol = bar_volatility(pd.DataFrame(prices))[0]
    assert vol.notna().tolist() == [False] * 20 + [True] * 70
    assert vol.to_numpy() == pytest.approx(volatility(prices, 60, 20), rel=1e-9, nan_ok=True)


def test_volatility_overflow_masks():
    tiny = pd.DataFrame([1e-300, 1e300, 2e300])
    assert np.isnan(forward_returns(tiny, 1).iloc[0, 0])
    assert bar_volatility(tiny, 3, 2).isna().all().all()


# Benchmark returns 0.1, -0.1, 0.2, -0.1, 0.05 and asset returns 0.2, -0.1, 0.4, -0.1, 0.1. With
# span 3 a bar k rows back weighs 0.5 ** k. Row 2 has two pairs, so its weighted line is the line
# through them: slope 0.3 / 0.2 = 1.5. Row 3 adds (0.2, 0.4): the weighted means are 0.1 and
# 0.4 / 1.75, the weighted covariance 0.05 and the variance 0.03, so the slope is 5/3. Rows 4 and
# 5 work out to 167/101 and 19/12 in the same way.
BENCHMARK = [100.0, 110.0, 99.0, 118.8, 106.92, 112.266]
ASSET = [100.0, 120.0, 108.0, 151.2, 136.08, 149.688]


def _pair(asset, benchmark):
    index = pd.date_range("2024-01-01", periods=len(asset), freq="D", tz="UTC")
    return pd.DataFrame({"a": asset}, index=index), pd.Series(benchmark, index=index, name="b")


def test_beta_is_the_weighted_slope_known_at_each_bar_after_its_warm_up():
    prices, benchmark = _pair(ASSET, BENCHMARK)
    beta = bar_beta(prices, benchmark, span=3, min_bars=2)["a"]
    expected = [np.nan, np.nan, 1.5, 5 / 3, 167 / 101, 19 / 12]
    same_numbers(beta.to_numpy(), np.array(expected))
    # Ex ante: changing the last price changes only the last estimate.
    changed = prices.copy()
    changed.iloc[-1] *= 1.5
    same_numbers(bar_beta(changed, benchmark, 3, 2)["a"].iloc[:-1], beta.iloc[:-1])
    assert beta.to_numpy() == pytest.approx(
        oracles.beta(ASSET, BENCHMARK, 3, 2), rel=1e-12, nan_ok=True
    )


# Span 9 and min_bars=2, as for the volatility above: the pairs that moved need a weight of 1.8.
STILL = [*MOVING, 120.0, 120.0, 120.0, 120.0, 126.0, 120.0]
GAP = [*MOVING, np.nan, np.nan, np.nan, np.nan, 125.0, 120.0, 126.0]
OTHER = [100.0, 104.0, 101.0, 107.0, 115.0, 112.0, 118.0, 113.0, 119.0, 116.0, 121.0, 117.0, 123.0]


@pytest.mark.parametrize(
    ("asset", "benchmark", "available"),
    [
        # The benchmark is unchanged on rows 6 to 9: those pairs add no weight, as in
        # test_volatility_unchanged_prices_expire_like_a_gap.
        (OTHER[:12], STILL, [0, 0, 1, 1, 1, 1, 1, 1, 0, 0, 1, 1]),
        # The asset is unchanged instead: the same rule.
        (STILL, OTHER[:12], [0, 0, 1, 1, 1, 1, 1, 1, 0, 0, 1, 1]),
        # The asset has no prices on rows 6 to 9: no pairs on rows 6 to 10, as in
        # test_volatility_gap_carries_estimate_only_while_recent_returns_outweigh_it.
        (GAP, OTHER, [0, 0, 1, 1, 1, 1, 1, 1, 0, 0, 0, 1, 1]),
        # The benchmark has the gap: the same.
        (OTHER, GAP, [0, 0, 1, 1, 1, 1, 1, 1, 0, 0, 0, 1, 1]),
    ],
    ids=["unchanged-benchmark", "unchanged-asset", "asset-gap", "benchmark-gap"],
)
def test_beta_needs_recent_pairs_that_both_moved(asset, benchmark, available):
    prices, market = _pair(asset, benchmark)
    beta = bar_beta(prices, market, span=9, min_bars=2)["a"].to_numpy()
    assert np.isfinite(beta).astype(int).tolist() == available
    assert beta == pytest.approx(oracles.beta(asset, benchmark, 9, 2), rel=1e-12, nan_ok=True)
    if np.isnan(asset[6]) or np.isnan(benchmark[6]):
        # No new pair: the estimate carries forward (to rounding in the weights' update).
        assert beta[6] == pytest.approx(beta[5], rel=1e-12)
        assert beta[7] == pytest.approx(beta[5], rel=1e-12)
    else:
        assert beta[6] != beta[5]  # a pair that did not move still enters the estimate


def test_beta_follows_the_oracle_with_heavy_tails_gaps_and_unchanged_prices():
    rng = np.random.default_rng(12)
    market = 0.01 * rng.standard_t(3, 400)
    market[150:170] = 0
    asset = 1.3 * market + 0.01 * rng.standard_t(3, 400)
    asset[250:270] = 0
    benchmark = 100 * np.cumprod(1 + market)
    benchmark[300:350] = np.nan  # longer than the estimate carries forward
    prices = 100 * np.cumprod(1 + asset)
    prices[60:65] = np.nan
    frame, series = _pair(prices, benchmark)
    beta = bar_beta(frame, series)["a"].to_numpy()
    assert np.isnan(beta[:40]).all() and np.isfinite(beta[40:300]).all()
    assert np.isnan(beta[350:]).any()
    assert beta == pytest.approx(oracles.beta(prices, benchmark, 120, 40), rel=1e-9, nan_ok=True)


def test_benchmark_among_the_assets_has_beta_one_and_a_residual_of_exactly_zero():
    rng = np.random.default_rng(3)
    benchmark = 100 * np.cumprod(1 + 0.01 * rng.standard_normal(150))
    benchmark[70:75] = np.nan
    prices, market = _pair(benchmark, benchmark)
    beta = bar_beta(prices, market)
    assert beta["a"].notna().sum() > 50
    assert (beta["a"].dropna() == 1.0).all()
    labels = forward_returns(prices, 5, 1)
    residual = residual_returns(labels, forward_returns(market.to_frame(), 5, 1)["b"], beta)
    assert residual["a"].notna().sum() > 50 and (residual["a"].dropna() == 0.0).all()
    # Its one-bar residuals are all zero, so their volatility has no estimate.
    assert residual_volatility(prices, market, beta).isna().all().all()


def test_residual_returns_are_missing_where_any_input_is():
    returns = pd.DataFrame({"a": [0.1, 0.2, np.nan, 0.4, 0.5, 1e308]})
    benchmark = pd.Series([0.05, np.nan, 0.1, 0.2, 0.0, -1e308])
    beta = pd.DataFrame({"a": [2.0, 1.0, 1.0, np.nan, 3.0, 10.0]})
    same_numbers(
        residual_returns(returns, benchmark, beta).to_numpy(),
        np.array([[0.0], [np.nan], [np.nan], [np.nan], [0.5], [np.nan]]),
    )


def test_residual_volatility_uses_the_beta_known_before_each_bar():
    # Residuals of the example above: row 3 is 0.4 - 1.5 * 0.2 = 0.1 and row 4 is
    # -0.1 - 5/3 * -0.1 = 1/15; row 2 has none, because row 1 has no beta. Two values weighted
    # 0.5 and 1 have the unbiased weighted standard deviation |difference| / sqrt(2).
    prices, benchmark = _pair(ASSET, BENCHMARK)
    beta = bar_beta(prices, benchmark, span=3, min_bars=2)
    vol = residual_volatility(prices, benchmark, beta, span=3, min_bars=2)["a"].to_numpy()
    assert np.isnan(vol[:4]).all()
    assert vol[4] == pytest.approx((0.1 - 1 / 15) / np.sqrt(2), rel=1e-12)
    expected = oracles.residual_volatility(ASSET, BENCHMARK, beta["a"].tolist(), 3, 2)
    assert vol == pytest.approx(expected, rel=1e-12, nan_ok=True)
    # The residual target of row 4 over one bar: 0.1 - 167/101 * 0.05 = 7/404, in units of vol.
    label = residual_returns(
        forward_returns(prices, 1), forward_returns(benchmark.to_frame(), 1)["b"], beta
    )
    scaled = scale_by_volatility(label, pd.DataFrame({"a": vol}, index=label.index), 1)["a"]
    assert label["a"].iloc[4] == pytest.approx(7 / 404, rel=1e-12)
    assert scaled.iloc[4] == pytest.approx(52.5 * np.sqrt(2) / 101, rel=1e-12)
