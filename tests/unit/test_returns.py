import numpy as np
import pandas as pd
import pytest

from alphatonic.returns import bar_volatility, forward_returns, label_endpoints, scale_by_volatility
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
