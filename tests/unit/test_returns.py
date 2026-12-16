import numpy as np
import pandas as pd
import pytest

from alphatonic.returns import bar_volatility, forward_returns, label_endpoints, scale_by_volatility
from tests.support.assertions import same_numbers
from tests.support.oracles import returns, total_returns, volatility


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


# Total returns. A cash flow at row k is what a long receives over the bar from row k - 1 to row
# k, as a fraction of the price at row k - 1, so the one-bar total return at row k is
# p[k] / p[k-1] - 1 + c[k]. The expected labels below are worked out by hand.
SWINGS = [100.0, 110.0, 99.0, 108.9]  # price returns of +10%, -10% and +10%


def _frame(*columns):
    index = pd.date_range("2024-01-01", periods=len(columns[0]), freq="8h", tz="UTC")
    return pd.DataFrame(np.column_stack(columns), index=index, columns=list("ab")[: len(columns)])


def test_total_returns_compound_funding_received_and_paid():
    # Row 0's cash flow belongs to a bar before the table, so no label needs it.
    prices, flows = _frame(SWINGS), _frame([np.nan, 0.01, -0.02, 0.005])
    one = forward_returns(prices, 1, cash_flows=flows)["a"]
    # 0.10 + 0.01, -0.10 - 0.02, 0.10 + 0.005
    assert one.to_numpy() == pytest.approx([0.11, -0.12, 0.105, np.nan], rel=1e-12, nan_ok=True)
    two = forward_returns(prices, 2, cash_flows=flows)["a"]
    # 1.11 * 0.88 = 0.9768 and 0.88 * 1.105 = 0.9724
    assert two.to_numpy() == pytest.approx([-0.0232, -0.0276, np.nan, np.nan], nan_ok=True)
    three = forward_returns(prices, 3, cash_flows=flows)["a"]
    # 0.9768 * 1.105 = 1.079364
    assert three.iloc[0] == pytest.approx(0.079364, rel=1e-12)
    assert three.iloc[1:].isna().all()


def test_total_returns_add_a_dividend_back_on_its_ex_date():
    # The price falls 1% on the ex-date of a dividend of 1.53, which is 3% of the previous 51.
    prices = _frame([50.0, 51.0, 50.49, 51.4998])
    flows = _frame([0.0, 0.0, 1.53 / 51, 0.0])
    one = forward_returns(prices, 1, cash_flows=flows)["a"]
    # 2%, then -1% + 3% = 2%, then 2%: the holder's wealth grows 2% a bar.
    assert one.iloc[:3].to_numpy() == pytest.approx([0.02, 0.02, 0.02], rel=1e-12)
    assert forward_returns(prices, 2, cash_flows=flows)["a"].iloc[0] == pytest.approx(0.0404)
    assert forward_returns(prices, 3, cash_flows=flows)["a"].iloc[0] == pytest.approx(0.061208)
    # The price return alone sees the ex-date drop: 50.49 / 50 - 1.
    assert forward_returns(prices, 2)["a"].iloc[0] == pytest.approx(0.0098)


def test_total_returns_after_a_delay_start_later_and_need_the_delay_bars_cash_flows():
    prices, flows = _frame(SWINGS), _frame([0.0, 0.01, -0.02, 0.005])
    delayed = forward_returns(prices, 1, delay=1, cash_flows=flows)["a"]
    assert delayed.to_numpy() == pytest.approx([-0.12, 0.105, np.nan, np.nan], nan_ok=True)
    # Row 0's label is the return of the bar ending at row 2, but its path crosses row 1 too.
    unknown = _frame([0.0, np.nan, -0.02, 0.005])
    delayed = forward_returns(prices, 1, delay=1, cash_flows=unknown)["a"]
    assert delayed.to_numpy() == pytest.approx([np.nan, 0.105, np.nan, np.nan], nan_ok=True)


@pytest.mark.parametrize(
    ("horizon", "delay", "missing"),
    # An unknown cash flow at row 3 removes the labels whose path crosses the bar from row 2 to
    # row 3: those of rows 3 - delay - horizon through 2.
    [(1, 0, [2]), (2, 0, [1, 2]), (1, 2, [0, 1, 2]), (2, 1, [0, 1, 2])],
)
def test_unknown_cash_flow_breaks_every_path_across_its_bar(horizon, delay, missing):
    prices = _frame([100.0, 101, 102, 103, 104, 105, 106, 107])
    flows = _frame([0.0, 0.001, -0.001, np.nan, 0.002, 0, -0.003, 0.001])
    labels = forward_returns(prices, horizon, delay, cash_flows=flows)["a"]
    ends = range(len(prices) - horizon - delay)
    assert [t for t in ends if np.isnan(labels.iloc[t])] == missing
    same_numbers(
        labels.to_frame(), total_returns(prices.to_numpy(), flows.to_numpy(), horizon, delay)
    )


def test_total_returns_follow_price_gaps_and_ignore_cash_flows_on_unpriced_rows():
    prices = _frame([100.0, 101, np.nan, 103, 104, 105])
    flows = _frame([0.0, 0.001, 0.5, -0.002, 0.001, 0.0])
    labels = forward_returns(prices, 2, cash_flows=flows)["a"]
    # Every path from rows 0 to 2 crosses the missing price; row 3's path is 103, 104, 105.
    assert labels.iloc[:3].isna().all()
    assert labels.iloc[3] == pytest.approx((104 / 103 + 0.001) * (105 / 104) - 1, rel=1e-12)


@pytest.mark.parametrize("horizon", [1, 3, 20, 37])
@pytest.mark.parametrize("delay", [0, 2])
def test_total_returns_match_the_oracle_with_gaps_and_unknown_cash_flows(horizon, delay):
    rng = np.random.default_rng(11)
    prices = 100 * np.cumprod(1 + rng.normal(0, 0.02, (120, 3)), axis=0)
    flows = rng.normal(0, 0.002, (120, 3))
    prices[[30, 31, 90], [0, 0, 2]] = np.nan
    flows[[10, 60, 61], [1, 1, 2]] = np.nan
    index = pd.date_range("2024-01-01", periods=120, freq="h", tz="UTC")
    actual = forward_returns(
        pd.DataFrame(prices, index=index),
        horizon,
        delay,
        cash_flows=pd.DataFrame(flows, index=index),
    )
    same_numbers(actual, total_returns(prices, flows, horizon, delay))


def test_zero_cash_flows_give_the_price_return_bit_for_bit():
    rng = np.random.default_rng(12)
    prices = pd.DataFrame(100 * np.cumprod(1 + rng.normal(0, 0.02, (80, 4)), axis=0))
    prices.iloc[20:23, 1] = np.nan
    zero = prices * 0 + 0.0
    zero.iloc[20:23, 1] = 0.0  # a known zero on a row without a price changes nothing either
    for horizon in (1, 5, 24):
        for delay in (0, 3):
            expected = forward_returns(prices, horizon, delay)
            actual = forward_returns(prices, horizon, delay, cash_flows=zero)
            assert actual.equals(expected)
    assert bar_volatility(prices, 9, 3, cash_flows=zero).equals(bar_volatility(prices, 9, 3))


def test_cash_flows_missing_rows_or_columns_are_unknown():
    prices = _frame(SWINGS, SWINGS)
    flows = _frame([0.0, 0.01, -0.02, 0.005]).drop(index=prices.index[2])  # no column b
    labels = forward_returns(prices, 1, cash_flows=flows)
    # Row 2's cash flow is unknown, so only the label across the bar ending there is missing.
    assert labels["a"].to_numpy() == pytest.approx([0.11, np.nan, 0.105, np.nan], nan_ok=True)
    assert labels["b"].isna().all()


def test_volatility_of_total_returns_follows_the_oracle_and_ignores_a_dividend_drop():
    rng = np.random.default_rng(13)
    moves = rng.normal(0, 0.01, 200)
    moves[100] = -0.055  # the ex-date: the price drops by about the dividend
    prices = 100 * np.cumprod(1 + moves)
    flows = np.zeros(200)
    flows[100] = 0.06  # a dividend of 6% of the previous price
    flows[150] = np.nan  # unknown: no return on that bar, as with a gap
    total = bar_volatility(pd.DataFrame(prices), cash_flows=pd.DataFrame(flows))[0].to_numpy()
    expected = volatility(prices, 60, 20, flows=flows)
    assert total == pytest.approx(expected, rel=1e-9, nan_ok=True)
    price = bar_volatility(pd.DataFrame(prices))[0].to_numpy()
    assert np.array_equal(price[:100], total[:100], equal_nan=True)  # zero cash flows so far
    # The price-return estimate counts the 5.5% drop, about six standard deviations (it enters
    # limited to five), and rises by a third; the total return of that bar is only 0.5%.
    assert price[100] > 1.3 * total[100]
    assert total[100] < total[99]
    # The bar with an unknown cash flow adds no return: the estimate carries over it.
    assert total[150] == total[149]
