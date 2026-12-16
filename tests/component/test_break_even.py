import numpy as np
import pandas as pd
import pytest

from alphatonic import EvaluationConfig, evaluate
from alphatonic.break_even import COLUMNS, evaluate_break_even, rank_weights
from tests.support import oracles

INDEX = pd.date_range("2024-01-01", periods=6, freq="D", tz="UTC", name="timestamp")
ASSETS = list("ABCD")
# One-bar returns from each row to the next, chosen by hand; prices start at 100.
STEPS = np.array(
    [
        [0.10, -0.10, 0.05, 0.00],
        [0.08, -0.08, 0.00, 0.16],
        [-0.04, 0.04, 0.08, 0.08],
        [0.00, 0.00, 0.16, -0.08],
        [0.04, 0.00, 0.00, -0.04],
    ]
)
# Rank weights by hand: row 0 is (-3, -1, 1, 3) / 8, row 1 its reverse, rows 2 and 3 tie A and B
# at rank 1.5, so (-2, -2, 1, 3) / 8, and row 4 is constant, which forms no cohort.
SCORES = np.array(
    [
        [1.0, 2, 3, 4],
        [4, 3, 2, 1],
        [1, 1, 2, 3],
        [1, 1, 2, 3],
        [5, 5, 5, 5],
        [np.nan] * 4,
    ]
)
STATISTICS = [
    "mean_gross_return",
    "mean_turnover",
    "mean_exposure",
    "break_even_bps",
    "hac_se",
    "hac_z",
    "hac_p_value",
]


def frames(scores=SCORES, steps=STEPS):
    prices = 100 * np.vstack([np.ones(steps.shape[1]), np.cumprod(1 + steps, axis=0)])
    index = INDEX[: len(prices)] if len(prices) <= len(INDEX) else pd.RangeIndex(len(prices))
    columns = ASSETS[: steps.shape[1]]
    return (
        pd.DataFrame(scores, index=index, columns=columns),
        pd.DataFrame(prices, index=index, columns=columns),
    )


def direct(scores, prices, volatility, **options):
    """The table for given scores, prices and volatility, with labels from the oracle."""
    config = EvaluationConfig(**{"min_assets": 3, "hac_lags": 2, **options})
    labels = {
        h: pd.DataFrame(
            oracles.returns(prices.to_numpy(), h, config.delay),
            index=prices.index,
            columns=prices.columns,
        )
        for h in config.horizons
    }
    return evaluate_break_even(scores, prices, labels, volatility, config)


def row(table, scope, horizon=1, asset=None):
    selected = table.loc[(table.scope == scope) & (table.horizon == horizon)]
    if asset is not None:
        selected = selected.loc[selected.asset == asset]
    assert len(selected) == 1
    return selected.iloc[0]


def test_rank_weights_are_dollar_neutral_unit_gross_and_share_ties():
    scores = np.array([[1.0, 1, 2, 3], [5, 5, 5, 5], [1, 2, np.nan, np.nan], [3, 1, 2, np.nan]])
    weights, formed = rank_weights(scores, np.isfinite(scores), 3)
    np.testing.assert_array_equal(formed, [True, False, False, True])
    np.testing.assert_allclose(weights[0], [-0.25, -0.25, 0.125, 0.375], rtol=0, atol=1e-15)
    np.testing.assert_array_equal(weights[1:3], 0.0)
    np.testing.assert_allclose(weights[3], [0.5, -0.5, 0, 0], rtol=0, atol=1e-15)


@pytest.mark.parametrize(
    ("horizon", "delay", "gross", "turnover", "exposure", "held"),
    [
        # W_t = w_t. Bar 4 holds nothing: its cohort is constant, so the book is sold.
        (1, 0, [-0.04, 0.04, -0.01, 0], [2, 2, 0, 1], [1, 1, 1, 0], 3),
        # W_2 = (w_1 + w_2) / 2 = (1, -1, 0, 0) / 16 and W_3 = w_2; trades (w_t - w_{t-2}) / 2.
        (2, 0, [-0.005, -0.01], [0.125, 1], [0.125, 1], 2),
        # The book formed at t earns the return from t + 1 to t + 2.
        (1, 1, [-0.05, -0.01, -0.025], [2, 2, 0], [1, 1, 1], 3),
    ],
    ids=["h1-delay0", "h2-delay0", "h1-delay1"],
)
def test_cross_sectional_book_by_hand(config, horizon, delay, gross, turnover, exposure, held):
    factor, prices = frames()
    config = config.model_copy(update={"horizons": (horizon,), "delay": delay})
    table = evaluate(factor, prices, config).break_even
    assert list(table) == COLUMNS
    cs = row(table, "cs", horizon)
    n = len(gross)
    assert (cs.n_bars, cs.n_held, cs.hac_lags, cs.status) == (n, held, 2, "valid")
    assert cs.mean_gross_return == pytest.approx(sum(gross) / n, rel=1e-12)
    assert cs.mean_turnover == pytest.approx(sum(turnover) / n, rel=1e-12)
    assert cs.mean_exposure == pytest.approx(sum(exposure) / n, rel=1e-12)
    assert cs.break_even_bps == pytest.approx(1e4 * sum(gross) / sum(turnover), rel=1e-12)
    if n > 3:  # two lags need more than three bars
        se = oracles.hac(gross, 2)
        assert cs.hac_se == pytest.approx(se, rel=1e-12)
        assert cs.hac_z == pytest.approx(sum(gross) / n / se, rel=1e-12)
    else:
        assert np.isnan(cs[["hac_se", "hac_z", "hac_p_value"]].astype(float)).all()
    # Twenty bars of returns are needed for a volatility estimate, so no asset has a position.
    assert row(table, "ts", horizon).status == "no_position"
    assert table.loc[table.scope == "asset", "status"].eq("no_volatility").all()


def test_time_series_positions_by_hand():
    factor, prices = frames()
    sigma = pd.DataFrame(np.tile([0.02, 0.04, 0.05, 0.08], (6, 1)), index=INDEX, columns=ASSETS)
    table = direct(factor, prices, sigma, horizons=(1,))
    # Positions score / volatility: A (50, 200, 50, 50, 250), B (50, 75, 25, 25, 125),
    # C (60, 40, 40, 40, 100), D (50, 12.5, 37.5, 37.5, 62.5), held on bars 1 to 4.
    expected = {
        "A": ([16, -2, 0, 10], [150, 150, 0, 200], [200, 50, 50, 250]),
        "B": ([-6, 1, 0, 0], [25, 50, 0, 100], [75, 25, 25, 125]),
        "C": ([0, 3.2, 6.4, 0], [20, 0, 0, 60], [40, 40, 40, 100]),
        "D": ([2, 3, -3, -2.5], [37.5, 25, 0, 25], [12.5, 37.5, 37.5, 62.5]),
    }
    for asset, (gross, turnover, exposure) in expected.items():
        got = row(table, "asset", asset=asset)
        assert (got.n_bars, got.n_held, got.status) == (4, 4, "valid")
        assert got.mean_gross_return == pytest.approx(sum(gross) / 4, rel=1e-12)
        assert got.mean_turnover == pytest.approx(sum(turnover) / 4, rel=1e-12)
        assert got.mean_exposure == pytest.approx(sum(exposure) / 4, rel=1e-12)
        assert got.break_even_bps == pytest.approx(1e4 * sum(gross) / sum(turnover), rel=1e-12)
        assert got.hac_z == pytest.approx(sum(gross) / 4 / oracles.hac(gross, 2), rel=1e-12)
    pooled = row(table, "ts")
    # Notional-weighted: the sums over all assets and bars, 28.1 / 842.5.
    assert pooled.break_even_bps == pytest.approx(1e4 * 28.1 / 842.5, rel=1e-12)
    assert pooled.mean_gross_return == pytest.approx(28.1 / 4, rel=1e-12)
    assert pooled.mean_turnover == pytest.approx(842.5 / 4, rel=1e-12)
    assert pooled.mean_exposure == pytest.approx(1170 / 4, rel=1e-12)
    assert pooled.hac_z == pytest.approx(28.1 / 4 / oracles.hac([12, 5.2, 3.4, 7.5], 2), rel=1e-12)


def oracle_rows(factor, prices, config):
    """Every row of the break-even table from the scalar oracles."""
    values = prices.to_numpy()
    sigma = np.column_stack(
        [oracles.volatility(c, config.vol_span, config.vol_min_bars) for c in values.T]
    )
    expected = {}
    for horizon in config.horizons:
        bars = oracles.break_even_bars(
            factor.to_numpy(), values, sigma, horizon, config.delay, config.min_assets
        )

        def summary(entries, h=horizon):
            gross, turnover, exposure, held = map(list, zip(*entries, strict=True))
            return oracles.break_even_summary(gross, turnover, exposure, held, h, config.hac_lags)

        def pooled(rows):
            return [
                (
                    sum(e[0] for e in entries),
                    sum(e[1] for e in entries),
                    sum(e[2] for e in entries),
                    any(e[3] for e in entries),
                )
                for entries in rows
            ]

        expected["cs", horizon, None] = summary(pooled(bars["cs"]))
        expected["ts", horizon, None] = summary(pooled(bars["ts"]))
        for j, asset in enumerate(factor.columns):
            expected["asset", horizon, asset] = summary([entries[j] for entries in bars["ts"]])
    return expected


@pytest.mark.parametrize("delay", [0, 1])
@pytest.mark.parametrize("hac_lags", [None, 2])
def test_table_matches_scalar_oracle_with_gaps_ties_and_missing_scores(
    panel, config, delay, hac_lags
):
    factor, prices = (frame.iloc[:60].copy() for frame in panel)
    prices.iloc[30:32, 1] = np.nan  # a gap: no cohort holds the asset across it
    factor.iloc[10:20, 3] = factor.iloc[10:20, 2]  # ties
    factor.iloc[40] = 0.5  # a constant cohort
    factor.iloc[45:52, 4] = np.nan  # missing scores
    config = config.model_copy(update={"delay": delay, "hac_lags": hac_lags})
    table = evaluate(factor, prices, config).break_even
    expected = oracle_rows(factor, prices, config)
    assert len(table) == len(expected)
    for got in table.to_dict("records"):
        key = (got["scope"], got["horizon"], None if got["scope"] != "asset" else got["asset"])
        want = expected[key]
        assert got["status"] == "valid", key
        for name in ("n_bars", "n_held", "hac_lags"):
            assert got[name] == want[name], (key, name)
        for name in STATISTICS:
            np.testing.assert_allclose(got[name], want[name], rtol=1e-11, atol=0, err_msg=name)


def test_scale_sign_and_monotone_transforms(panel, config):
    factor, prices = panel
    base = evaluate(factor, prices, config).break_even
    portfolio = ["n_bars", "n_held", "hac_lags", "break_even_bps", "hac_z", "hac_p_value"]
    units = ["mean_gross_return", "mean_turnover", "mean_exposure", "hac_se"]
    for scale in (1e100, 1e-100, 3.7):
        scaled = evaluate(factor * scale, prices, config).break_even
        for name in portfolio:
            np.testing.assert_allclose(scaled[name], base[name], rtol=1e-12, err_msg=name)
        cs = (base.scope == "cs").to_numpy()
        for name in units:
            # Rank weights do not see the scale; positions in units of score / volatility do.
            factor_of = np.where(cs, 1.0, scale)
            np.testing.assert_allclose(
                scaled[name], base[name] * factor_of, rtol=1e-12, err_msg=name
            )
    # A strictly increasing transform keeps the ranks, so the cross-sectional rows stay the same.
    transformed = evaluate(np.exp(factor), prices, config).break_even
    pd.testing.assert_frame_equal(
        transformed.loc[transformed.scope == "cs"], base.loc[base.scope == "cs"], rtol=1e-12
    )
    # Reversed scores reverse the gross return and trade as much: the break-even cost changes sign.
    flipped = evaluate(-factor, prices, config).break_even
    for name in ("mean_gross_return", "break_even_bps", "hac_z"):
        np.testing.assert_allclose(flipped[name], -base[name], rtol=1e-12, err_msg=name)
    for name in ("mean_turnover", "mean_exposure", "hac_p_value"):
        np.testing.assert_allclose(flipped[name], base[name], rtol=1e-12, err_msg=name)
    # Each asset's row ignores the asset's own scale; the pooled row weighs assets by notional.
    per_asset = evaluate(factor * [1, 10, 100, 0.1, 0.01], prices, config).break_even
    assets = (base.scope == "asset").to_numpy()
    np.testing.assert_allclose(
        per_asset.break_even_bps[assets], base.break_even_bps[assets], rtol=1e-12
    )
    assert not np.allclose(
        per_asset.break_even_bps[base.scope == "ts"], base.break_even_bps[base.scope == "ts"]
    )


def constant_volatility(prices, value=0.01):
    return pd.DataFrame(value, index=prices.index, columns=prices.columns)


def unavailable(got):
    return np.isnan(got[STATISTICS].astype(float)).all()


def steps(bars, assets=4, seed=0):
    return 0.01 * np.random.default_rng(seed).normal(size=(bars - 1, assets))


def test_too_short_window_has_no_bars():
    scores = np.random.default_rng(1).normal(size=(5, 4))
    factor, prices = frames(scores, steps(5))
    table = direct(factor, prices, constant_volatility(prices), horizons=(2, 3))
    # Bars 2 to 5 - 1 - 2 hold one bar at horizon 2; horizon 3 has none.
    assert table.loc[table.horizon == 2, "n_bars"].eq(1).all()
    three = table.loc[table.horizon == 3]
    assert three.status.eq("no_bars").all() and three.n_bars.eq(0).all()
    assert all(unavailable(r) for _, r in three.iterrows())


def test_missing_and_constant_cohorts_and_positions():
    rng = np.random.default_rng(2)
    scores = rng.normal(size=(30, 4))
    scores[:, 0] = np.nan  # never scored
    scores[:, 1] = 0.0  # scored zero: no position
    factor, prices = frames(scores, steps(30))
    sigma = constant_volatility(prices)
    sigma["C"] = np.nan  # no volatility estimate
    table = direct(factor, prices, sigma, horizons=(1,))
    statuses = {a: row(table, "asset", asset=a).status for a in ASSETS}
    assert statuses == {"A": "no_signal", "B": "zero_signal", "C": "no_volatility", "D": "valid"}
    for asset in "ABC":
        got = row(table, "asset", asset=asset)
        # Bars 1 to 30 - 1 - 1 are used; none holds a position.
        assert got.n_held == 0 and got.n_bars == 28 and unavailable(got)
    # Ranks need no volatility, and a zero ranks like any score: B, C and D form cohorts.
    assert row(table, "cs").status == "valid"

    two = scores.copy()
    two[:, 2] = np.nan
    table = direct(*frames(two, steps(30)), sigma, horizons=(1,))
    assert row(table, "cs").status == "insufficient_assets" and unavailable(row(table, "cs"))

    equal = np.tile(rng.normal(size=(30, 1)), (1, 4))
    table = direct(*frames(equal, steps(30)), sigma, horizons=(1,))
    assert row(table, "cs").status == "constant_signal" and unavailable(row(table, "cs"))

    sigma[:] = np.nan
    table = direct(*frames(equal, steps(30)), sigma, horizons=(1,))
    assert row(table, "ts").status == "no_position" and unavailable(row(table, "ts"))


def test_unchanging_book_has_zero_turnover_but_a_gross_return():
    scores = np.tile([1.0, 2, 3, 4], (30, 1))
    factor, prices = frames(scores, steps(30))
    table = direct(factor, prices, constant_volatility(prices), horizons=(1, 3))
    assert table.status.eq("zero_turnover").all()
    assert table.mean_turnover.eq(0).all() and table.break_even_bps.isna().all()
    assert table.mean_gross_return.notna().all() and table.mean_exposure.gt(0).all()


def test_holding_without_a_finite_one_bar_return_is_left_out():
    # A rise from 1e-300 to 1e300 overflows the one-bar return, while the two-bar label of a
    # cohort, which comes back to 1e-300, is finite: the cohort holds an asset without a return.
    # With four assets no rank weight is zero, so every cohort holds X.
    rng = np.random.default_rng(3)
    prices = pd.DataFrame(
        np.column_stack(
            [[1e-300, 1e300, 1e-300, 1e300, 1e-300], 100 + rng.normal(size=(5, 3)).cumsum(0)]
        ),
        index=INDEX[:5],
        columns=list("XYZW"),
    )
    factor = pd.DataFrame(rng.normal(size=(5, 4)), index=prices.index, columns=prices.columns)
    table = direct(factor, prices, constant_volatility(prices), horizons=(2,))
    # The only bar used is 2, whose return from 1e-300 to 1e300 is not finite.
    assert row(table, "asset", 2, "X").status == "missing_returns"
    assert row(table, "cs", 2).status == "missing_returns"
    assert row(table, "ts", 2).status == "missing_returns"
    assert row(table, "asset", 2, "Y").status == "valid"
