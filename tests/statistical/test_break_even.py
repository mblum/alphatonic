"""Calibration of the break-even diagnostics; every bound was declared before the first run.

Size. Scores independent of returns make the mean gross return of either book zero. R = 2000
replications give a Monte Carlo standard error of .0049 at size .05. Each of the k rejection counts
(five in the default run, seven in the expanded one) must lie within .03 of .05: above the
.01 / (2 k) quantile of Binomial(R, .02) and below the 1 - .01 / (2 k) quantile of Binomial(R,
.08), which keeps the family error of the 2 k one-sided comparisons under 1%. The p-value must be
available in every replication.

Known answers. For stationary Gaussian AR(1) scores with persistence phi, the lag-h correlation is
phi ** h, and the book's trade at a bar is the difference of two cohorts h bars apart, over h:

- cross-section, independent scores (phi = 0) and N assets, N even: the rank weights of two
  independent cohorts trade 4 (N**2 - 1) / (3 N**2 h) per bar, exactly (the mean Spearman
  footrule of two random permutations is (N**2 - 1) / 3, and the gross of the centred ranks is
  N**2 / 4);
- cross-section, N large: 4 E|U - V| / h = (2 - (4 / pi) arcsin((1 + phi**h) / 2)) / h, where U
  and V are the normal scores' probability transforms. A second-order expansion puts the
  finite-N bias near 3 / N of the value, so N = 1000 is allowed 1%;
- time series, constant volatility sigma: E|s_t - s_(t-h)| / (h sigma) = 2 sqrt((1 - phi**h) / pi)
  / (h sigma) per asset, exactly, and the mean exposure is sqrt(2 / pi) sd(mean of h scores) /
  sigma. At h = 1 the turnover per unit of exposure is sqrt(2 (1 - phi)), as is the lag-1
  normalised change of signal persistence. A ratio of sums is biased by about the squared
  coefficient of variation of its denominator: the pooled ratio, over 20 assets of 400 bars, is
  allowed 0.5% (about 0.07% expected at phi = 0.9), and the normalised change, a mean of ratios
  over one asset's 400 bars each, 2% (about 1.4%).

Each estimate must lie within 4 standard errors (from independent replications) plus the stated
allowance of the expectation.
"""

from math import asin, pi, sqrt

import numpy as np
import pandas as pd
import pytest
from scipy.stats import binom

from alphatonic import EvaluationConfig
from alphatonic.break_even import _book, evaluate_break_even, rank_weights
from alphatonic.returns import bar_volatility
from alphatonic.signal_persistence import evaluate_persistence


def ar1(rng, phi, bars, assets):
    """Stationary Gaussian AR(1) series with unit variance, one per column."""
    shocks = rng.normal(size=(bars, assets))
    values = np.empty((bars, assets))
    values[0] = shocks[0]
    for t in range(1, bars):
        values[t] = phi * values[t - 1] + sqrt(1 - phi**2) * shocks[t]
    return values


def null_market(rng, bars, assets):
    """Persistent scores and returns independent of them, with a common factor and volatility.

    Returns are sigma_t (0.5 m_t + sqrt(0.75) e_ti): a market shock gives a cross-asset
    correlation of 0.25, and log(sigma_t / 0.01) is an AR(1) with persistence 0.95 and a
    stationary standard deviation of 0.32 shared by all assets.
    """
    scores = ar1(rng, 0.9, bars, assets)
    level = np.zeros(bars)
    for t in range(1, bars):
        level[t] = 0.95 * level[t - 1] + 0.1 * rng.normal()
    common = rng.normal(size=(bars, 1))
    noise = rng.normal(size=(bars, assets))
    steps = 0.01 * np.exp(level)[:, None] * (0.5 * common + sqrt(0.75) * noise)
    prices = 100 * np.cumprod(1 + steps, axis=0)
    return pd.DataFrame(scores), pd.DataFrame(prices)


def labels(prices, horizons):
    values = prices.to_numpy()
    result = {}
    for h in horizons:
        label = np.full(values.shape, np.nan)
        label[:-h] = values[h:] / values[:-h] - 1
        result[h] = pd.DataFrame(label, index=prices.index, columns=prices.columns)
    return result


def size_experiment(seed, bars, assets, horizons, record_property):
    # Mechanism: `null_market`. Estimand: a mean gross return of zero. Method: the defaults
    # (minimum 5 assets, automatic Newey-West lags but at least h - 1, the default volatility
    # estimate behind the time-series positions). Measure: rejections at 5% of the cross-section,
    # the pooled time series and the first asset's row at the longest horizon.
    config = EvaluationConfig(horizons=horizons)
    repetitions = 2000
    keys = [("cs", h) for h in horizons] + [("ts", h) for h in horizons]
    keys.append(("asset", horizons[-1]))
    rejected = dict.fromkeys(keys, 0)
    unavailable = dict.fromkeys(keys, 0)
    for rep in range(repetitions):
        rng = np.random.default_rng(np.random.SeedSequence([seed, rep]))
        factor, prices = null_market(rng, bars, assets)
        volatility = bar_volatility(prices)
        table = evaluate_break_even(factor, prices, labels(prices, horizons), volatility, config)
        table = table.loc[(table.scope != "asset") | (table.asset == 0)]
        p = dict(zip(zip(table.scope, table.horizon, strict=True), table.hac_p_value, strict=True))
        for key in keys:
            unavailable[key] += not np.isfinite(p[key])
            rejected[key] += p[key] < 0.05
    lower = binom.ppf(0.01 / (2 * len(keys)), repetitions, 0.02)
    upper = binom.ppf(1 - 0.01 / (2 * len(keys)), repetitions, 0.08)
    for (scope, h), count in rejected.items():
        record_property(f"{scope}_h{h}_rejection_rate", count / repetitions)
    record_property("repetitions", repetitions)
    assert not any(unavailable.values()), unavailable
    for key, count in rejected.items():
        assert lower <= count <= upper, {"key": key, "rejected": count, "of": repetitions}


@pytest.mark.statistical
@pytest.mark.timeout(240)
def test_gross_return_test_has_nominal_size_under_the_null(record_property):
    size_experiment(30551, 300, 8, (1, 5), record_property)


@pytest.mark.statistical
@pytest.mark.slow
@pytest.mark.timeout(900)
def test_expanded_gross_return_test_size_with_long_overlap(record_property):
    size_experiment(30552, 1000, 20, (1, 5, 20), record_property)


@pytest.mark.statistical
@pytest.mark.parametrize(
    ("phi", "horizon", "assets", "repetitions"),
    [
        (0.0, 1, 10, 2000),
        (0.0, 5, 10, 2000),
        (0.5, 1, 1000, 50),
        (0.9, 1, 1000, 50),
        (0.9, 5, 1000, 50),
    ],
)
def test_cross_sectional_turnover_matches_its_expectation(
    phi, horizon, assets, repetitions, record_property
):
    if phi == 0:
        expected, allowance = 4 * (assets**2 - 1) / (3 * assets**2 * horizon), 0.0
    else:
        expected = (2 - 4 / pi * asin((1 + phi**horizon) / 2)) / horizon
        allowance = 0.01 * expected
    bars = 60
    rows = np.arange(horizon, bars)
    means = []
    for rep in range(repetitions):
        rng = np.random.default_rng(np.random.SeedSequence([40117, int(phi * 10), horizon, rep]))
        scores = ar1(rng, phi, bars, assets)
        weights, formed = rank_weights(scores, np.isfinite(scores), 5)
        assert formed.all()
        book = _book(weights, np.zeros(scores.shape), horizon, rows)
        means.append(book["turnover"].sum(axis=1).mean())
    estimate = float(np.mean(means))
    error = float(np.std(means, ddof=1) / sqrt(repetitions))
    record_property("estimate", estimate)
    record_property("expected", expected)
    record_property("standard_error", error)
    assert abs(estimate - expected) <= 4 * error + allowance, (estimate, expected, error)


@pytest.mark.statistical
@pytest.mark.parametrize("phi", [0.5, 0.9])
@pytest.mark.parametrize("horizon", [1, 5])
def test_time_series_turnover_and_exposure_match_their_expectations(phi, horizon, record_property):
    bars, assets, sigma, repetitions = 400, 20, 0.01, 50
    lags = np.abs(np.subtract.outer(np.arange(horizon), np.arange(horizon)))
    spread = sqrt(float(np.sum(phi**lags))) / horizon  # sd of the mean of h scores
    expected = {
        "turnover": assets * 2 * sqrt((1 - phi**horizon) / pi) / (horizon * sigma),
        "exposure": assets * sqrt(2 / pi) * spread / sigma,
    }
    config = EvaluationConfig(horizons=(horizon,), persistence={"lags": (1,)})
    found: dict[str, list[float]] = {"turnover": [], "exposure": [], "ratio": [], "change": []}
    for rep in range(repetitions):
        rng = np.random.default_rng(np.random.SeedSequence([52981, int(phi * 10), horizon, rep]))
        factor = pd.DataFrame(ar1(rng, phi, bars, assets))
        prices = pd.DataFrame(100 * np.cumprod(1 + 0.01 * rng.normal(size=(bars, assets)), 0))
        volatility = pd.DataFrame(sigma, index=prices.index, columns=prices.columns)
        table = evaluate_break_even(factor, prices, labels(prices, (horizon,)), volatility, config)
        pooled = table.loc[table.scope == "ts"].iloc[0]
        found["turnover"].append(pooled.mean_turnover)
        found["exposure"].append(pooled.mean_exposure)
        found["ratio"].append(pooled.mean_turnover / pooled.mean_exposure)
        summary = evaluate_persistence(factor, prices, config).summary
        found["change"].append(summary.query("metric == 'normalized_change'")["mean"].iloc[0])
    estimates = {k: float(np.mean(v)) for k, v in found.items()}
    errors = {k: float(np.std(v, ddof=1) / sqrt(repetitions)) for k, v in found.items()}
    for name, value in estimates.items():
        record_property(name, value)
    for name in ("turnover", "exposure"):
        assert abs(estimates[name] - expected[name]) <= 4 * errors[name], (name, estimates)
    if horizon == 1:
        target = sqrt(2 * (1 - phi))
        # The pooled ratio's denominator averages 20 assets: its bias is near 0.1%.
        assert abs(estimates["ratio"] - target) <= 4 * errors["ratio"] + 0.005 * target
        assert abs(estimates["change"] - target) <= 4 * errors["change"] + 0.02 * target
