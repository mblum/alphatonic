"""Predeclared null regimes; R=2000 gives MC SE .0049 at size .05.

Three gating regimes use a Bonferroni-adjusted 99% binomial interval around .05.
The IID cosine contribution experiment has exact t inference under Gaussianity.
The AR(1) HAC experiment allows at most .03 excess rejection at n=512.
Unavailability is checked separately and is required to be zero in these regimes.

The volatility experiment is not a test of size: it bounds how often the divisor of a
vol-scaled target is far too small, and how many targets the estimate's requirement costs.
The volatility-limit experiment bounds how often outliers leave the divisor far too large, and
what the limit costs on returns whose tails are only heavy.

The residual experiments give a score that predicts only the benchmark's next return to assets
with betas from 0.5 to 1.5. Under the residual targets the time-series universe test must reject
it at the null rate (Bonferroni-adjusted 99% binomial bound around .05); under the return target
its rejection rate is recorded as the power the residual removes. The beta experiment bounds the
bias of the ex-ante beta after warm-up and compares its spread with 1/sqrt(beta_span).
"""

import numpy as np
import pandas as pd
import pytest
from scipy.stats import binom

from alphatonic import EvaluationConfig, forward_returns
from alphatonic.returns import bar_beta, bar_volatility
from alphatonic.stats import ewc_long_run_variance, summarize_ic, t_p_value


@pytest.mark.statistical
@pytest.mark.parametrize("rho", [0, 0.5])
def test_newey_west_null_rejection_predeclared_bound(rho, record_property):
    repetitions = 2000
    rejected = 0
    unavailable = 0
    for rep in range(repetitions):
        rng = np.random.default_rng(np.random.SeedSequence([1093, int(rho * 100), rep]))
        noise = rng.normal(size=612)
        values = np.zeros(612)
        for i in range(1, 612):
            values[i] = rho * values[i - 1] + noise[i]
        result = summarize_ic(pd.Series(values[100:]), 16)
        unavailable += "hac_p_value" not in result
        rejected += result.get("hac_p_value", 1) < 0.05
    record_property("repetitions", repetitions)
    record_property("rejections", rejected)
    record_property("unavailable", unavailable)
    record_property("unavailable_fraction", unavailable / repetitions)
    assert unavailable == 0, {"unavailable": unavailable, "denominator": repetitions}
    # A one-sided family-adjusted binomial bound at size .08.
    assert rejected <= binom.ppf(1 - 0.01 / 3, repetitions, 0.08), {
        "rejected": rejected,
        "denominator": repetitions,
        "rho": rho,
    }


@pytest.mark.statistical
def test_ewc_gaussian_null_exact_t_size(record_property):
    rng = np.random.default_rng(91203)
    values = rng.normal(size=(128, 2000))
    se = np.sqrt(ewc_long_run_variance(values, 8) / 128)
    p = t_p_value(values.mean(axis=0) / se, 8)
    assert np.isfinite(p).all()
    rejected = np.sum(p < 0.05)
    record_property("repetitions", 2000)
    record_property("rejections", int(rejected))
    record_property("unavailable", 0)
    lower, upper = binom.ppf([0.01 / 6, 1 - 0.01 / 6], 2000, 0.05)
    assert lower <= rejected <= upper, {"rejected": int(rejected), "denominator": 2000}


@pytest.mark.statistical
@pytest.mark.slow
def test_expanded_gaussian_ewc_coverage_and_power():
    rng = np.random.default_rng(7201)
    values = rng.normal(size=(512, 10000))
    se = np.sqrt(ewc_long_run_variance(values, 16) / 512)
    null = t_p_value(values.mean(axis=0) / se, 16)
    alternative = t_p_value((values.mean(axis=0) + 0.3) / se, 16)
    assert np.mean(null < 0.05) < 0.065
    assert np.mean(alternative < 0.05) > 0.95


@pytest.mark.statistical
@pytest.mark.slow
@pytest.mark.timeout(600)
def test_paired_block_bootstrap_null_coverage_predeclared(record_property):
    from alphatonic import EvaluationConfig
    from alphatonic.time_series import bootstrap_intervals, window_table

    # 2000 independent replications resolve size near .05 with MC SE about .0049.
    # Finite B=200 percentile intervals permit .04 excess noncoverage; availability
    # must exceed 99%. This does not validate arbitrary dependence or missingness.
    options = EvaluationConfig(
        horizons=(1,),
        time_series={
            "target": "return",
            "min_pairs": 3,
            "min_coverage": 0.5,
            "min_horizons": 1,
            "bootstrap_samples": 200,
            "block_bars": 3,
        },
    )
    rejected = 0
    unavailable = 0
    repetitions = 2000
    index = pd.date_range("2024-01-01", periods=60, tz="UTC")
    for replication in range(repetitions):
        rng = np.random.default_rng(np.random.SeedSequence([42709, replication]))
        x = pd.DataFrame(rng.normal(size=(60, 2)), index=index, columns=["a", "b"])
        common = rng.normal(size=60)
        y = pd.DataFrame(common[:, None] + rng.normal(size=(60, 2)), index=index, columns=x.columns)
        assets = window_table(x, y, options, 1, index[0], index[-1] + pd.Timedelta(1, "D"), index)
        config = options.model_copy(
            update={"time_series": options.time_series.model_copy(update={"seed": replication})}
        )
        _, aggregate = bootstrap_intervals(x, y, assets, config, 1)
        result = aggregate["spearman"]
        unavailable += result["bootstrap_status"] != "valid"
        rejected += result["ci95_lower"] > 0 or result["ci95_upper"] < 0
    record_property("repetitions", repetitions)
    record_property("rejections", rejected)
    record_property("unavailable", unavailable)
    record_property("unavailable_fraction", unavailable / repetitions)
    assert unavailable <= binom.ppf(0.995, repetitions, 0.01), {
        "unavailable": unavailable,
        "denominator": repetitions,
    }
    assert rejected <= binom.ppf(0.995, repetitions, 0.09), {
        "rejected": rejected,
        "denominator": repetitions,
    }


@pytest.mark.statistical
@pytest.mark.parametrize(
    ("tail_df", "longest_outage", "longest_hold", "max_unavailable"),
    [(5, 5, 20, 0.02), (3, 48, 240, 0.12)],
    ids=["daily-like", "hourly-like"],
)
def test_volatility_divisor_rarely_collapses_under_outages_and_unchanged_prices(
    tail_df, longest_outage, longest_hold, max_unavailable, record_property
):
    # Mechanism: 500 independent series of 2000 one-bar returns, Student t with `tail_df`
    # degrees of freedom scaled to a standard deviation of 1%. Each bar starts an outage
    # (missing prices) with probability 0.5% and a run of unchanged prices with probability
    # 0.2%; their lengths are uniform up to `longest_outage` and `longest_hold` bars. The
    # hourly-like regime has heavier tails and outages and holds of up to two and ten days.
    # Estimand: the 1% standard deviation of a bar that trades. Method: the default span of 60
    # and 20 minimum bars. Measure: over bars that have a one-bar label which is not itself an
    # unchanged price, the share of estimates below a third of the truth (a target inflated
    # more than threefold) and the share without an estimate.
    # Predeclared: at most 0.1% below a third, and at most `max_unavailable` unavailable. Bars
    # of one series are dependent, so the bounds leave a wide margin instead of being binomial.
    # An estimate that only waits for 20 returns ever seen, and carries forward without limit,
    # puts about 1% of the hourly-like estimates below a third.
    bars, series = 2000, 500
    rng = np.random.default_rng(np.random.SeedSequence([58211, tail_df]))
    returns = rng.standard_t(tail_df, (bars, series)) * np.sqrt((tail_df - 2) / tail_df) * 0.01

    def runs(rate, longest):
        mask = np.zeros((bars, series), dtype=bool)
        for row, column in np.argwhere(rng.random((bars, series)) < rate):
            mask[row : row + rng.integers(1, longest + 1), column] = True
        return mask

    held, missing = runs(0.002, longest_hold), runs(0.005, longest_outage)
    returns[held] = 0
    prices = np.where(missing, np.nan, 100 * np.cumprod(1 + returns, axis=0))
    labelled = np.isfinite(prices[:-1]) & np.isfinite(prices[1:]) & ~held[1:]
    ratio = (bar_volatility(pd.DataFrame(prices)).to_numpy()[:-1] / 0.01)[labelled]
    unavailable = float(np.isnan(ratio).mean())
    collapsed = float(np.mean(ratio[np.isfinite(ratio)] < 1 / 3))
    record_property("labelled_bars", int(labelled.sum()))
    record_property("unavailable_fraction", unavailable)
    record_property("below_one_third_fraction", collapsed)
    assert unavailable <= max_unavailable, {"unavailable": unavailable}
    assert collapsed <= 0.001, {"below_one_third": collapsed}


@pytest.mark.statistical
@pytest.mark.parametrize("tail_df", [5, 3], ids=["daily-like", "hourly-like"])
def test_volatility_limit_contains_outliers_at_little_cost(tail_df, record_property):
    # Mechanism: 500 independent series of 2000 one-bar returns, Student t with `tail_df`
    # degrees of freedom scaled to a standard deviation of 1%. In the contaminated copy each
    # bar is replaced by a 30% return (30 standard deviations) with probability 0.1%.
    # Estimand: the 1% standard deviation of an ordinary bar. Method: the defaults (span 60,
    # 20 minimum bars, returns limited to 5 times the estimate before them).
    # Measures and predeclared bounds: on the contaminated series at most 1% of the estimates
    # exceed twice the truth (without the limit about 7% do); on the clean series the median
    # estimate is at least 0.85 of the truth, so the limit costs little when the tails are only
    # heavy (without it the medians are 0.97 and 0.89); and after the first 20 bars no
    # estimate is missing. Bars of one series are dependent, so the bounds leave a wide margin.
    bars, series = 2000, 500
    rng = np.random.default_rng(np.random.SeedSequence([77003, tail_df]))
    returns = rng.standard_t(tail_df, (bars, series)) * np.sqrt((tail_df - 2) / tail_df) * 0.01
    spikes = rng.random((bars, series)) < 0.001
    ratios = {}
    for name, values in [("clean", returns), ("spiked", np.where(spikes, 0.3, returns))]:
        prices = pd.DataFrame(100 * np.cumprod(1 + values, axis=0))
        ratios[name] = bar_volatility(prices).to_numpy()[20:] / 0.01
    unavailable = int(sum(np.isnan(ratio).sum() for ratio in ratios.values()))
    inflated = float(np.mean(ratios["spiked"] > 2))
    median = float(np.median(ratios["clean"]))
    record_property("unavailable", unavailable)
    record_property("above_twice_fraction", inflated)
    record_property("clean_median_ratio", median)
    assert unavailable == 0
    assert inflated <= 0.01, {"above_twice": inflated}
    assert median >= 0.85, {"clean_median": median}


# Residual targets. One market of `assets` assets over `warm + bars` hourly bars, of which the first
# `warm` only warm the estimates up. The benchmark's one-bar return is
# `sigma_b[t] * (k * s[t] + sqrt(1 - k**2) * z[t + 1])`, where `s` is an AR(1) timing signal with
# unit variance, so `s` predicts the benchmark and nothing else. Each asset's one-bar return is
# `beta * r_b + 0.01 * e`, with betas spread evenly over [0.5, 1.5] and its own noise `e` of unit
# variance. The idiosyncratic signal `u` predicts each asset's own noise with correlation `skill`.
def _residual_market(
    rng,
    *,
    assets=10,
    warm=200,
    bars=1000,
    timing=0.1,
    skill=0.0,
    tails=None,
    vol_of_vol=0.0,
    outages=0.0,
):
    n = warm + bars + 1

    def ar1(shape):
        values = np.empty(shape)
        values[0] = rng.normal(size=shape[1:])
        shocks = rng.normal(size=shape) * np.sqrt(1 - 0.9**2)
        for t in range(1, n):
            values[t] = 0.9 * values[t - 1] + shocks[t]
        return values

    def noise(shape):
        if tails is None:
            return rng.normal(size=shape)
        return rng.standard_t(tails, shape) * np.sqrt((tails - 2) / tails)

    timer, own = ar1((n,)), ar1((n, assets))
    log_vol = np.zeros(n)
    if vol_of_vol:
        shocks = rng.normal(0, vol_of_vol, n)
        for t in range(1, n):
            log_vol[t] = 0.98 * log_vol[t - 1] + shocks[t]
    sigma = 0.01 * np.exp(log_vol - log_vol.mean())
    market, idiosyncratic = np.zeros(n), np.zeros((n, assets))
    market[1:] = sigma[:-1] * (timing * timer[:-1] + np.sqrt(1 - timing**2) * noise(n - 1))
    idiosyncratic[1:] = 0.01 * (skill * own[:-1] + np.sqrt(1 - skill**2) * noise((n - 1, assets)))
    betas = np.linspace(0.5, 1.5, assets)
    # As in alphatonic.demo, a simple return cannot fall below -50%, which only the heaviest
    # tails ever reach, so that prices stay positive.
    returns = np.clip(market[:, None] * betas + idiosyncratic, -0.5, None)
    prices = 100 * np.cumprod(1 + returns, axis=0)
    benchmark = 100 * np.cumprod(1 + np.clip(market, -0.5, None))
    if outages:
        # Exogenous outages: each bar starts one with probability `outages`, up to 12 bars long.
        for row, column in np.argwhere(rng.random((n, assets + 1)) < outages):
            end = row + rng.integers(1, 13)
            if column == assets:
                benchmark[row:end] = np.nan
            else:
                prices[row:end, column] = np.nan
    index = pd.date_range("2024-01-01", periods=n, freq="h", tz="UTC")
    columns = [f"asset{j}" for j in range(assets)]
    return (
        pd.DataFrame(np.tile(timer[:, None], (1, assets)), index=index, columns=columns),
        pd.DataFrame(own, index=index, columns=columns),
        pd.DataFrame(prices, index=index, columns=columns),
        pd.Series(benchmark, index=index, name="benchmark"),
    )


def _universe_p_values(signals, prices, benchmark, config):
    """The universe test's p-value of each signal, target and method, as `evaluate` computes it.

    The labels and targets come from `prepare` and `_targets`, the full-period table from
    `window_table` and the test from `hac_tests`: the functions `evaluate` calls, without the
    monthly, rolling and cross-sectional work that the test does not read.
    """
    from alphatonic.evaluation import _targets
    from alphatonic.inputs import prepare
    from alphatonic.returns import label_endpoints
    from alphatonic.time_series import hac_tests, window_table

    (horizon,) = config.horizons
    panel = prepare(signals["timing"], prices, config, benchmark)
    labels = {horizon: forward_returns(panel.prices, horizon, config.delay)}
    built = _targets(labels, panel, config).by_analysis
    targets = {
        "return": labels[horizon],
        config.target: built["cross_sectional"][horizon],
        config.time_series.target: built["time_series"][horizon],
    }
    ends = label_endpoints(panel.prices.index, horizon + config.delay)
    mature = np.asarray(ends < panel.end)
    result = {}
    for signal, scores in signals.items():
        x = scores.reindex(panel.prices.index)
        for target, y in targets.items():
            table = window_table(x, y, config, horizon, panel.start, panel.end, ends)
            _, aggregate = hac_tests(x.loc[mature], y.loc[mature], table, horizon)
            for method, values in aggregate.items():
                result[signal, target, method] = values["hac_p_value"]
    return result


def _residual_size_experiment(repetitions, seed, config, record_property, **market):
    rejections, unavailable = {}, {}
    for rep in range(repetitions):
        rng = np.random.default_rng(np.random.SeedSequence([seed, rep]))
        timing, own, prices, benchmark = _residual_market(rng, **market)
        signals = {"timing": timing} if not market.get("skill") else {"timing": timing, "own": own}
        for key, p in _universe_p_values(signals, prices, benchmark, config).items():
            unavailable[key] = unavailable.get(key, 0) + int(not np.isfinite(p))
            rejections[key] = rejections.get(key, 0) + int(np.isfinite(p) and p < 0.05)
    for (signal, target, method), count in rejections.items():
        record_property(f"{signal}.{target}.{method}.rejection_rate", float(count / repetitions))
    record_property("repetitions", repetitions)
    record_property("unavailable", int(sum(unavailable.values())))
    return rejections, unavailable


RESIDUAL_CONFIG = EvaluationConfig(
    horizons=(1,),
    target="residual",
    time_series={"target": "residual_vol_scaled", "bootstrap_samples": 0},
)


@pytest.mark.statistical
def test_residual_targets_give_a_benchmark_timer_no_credit_compact(record_property):
    # Mechanism: `_residual_market` with 10 assets, 200 warm-up and 1000 evaluated hourly bars,
    # Gaussian returns, and a timing signal whose correlation with the benchmark's next return
    # is 0.1. Every asset gets the timing signal as its score. Estimand: the universe IC of that
    # score with the residual of each asset, which is zero: the score is independent of the
    # assets' own noise, and the error of an ex-ante beta depends only on that noise and on the
    # benchmark's past. Method: the default beta (span 120, 40 bars) and volatility, both residual
    # targets, the time-series universe test (EWC t-test of the mean IC over assets) at 5% for
    # Spearman, Pearson and cosine. Measures: the rejection rate of each of the six cells; the
    # rate under the raw return, which the timing does earn (about 0.8 expected for Spearman).
    # Predeclared: R=200 gives a Monte Carlo SE of .015 at .05; each cell stays within the
    # one-sided binomial bound at size .08, Bonferroni-adjusted over the six cells at 1%; the
    # raw return rejects in at least half of the replications; every replication has p-values.
    repetitions = 200
    config = RESIDUAL_CONFIG.model_copy(
        update={"start": pd.Timestamp("2024-01-09 08:00", tz="UTC")}
    )
    rejections, unavailable = _residual_size_experiment(repetitions, 40017, config, record_property)
    assert sum(unavailable.values()) == 0, unavailable
    bound = binom.ppf(1 - 0.01 / 6, repetitions, 0.08)
    for target in ["residual", "residual_vol_scaled"]:
        for method in ["spearman", "pearson", "cosine"]:
            assert rejections["timing", target, method] <= bound, {
                "target": target,
                "method": method,
                "rejected": rejections["timing", target, method],
                "denominator": repetitions,
            }
    assert rejections["timing", "return", "spearman"] >= repetitions / 2, rejections


@pytest.mark.statistical
@pytest.mark.slow
@pytest.mark.timeout(600)
@pytest.mark.parametrize(
    ("horizon", "delay", "market"),
    [
        (1, 0, {}),
        (5, 1, {"tails": 4, "vol_of_vol": 0.12, "outages": 0.002}),
    ],
    ids=["one-bar-gaussian", "overlapping-heavy-tails-outages"],
)
def test_residual_targets_size_and_power_expanded(horizon, delay, market, record_property):
    # Mechanism: as in the compact experiment, and in the second regime five-bar labels with a
    # delay of one bar (so the labels overlap), Student t returns with 4 degrees of freedom, a
    # benchmark volatility that clusters (log volatility AR(1), 0.98, shocks of 0.12), and outages
    # of up to 12 bars in each asset and in the benchmark, starting on 0.2% of the bars. A second
    # score, each asset's own AR(1) signal, predicts its own noise with correlation 0.05.
    # Estimands: zero for the timing score under both residual targets; a positive IC for the
    # asset's own signal. Measures: rejection rates at 5% as in the compact experiment, and the
    # power of the own signal under the raw and the residual target.
    # Predeclared: R=2000 gives a Monte Carlo SE of .0049 at .05; each of the six timing cells of
    # a regime stays within the one-sided binomial bound at size .08, Bonferroni-adjusted over
    # the twelve cells of both regimes at 1%; every replication has p-values; the own signal is
    # rejected at least as often under `residual` as under `return` for Spearman, since the
    # residual removes the benchmark's noise from its target.
    repetitions = 2000
    options = RESIDUAL_CONFIG.time_series.model_copy(update={"block_bars": None})
    config = RESIDUAL_CONFIG.model_copy(
        update={
            "horizons": (horizon,),
            "delay": delay,
            "start": pd.Timestamp("2024-01-09 08:00", tz="UTC"),
            "time_series": options,
        }
    )
    rejections, unavailable = _residual_size_experiment(
        repetitions, 40023 + horizon, config, record_property, skill=0.05, **market
    )
    assert sum(unavailable.values()) == 0, unavailable
    bound = binom.ppf(1 - 0.01 / 12, repetitions, 0.08)
    for target in ["residual", "residual_vol_scaled"]:
        for method in ["spearman", "pearson", "cosine"]:
            assert rejections["timing", target, method] <= bound, {
                "target": target,
                "method": method,
                "rejected": rejections["timing", target, method],
                "denominator": repetitions,
            }
    own = {target: rejections["own", target, "spearman"] for target in ["return", "residual"]}
    assert own["residual"] >= own["return"], own


@pytest.mark.statistical
@pytest.mark.parametrize(
    "market",
    [{}, {"tails": 4, "vol_of_vol": 0.12, "outages": 0.002}],
    ids=["gaussian", "heavy-tails-clustered-volatility-outages"],
)
def test_beta_estimate_is_unbiased_after_warm_up(market, record_property):
    # Mechanism: 20 independent markets of `_residual_market`, each with 30 assets (betas spread
    # evenly over [0.5, 1.5], constant) over 2200 bars, and no timing (k=0). The second regime
    # has Student t returns with 4 degrees of freedom, clustered benchmark volatility and
    # outages of up to 12 bars. Estimand: each asset's true beta. Method: `bar_beta` at the
    # defaults (span 120, 40 bars). Measures: the mean over bars 200 onwards and over markets of
    # the estimate minus the truth (the bias), for each third of the betas (0.5 to 0.81, to 1.19,
    # to 1.5), and the standard deviation of the estimate, which for Gaussian returns with equal
    # volatilities should be close to 1 / sqrt(120) = 0.091 because exponential weights of span
    # s are worth s independent observations.
    # Predeclared: the error of an estimate has a standard deviation of about 0.1 and is
    # correlated over about a span, so a third holds about 20 * 10 * 2000 / 120 = 3300
    # independent errors and the bias has a Monte Carlo SE of about .002; each bias is at most
    # .01 in size. For Gaussian returns the standard deviation is within 15% of 0.091.
    markets, assets = 20, 30
    errors = []
    for rep in range(markets):
        rng = np.random.default_rng(np.random.SeedSequence([60061, len(market), rep]))
        _, _, prices, benchmark = _residual_market(
            rng, assets=assets, warm=0, bars=2200, timing=0.0, **market
        )
        beta = bar_beta(prices, benchmark).to_numpy()[200:]
        errors.append(beta - np.linspace(0.5, 1.5, assets))
    errors = np.concatenate(errors)
    unavailable = float(np.isnan(errors).mean())
    record_property("unavailable_fraction", unavailable)
    record_property("standard_deviation", float(np.nanstd(errors)))
    for third in range(3):
        bias = float(np.nanmean(errors[:, third * 10 : (third + 1) * 10]))
        record_property(f"bias_third_{third + 1}", bias)
        assert abs(bias) <= 0.01, {"third": third + 1, "bias": bias}
    if not market:
        assert unavailable == 0
        assert abs(np.nanstd(errors) / (1 / np.sqrt(120)) - 1) <= 0.15, np.nanstd(errors)
