"""Predeclared null regimes; R=2000 gives MC SE .0049 at size .05.

Three gating regimes use a Bonferroni-adjusted 99% binomial interval around .05.
The IID cosine contribution experiment has exact t inference under Gaussianity.
The AR(1) HAC experiment allows at most .03 excess rejection at n=512.
Unavailability is checked separately and is required to be zero in these regimes.

The calendar experiment checks the standard error of a cell mean (an hour or a weekday) under a
null with overlapping labels and persistent scores, with the Newey–West bound above.

The volatility experiment is not a test of size: it bounds how often the divisor of a
vol-scaled target is far too small, and how many targets the estimate's requirement costs.
The volatility-limit experiment bounds how often outliers leave the divisor far too large, and
what the limit costs on returns whose tails are only heavy.
"""

import numpy as np
import pandas as pd
import pytest
from scipy.stats import binom

from alphatonic.returns import bar_volatility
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


@pytest.mark.statistical
@pytest.mark.timeout(600)
@pytest.mark.parametrize(
    "repetitions", [400, pytest.param(2000, marks=pytest.mark.slow)], ids=["compact", "expanded"]
)
def test_calendar_cell_standard_error_under_overlapping_labels(repetitions, record_property):
    # Mechanism: 20 assets on an hourly 24/7 grid of eight weeks (1344 bars plus the horizon).
    # One-bar returns are independent standard normal; each asset's score is an AR(1) with
    # coefficient 0.7 per bar, independent of the returns. The horizon is 8 bars, so neighbouring
    # labels share up to 7 of their 8 returns and, with the persistent scores, the rank IC series
    # is autocorrelated at lags 1 to 7 (about 0.7**k * (1 - k / 8)).
    # Estimand: the mean rank IC of a cell, zero in every cell. Method: the calendar table's
    # `hac_se` at the default lags (max(horizon - 1, automatic) = 7). Measure: how often
    # |mean| > 1.96 * hac_se, in the cell of hour 00:00, whose timestamps are 24 bars apart, and
    # in the cell of Wednesdays, whose 24 consecutive bars share labels. One cell of each kind
    # keeps the replications independent. Predeclared: as for the Newey–West experiment, at most
    # .03 excess over .05, against the one-sided 99.5% binomial quantile at .08 for each cell
    # (Bonferroni over the two), and no cell without a standard error. A design check: the
    # independent-observation standard error std / sqrt(n) must reject the Wednesday null more
    # than 15% of the time, or the experiment would not exercise the overlap. The compact run's
    # 400 replications resolve a rejection rate near .05 to about .011; the expanded 2000, .0049.
    # The expanded run gave .0545 (hour), .084 (Wednesday) and .26 (naive): the Bartlett weights
    # of Newey–West with horizon - 1 lags undercount overlap that persists. The main summary's
    # standard error, recorded for comparison and not bounded here, rejected .080 in that run.
    from scipy.signal import lfilter

    from alphatonic import EvaluationConfig
    from alphatonic.cross_section import cross_sectional_ic
    from alphatonic.diagnostics import calendar

    assets, bars, horizon = 20, 1344, 8
    config = EvaluationConfig(horizons=(horizon,), min_assets=5)
    index = pd.date_range("2024-01-01", periods=bars + horizon, freq="h", tz="UTC")
    rejected = {"hour": 0, "weekday": 0, "naive": 0, "summary": 0}
    unavailable = 0
    for replication in range(repetitions):
        rng = np.random.default_rng(np.random.SeedSequence([60817, replication]))
        returns = rng.normal(size=(bars + horizon, assets))
        shocks = rng.normal(size=(bars + horizon, assets))
        scores = lfilter([1.0], [1.0, -0.7], shocks, axis=0)  # s[t] = 0.7 s[t - 1] + shock[t]
        cumulative = np.vstack([np.zeros((1, assets)), np.cumsum(returns, axis=0)])
        labels = np.full((bars + horizon, assets), np.nan)
        labels[:bars] = cumulative[horizon + 1 : bars + horizon + 1] - cumulative[1 : bars + 1]
        factor = pd.DataFrame(scores, index=index)
        target = {horizon: pd.DataFrame(labels, index=index)}
        prices = pd.DataFrame(1.0, index=index, columns=factor.columns)
        periods, summary, _ = cross_sectional_ic(factor, target, prices, config)
        cells = calendar(periods, summary, (horizon,), hours=True)
        hour = cells.loc[(cells.dimension == "hour") & (cells.value == 0)].iloc[0]
        wednesday = cells.loc[(cells.dimension == "weekday") & (cells.value == 2)].iloc[0]
        unavailable += int(not (np.isfinite(hour.hac_se) and np.isfinite(wednesday.hac_se)))
        rejected["hour"] += abs(hour["mean"]) > 1.96 * hour.hac_se
        rejected["weekday"] += abs(wednesday["mean"]) > 1.96 * wednesday.hac_se
        ic = periods.set_index("timestamp").spearman
        values = ic[(ic.index.day_of_week == 2) & ic.notna()]
        rejected["naive"] += abs(values.mean()) > 1.96 * values.std() / np.sqrt(len(values))
        main = summary.loc[summary.method == "spearman"].iloc[0]
        rejected["summary"] += abs(main["mean"]) > 1.96 * main.hac_se
    for name, count in rejected.items():
        record_property(f"{name}_rejections", int(count))
    record_property("repetitions", repetitions)
    record_property("unavailable", unavailable)
    bound = binom.ppf(1 - 0.01 / 2, repetitions, 0.08)
    assert unavailable == 0, {"unavailable": unavailable, "denominator": repetitions}
    assert rejected["hour"] <= bound, {"rejected": rejected, "denominator": repetitions}
    assert rejected["weekday"] <= bound, {"rejected": rejected, "denominator": repetitions}
    assert rejected["naive"] > 0.15 * repetitions, {"rejected": rejected}
