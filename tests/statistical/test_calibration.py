"""Predeclared null regimes; R=2000 gives MC SE .0049 at size .05.

Three gating regimes use a Bonferroni-adjusted 99% binomial interval around .05.
The IID cosine contribution experiment has exact t inference under Gaussianity.
The AR(1) HAC experiment allows at most .03 excess rejection at n=512, and so do the
experiments on assets listed for part of the window. Their bootstrap experiment allows .04 excess
noncoverage, as the balanced one does, and their bias experiment allows 10% of the target, the
order of the bias of a correlation from a short sample of persistent series.
Unavailability is checked separately and is required to be zero in these regimes.

The volatility experiment is not a test of size: it bounds how often the divisor of a
vol-scaled target is far too small, and how many targets the estimate's requirement costs.
The volatility-limit experiment bounds how often outliers leave the divisor far too large, and
what the limit costs on returns whose tails are only heavy.
"""

import numpy as np
import pandas as pd
import pytest
from scipy.stats import binom, norm

from alphatonic import EvaluationConfig
from alphatonic.returns import bar_volatility
from alphatonic.stats import ewc_long_run_variance, summarize_ic, t_p_value
from alphatonic.time_series import Listing, bootstrap_intervals, hac_tests, window_table

METHODS = ("spearman", "pearson", "cosine")


def listed_panel(seed, assets, bars, horizon, lives, edge=0.0):
    """Scores and `horizon`-bar labels of assets that trade for part of the window.

    Scores are AR(1) with coefficient 0.9 and unit variance. One-bar returns are Gaussian with
    unit variance, 30% of it a common shock, plus `edge` (one number, or one per asset) times the
    previous score. `lives` maps an asset to the rows of its first and last price; outside them
    its scores and labels are missing, as prices would make them. Returns the scores, the labels,
    each row's label end and the listing.
    """
    rng = np.random.default_rng(seed)
    total = bars + horizon
    index = pd.date_range("2020-01-01", periods=total, freq="h", tz="UTC")
    shocks = rng.normal(size=(total, assets))
    scores = np.empty((total, assets))
    scores[0] = shocks[0]
    for t in range(1, total):
        scores[t] = 0.9 * scores[t - 1] + np.sqrt(1 - 0.81) * shocks[t]
    one = np.sqrt(0.3) * rng.normal(size=(total, 1)) + np.sqrt(0.7) * rng.normal(
        size=(total, assets)
    )
    one[1:] += edge * scores[:-1]
    # The label of row t adds the returns of bars t + 1 through t + horizon.
    summed = np.vstack([np.zeros(assets), np.cumsum(one, axis=0)])
    labels = np.full((total, assets), np.nan)
    labels[:bars] = summed[1 + horizon : bars + 1 + horizon] - summed[1 : bars + 1]
    first, last = np.zeros(assets, dtype=int), np.full(assets, total - 1)
    for asset, (begin, stop) in lives(rng).items():
        first[asset], last[asset] = begin, stop
    rows = np.arange(total)[:, None]
    x = pd.DataFrame(np.where((rows >= first) & (rows <= last), scores, np.nan), index=index)
    y = pd.DataFrame(
        np.where((rows >= first) & (rows + horizon <= last), labels, np.nan), index=index
    )
    return x.iloc[:bars], y.iloc[:bars], index[horizon:], Listing(first=first, last=last)


def listed_trial(seed, assets, bars, horizon, lives, *, edge=0.0, bootstrap=0, listed=True):
    """Evaluate one `listed_panel` with the default eligibility rules, as `evaluate` does.

    With `listed=False` every asset is judged as if listed throughout the window, as before
    listings were read. Returns, by method, the number of eligible assets, their mean IC, the
    universe test and the universe bootstrap interval (empty without `bootstrap` draws).
    """
    x, y, ends, listing = listed_panel(seed, assets, bars, horizon, lives, edge)
    config = EvaluationConfig(
        horizons=(horizon,),
        time_series={"target": "return", "bootstrap_samples": bootstrap, "seed": seed[-1]},
    )
    end = ends[bars - horizon]
    table = window_table(
        x, y, config, horizon, x.index[0], end, ends, listing=listing if listed else None
    )
    mature = np.asarray(ends < end)
    _, tests = hac_tests(x.loc[mature], y.loc[mature], table, horizon)
    _, intervals = (
        bootstrap_intervals(x.loc[mature], y.loc[mature], table, config, horizon)
        if bootstrap
        else ({}, {})
    )
    ic = {method: table.loc[table.method == method, "ic"] for method in METHODS}
    eligible = {method: int(values.notna().sum()) for method, values in ic.items()}
    means = {method: float(values.mean()) for method, values in ic.items()}
    return eligible, means, tests, intervals


def population_ic(edge, horizon, method):
    """The IC of an asset of `listed_panel` with `edge`, from the model, not from the library.

    The score `s` has unit variance and autocorrelation 0.9**k at lag k, and the label of row t
    adds the returns `edge * s[t + k - 1] + u[t + k]` for k = 1 to `horizon`, with unit-variance
    noise `u`. The covariance of score and label is `edge * (1 + 0.9 + ... + 0.9**(horizon - 1))`
    and the label's variance is `horizon + edge**2 * var(s[t] + ... + s[t + horizon - 1])`.
    Pearson's correlation and the cosine (both variables have mean zero) take their ratio `rho`;
    for jointly Gaussian variables Spearman's takes `6 / pi * arcsin(rho / 2)` (Kruskal 1958).
    """
    lags = np.arange(1, horizon)
    covariance = edge * np.sum(0.9 ** np.arange(horizon))
    variance = horizon + edge**2 * (horizon + 2 * np.sum((horizon - lags) * 0.9**lags))
    rho = covariance / np.sqrt(variance)
    return 6 / np.pi * np.arcsin(rho / 2) if method == "spearman" else rho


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


def _compact_lives(rng):
    # One asset trades for 120 to 200 of 600 bars, one lists late and one stops early.
    life = int(rng.integers(120, 201))
    begin = int(rng.integers(0, 600 - life))
    return {
        0: (begin, begin + life - 1),
        1: (int(rng.integers(0, 451)), 602),
        2: (0, int(rng.integers(150, 600))),
    }


def _expanded_lives(rng):
    # Four assets trade for 120 to 400 of 2000 bars, one lists late and one stops early.
    lives = {}
    for asset in range(4):
        life = int(rng.integers(120, 401))
        begin = int(rng.integers(0, 2000 - life))
        lives[asset] = (begin, begin + life - 1)
    lives[4] = (int(rng.integers(0, 1801)), 2004)
    lives[5] = (0, int(rng.integers(200, 2000)))
    return lives


def _null_size_with_listings(scenario, repetitions, assets, bars, horizon, lives, record_property):
    rejected = dict.fromkeys(METHODS, 0)
    unavailable = 0
    for rep in range(repetitions):
        eligible, _, tests, _ = listed_trial([scenario, rep], assets, bars, horizon, lives)
        for method in METHODS:
            p = tests[method]["hac_p_value"]
            unavailable += eligible[method] != assets or not np.isfinite(p)
            rejected[method] += int(p < 0.05)
    record_property("repetitions", repetitions)
    record_property("rejections", rejected)
    record_property("unavailable", unavailable)
    assert unavailable == 0, {"unavailable": unavailable, "denominator": repetitions}
    bound = binom.ppf(1 - 0.01 / 3, repetitions, 0.08)
    assert all(count <= bound for count in rejected.values()), {
        "rejected": rejected,
        "bound": bound,
        "denominator": repetitions,
    }


@pytest.mark.statistical
def test_time_series_universe_test_null_size_with_partly_listed_assets(record_property):
    # Mechanism: `listed_panel` with 8 assets, 600 bars and a 3-bar horizon, so labels overlap;
    # `_compact_lives` lists three assets for part of the window. Under the null, scores and
    # returns are independent. Estimand: a zero mean time-series IC. Method: the default
    # eligibility rules, which admit every asset since each trades for at least 120 bars, and
    # the universe EWC t-test of each method. Measure: rejections at 5%. R=500 gives MC SE
    # .0097; the bound is the one-sided Bonferroni-adjusted binomial bound at size .08. Every
    # replication must include all eight assets and give a p-value.
    _null_size_with_listings(60311, 500, 8, 600, 3, _compact_lives, record_property)


def _volume_universe(rng, bars, assets, size):
    # The `size` assets with the largest persistent random "volume" at each bar: assets join
    # and leave the universe every few dozen bars, independently of scores and returns.
    volume = np.empty((bars, assets))
    volume[0] = rng.normal(size=assets)
    for t in range(1, bars):
        volume[t] = 0.98 * volume[t - 1] + np.sqrt(1 - 0.98**2) * rng.normal(size=assets)
    return (-volume).argsort(axis=1).argsort(axis=1) < size


@pytest.mark.statistical
def test_time_series_universe_test_null_size_with_changing_membership(record_property):
    # Mechanism: `listed_panel` with 10 assets listed throughout, 600 bars and a 3-bar horizon;
    # a point-in-time universe holds the 6 assets with the largest persistent random volume, so
    # each asset's member bars come in runs separated by spells outside. As `evaluate` does,
    # non-members have no score, and only member bars are expected. Under the null, scores and
    # returns are independent. Estimand: a zero mean time-series IC. Method: the default
    # eligibility rules and the universe EWC t-test of each method. Measure: rejections at 5%.
    # R=500 gives MC SE .0097; the bound is the one-sided Bonferroni-adjusted binomial bound at
    # size .08. Every replication must give a p-value.
    repetitions, assets, bars, horizon = 500, 10, 600, 3
    rejected = dict.fromkeys(METHODS, 0)
    unavailable, eligible_total = 0, 0
    for rep in range(repetitions):
        x, y, ends, _ = listed_panel([60315, rep], assets, bars, horizon, lambda rng: {})
        rng = np.random.default_rng([60315, rep, 1])
        members = pd.DataFrame(
            _volume_universe(rng, bars, assets, 6), index=x.index, columns=x.columns
        )
        x = x.where(members)
        config = EvaluationConfig(
            horizons=(horizon,), time_series={"target": "return", "bootstrap_samples": 0}
        )
        end = ends[bars - horizon]
        table = window_table(x, y, config, horizon, x.index[0], end, ends, members=members)
        mature = np.asarray(ends < end)
        _, tests = hac_tests(x.loc[mature], y.loc[mature], table, horizon)
        for method in METHODS:
            p = tests[method]["hac_p_value"]
            unavailable += not np.isfinite(p)
            rejected[method] += int(p < 0.05)
        eligible_total += int(table.loc[table.method == "pearson", "ic"].notna().sum())
    record_property("repetitions", repetitions)
    record_property("rejections", rejected)
    record_property("unavailable", unavailable)
    record_property("mean_eligible_assets", eligible_total / repetitions)
    assert unavailable == 0, {"unavailable": unavailable, "denominator": repetitions}
    bound = binom.ppf(1 - 0.01 / 3, repetitions, 0.08)
    assert all(count <= bound for count in rejected.values()), {
        "rejected": rejected,
        "bound": bound,
        "denominator": repetitions,
    }


@pytest.mark.statistical
@pytest.mark.slow
@pytest.mark.timeout(600)
def test_expanded_universe_test_null_size_with_partly_listed_assets(record_property):
    # As the compact experiment, with 10 assets, 2000 bars and a 5-bar horizon; `_expanded_lives`
    # lists six assets for part of the window, four of them for 120 to 400 bars only. R=2000
    # gives MC SE .0049 at size .05.
    _null_size_with_listings(60312, 2000, 10, 2000, 5, _expanded_lives, record_property)


@pytest.mark.statistical
@pytest.mark.slow
@pytest.mark.timeout(600)
def test_expanded_universe_mean_counts_partly_listed_assets(record_property):
    # Mechanism: the expanded panel, with an edge of .05 in the six partly listed assets and
    # none in the four listed throughout. Estimand: the equal-weight mean of the ten assets'
    # population ICs, 0.6 times `population_ic(.05, 5, method)`. Method: the default eligibility
    # rules, which admit all ten assets. Measure: the mean over R=2000 replications of the
    # universe mean IC. A correlation from a short sample of persistent scores is biased towards
    # zero, because the sample means take part of the covariance: by about 10% at 115 pairs, 6%
    # at 250 and 3% at 1000 for this model, which a NumPy-only simulation confirms. The bound
    # allows a bias of 10% of the target, plus the Bonferroni-adjusted 99% normal bound on the
    # Monte Carlo error estimated from the replications. Every replication must admit all ten.
    # The same panels judged as if every asset were listed throughout, the rule before listings
    # were read, are recorded but not tested: that rule drops most partly listed assets.
    repetitions = 2000
    edge = np.r_[np.full(6, 0.05), np.zeros(4)]
    means = {method: np.empty(repetitions) for method in METHODS}
    throughout = {method: np.empty(repetitions) for method in METHODS}
    unavailable = 0
    for rep in range(repetitions):
        args = ([60313, rep], 10, 2000, 5, _expanded_lives)
        eligible, mean, _, _ = listed_trial(*args, edge=edge)
        _, old, _, _ = listed_trial(*args, edge=edge, listed=False)
        for method in METHODS:
            unavailable += eligible[method] != 10
            means[method][rep], throughout[method][rep] = mean[method], old[method]
    target = {method: float(0.6 * population_ic(0.05, 5, method)) for method in METHODS}
    bias = {method: float(means[method].mean() - target[method]) for method in METHODS}
    error = {method: float(means[method].std(ddof=1) / np.sqrt(repetitions)) for method in METHODS}
    record_property("repetitions", repetitions)
    record_property("unavailable", unavailable)
    record_property("target", target)
    record_property("bias", bias)
    record_property("monte_carlo_se", error)
    record_property(
        "bias_listed_throughout",
        {method: float(np.nanmean(throughout[method]) - target[method]) for method in METHODS},
    )
    assert unavailable == 0, {"unavailable": unavailable, "denominator": repetitions}
    z = norm.ppf(1 - 0.01 / 6)
    assert all(abs(bias[m]) <= 0.1 * target[m] + z * error[m] for m in METHODS), {
        "bias": bias,
        "monte_carlo_se": error,
        "target": target,
    }


@pytest.mark.statistical
@pytest.mark.slow
@pytest.mark.timeout(600)
def test_bootstrap_null_coverage_with_partly_listed_assets(record_property):
    # Mechanism: the compact null panel of the size experiment. Method: the paired block
    # bootstrap with B=200 draws and its 95% percentile interval for the universe mean IC.
    # Measure: how often the interval misses zero. R=1000 gives MC SE .0069 at .05; as in the
    # balanced experiment below, finite-B percentile intervals permit .04 excess noncoverage,
    # with a one-sided Bonferroni-adjusted binomial bound. Every replication must give an
    # interval.
    repetitions = 1000
    missed = dict.fromkeys(METHODS, 0)
    unavailable = 0
    for rep in range(repetitions):
        _, _, _, intervals = listed_trial([60314, rep], 8, 600, 3, _compact_lives, bootstrap=200)
        for method in METHODS:
            interval = intervals[method]
            unavailable += interval["bootstrap_status"] != "valid"
            missed[method] += int(interval["ci95_lower"] > 0 or interval["ci95_upper"] < 0)
    record_property("repetitions", repetitions)
    record_property("noncoverage", missed)
    record_property("unavailable", unavailable)
    assert unavailable == 0, {"unavailable": unavailable, "denominator": repetitions}
    bound = binom.ppf(1 - 0.01 / 3, repetitions, 0.09)
    assert all(count <= bound for count in missed.values()), {
        "missed": missed,
        "bound": bound,
        "denominator": repetitions,
    }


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
