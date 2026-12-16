"""Predeclared null regimes; R=2000 gives MC SE .0049 at size .05.

Three gating regimes use a Bonferroni-adjusted 99% binomial interval around .05.
The IID cosine contribution experiment has exact t inference under Gaussianity.
The AR(1) experiment on the EWC test of a mean allows at most .015 excess rejection at n=512,
and so do the cross-sectional experiments with persistent scores and overlapping labels, where
the expanded one allows .03 at 250 bars.
Unavailability is checked separately and is required to be zero in these regimes.

The volatility experiment is not a test of size: it bounds how often the divisor of a
vol-scaled target is far too small, and how many targets the estimate's requirement costs.
The volatility-limit experiment bounds how often outliers leave the divisor far too large, and
what the limit costs on returns whose tails are only heavy.
"""

import numpy as np
import pandas as pd
import pytest
from scipy.signal import lfilter
from scipy.stats import binom, norm

from alphatonic.returns import bar_volatility
from alphatonic.stats import ewc_long_run_variance, row_correlations, summarize_ic, t_p_value


@pytest.mark.statistical
@pytest.mark.parametrize("rho", [0, 0.5])
def test_ewc_mean_test_null_rejection_predeclared_bound(rho, record_property):
    repetitions = 2000
    rejected = 0
    unavailable = 0
    for rep in range(repetitions):
        rng = np.random.default_rng(np.random.SeedSequence([1093, int(rho * 100), rep]))
        noise = rng.normal(size=612)
        values = np.zeros(612)
        for i in range(1, 612):
            values[i] = rho * values[i - 1] + noise[i]
        result = summarize_ic(pd.Series(values[100:]), horizon=1)
        unavailable += "hac_p_value" not in result
        rejected += result.get("hac_p_value", 1) < 0.05
    record_property("repetitions", repetitions)
    record_property("rejections", rejected)
    record_property("unavailable", unavailable)
    record_property("unavailable_fraction", unavailable / repetitions)
    assert unavailable == 0, {"unavailable": unavailable, "denominator": repetitions}
    # A one-sided family-adjusted binomial bound at size .065.
    assert rejected <= binom.ppf(1 - 0.01 / 3, repetitions, 0.065), {
        "rejected": rejected,
        "denominator": repetitions,
        "rho": rho,
    }


HORIZONS = (1, 5, 20)
ASSETS = 20


def _null_panel(rng, bars, persistence, extra=0):
    """Persistent scores and independent one-bar log returns for 20 assets.

    Scores are independent Gaussian AR(1) processes with unit innovations, started from their
    stationary distribution. Returns are 1% times a common market shock plus Gaussian noise,
    with asset volatilities spread by a factor of about three; they have `bars + extra` rows.
    """
    shocks = rng.standard_normal((bars, ASSETS))
    start = rng.standard_normal((1, ASSETS)) / np.sqrt(1 - persistence**2)
    scores = lfilter([1.0], [1.0, -persistence], shocks, axis=0, zi=persistence * start)[0]
    spread = np.exp(rng.uniform(-0.55, 0.55, size=ASSETS))
    market = rng.standard_normal((bars + extra, 1))
    returns = 0.01 * spread * (0.5 * market + rng.standard_normal((bars + extra, ASSETS)))
    return scores, returns


def _former_newey_west_p(ics, horizon):
    """p-values of the test the cross-sectional mean IC had before the EWC t-test.

    One row of `ics` per replication, all finite: Bartlett weights with
    `max(horizon - 1, floor(4 (n / 100) ** (2 / 9)))` lags and a normal reference. It is used
    only to show that an experiment detects the over-rejection it guards against.
    """
    n = ics.shape[1]
    lags = max(horizon - 1, int(np.floor(4 * (n / 100) ** (2 / 9))))
    centred = ics - ics.mean(axis=1, keepdims=True)
    meat = np.sum(centred * centred, axis=1)
    for lag in range(1, lags + 1):
        weight = 1 - lag / (lags + 1)
        meat += 2 * weight * np.sum(centred[:, lag:] * centred[:, :-lag], axis=1)
    se = np.sqrt(np.maximum(meat, 0) / (n * (n - 1)))
    return 2 * norm.sf(np.abs(ics.mean(axis=1)) / se)


@pytest.mark.statistical
def test_cross_sectional_mean_ic_null_size_with_overlapping_labels(record_property):
    # Mechanism: 2000 replications of 500 bars, with scores of persistence 0.95 and independent
    # returns (`_null_panel`). The label of a bar is the sum of the next h one-bar returns, so
    # labels of neighbouring bars overlap for h > 1 and, with persistent scores, so do the ICs.
    # In the gapped copy, each IC is missing with probability 10% and an outage of 25
    # consecutive bars has none. Estimand: the mean rank IC, which is zero. Method: the rank IC
    # of every bar (`row_correlations`) and `summarize_ic(series, horizon=h)`, h in 1, 5, 20.
    # Measure: how often the two-sided 5% test rejects, and how often it is unavailable.
    # Predeclared: a true size of at most .065 in each of the six checks (complete or gapped,
    # times three horizons), tested with one-sided binomial bounds, Bonferroni-adjusted at
    # family level .01; never unavailable. Sensitivity: on the same complete series the former
    # Newey-West rule must exceed that bound at h = 20 (about 10% in a pilot with other
    # seeds), so the experiment would have failed it.
    repetitions, bars, outage, chunk = 2000, 500, 25, 100
    rejected = {(gapped, h): 0 for gapped in (False, True) for h in HORIZONS}
    unavailable = dict.fromkeys(rejected, 0)
    complete = {h: np.empty((repetitions, bars)) for h in HORIZONS}
    missing = np.empty((repetitions, bars), dtype=bool)
    for start in range(0, repetitions, chunk):
        scores, cumulative = [], []
        for rep in range(start, start + chunk):
            rng = np.random.default_rng(np.random.SeedSequence([60331, rep]))
            panel_scores, returns = _null_panel(rng, bars, 0.95, extra=max(HORIZONS))
            scores.append(panel_scores)
            cumulative.append(np.vstack([np.zeros((1, ASSETS)), np.cumsum(returns, axis=0)]))
            missing[rep] = rng.random(bars) < 0.1
            first = rng.integers(0, bars - outage)
            missing[rep, first : first + outage] = True
        # Replications are stacked: a bar's IC only involves its own row.
        stacked = np.vstack(scores)
        for h in HORIZONS:
            labels = np.vstack([c[h : bars + h] - c[:bars] for c in cumulative])
            ics = row_correlations(stacked, labels, "spearman").reshape(chunk, bars)
            complete[h][start : start + chunk] = ics
    for rep in range(repetitions):
        for h in HORIZONS:
            series = complete[h][rep]
            for gapped, values in [(False, series), (True, np.where(missing[rep], np.nan, series))]:
                result = summarize_ic(pd.Series(values), horizon=h)
                unavailable[gapped, h] += "hac_p_value" not in result
                rejected[gapped, h] += result.get("hac_p_value", 1) < 0.05
    bound = binom.ppf(1 - 0.01 / len(rejected), repetitions, 0.065)
    former = {h: int(np.sum(_former_newey_west_p(complete[h], h) < 0.05)) for h in HORIZONS}
    record_property("repetitions", repetitions)
    record_property("bound", int(bound))
    for (gapped, h), count in rejected.items():
        name = f"{'gapped' if gapped else 'complete'}_h{h}"
        record_property(f"rejections_{name}", count)
        record_property(f"unavailable_{name}", unavailable[gapped, h])
    for h, count in former.items():
        record_property(f"former_newey_west_rejections_h{h}", count)
    assert not any(unavailable.values()), unavailable
    assert max(rejected.values()) <= bound, {"rejected": rejected, "bound": bound}
    assert former[20] > bound, {"former": former, "bound": bound}


@pytest.mark.statistical
@pytest.mark.slow
@pytest.mark.timeout(600)
def test_expanded_cross_sectional_pipeline_size_and_power(record_property):
    from alphatonic import EvaluationConfig
    from alphatonic.cross_section import cross_sectional_ic
    from alphatonic.returns import forward_returns

    # Mechanism: `_null_panel` at 250 and 1000 bars and score persistence 0, 0.7 and 0.95, made
    # into prices; `forward_returns` builds the labels and `cross_sectional_ic` the IC of every
    # bar and its summary, for h in 1, 5 and 20. 1000 replications per design. Estimand: the
    # mean rank IC, zero under the null. Measures: the rejection rate of the two-sided 5% test,
    # how often it is unavailable, and power when each one-bar return gains 0.05% times the
    # cross-sectionally standardised score of the bar before (persistence 0.7), a one-bar rank
    # IC of about 0.04. Predeclared: at 1000 bars a true size of at most .065 in each check; at
    # 250 bars, where h = 20 leaves 5 cosine terms (230 labelled bars // 40), at most .08.
    # One-sided binomial bounds, Bonferroni-adjusted over the 18 checks at family level .01;
    # never unavailable; power of at least .9 at h = 1 and 1000 bars. The former Newey-West
    # rule's rates are recorded.
    config = EvaluationConfig(horizons=HORIZONS, min_assets=5)
    repetitions = 1000
    designs = [(bars, phi, 0.0) for bars in (250, 1000) for phi in (0.0, 0.7, 0.95)]
    designs += [(bars, 0.7, 0.05) for bars in (250, 1000)]
    rates, failures, unavailable = {}, [], 0
    for bars, phi, signal in designs:
        index = pd.date_range("2020-01-01", periods=bars, freq="D", tz="UTC")
        rejected = dict.fromkeys(HORIZONS, 0)
        complete = {h: np.empty((repetitions, bars - h)) for h in HORIZONS}
        for rep in range(repetitions):
            seed = [83017, bars, int(phi * 100), int(signal * 1000), rep]
            rng = np.random.default_rng(np.random.SeedSequence(seed))
            scores, returns = _null_panel(rng, bars, phi)
            standard = (scores - scores.mean(axis=1, keepdims=True)) / scores.std(
                axis=1, keepdims=True
            )
            returns[1:] += 0.01 * signal * standard[:-1]
            prices = pd.DataFrame(100 * np.exp(np.cumsum(returns, axis=0)), index=index)
            labels = {h: forward_returns(prices, h) for h in HORIZONS}
            periods, summary, _ = cross_sectional_ic(
                pd.DataFrame(scores, index=index), labels, prices, config
            )
            for h in HORIZONS:
                row = summary.query("horizon == @h and method == 'spearman'").iloc[0]
                unavailable += not np.isfinite(row.hac_p_value)
                rejected[h] += row.hac_p_value < 0.05
                ics = periods.query("horizon == @h").spearman.to_numpy(dtype=float)
                complete[h][rep] = ics[: bars - h]
        for h in HORIZONS:
            former = float(np.mean(_former_newey_west_p(complete[h], h) < 0.05))
            name = f"{bars}_bars_phi{phi}_h{h}" + ("_power" if signal else "")
            rates[name] = rejected[h] / repetitions
            record_property(f"rejection_rate_{name}", rates[name])
            record_property(f"former_newey_west_rate_{name}", former)
            if not signal:
                size = 0.065 if bars == 1000 else 0.08
                if rejected[h] > binom.ppf(1 - 0.01 / 18, repetitions, size):
                    failures.append(name)
    record_property("unavailable", unavailable)
    assert unavailable == 0, {"unavailable": unavailable}
    assert not failures, {"failures": failures, "rates": rates}
    assert rates["1000_bars_phi0.7_h1_power"] >= 0.9, rates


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
