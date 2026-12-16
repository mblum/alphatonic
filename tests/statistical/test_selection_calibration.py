"""Predeclared calibration of the selection checks: PBO, rank stability and effective trials.

Null experiments. Trials without skill are exchangeable, and once the purge separates the blocks,
the in-sample and out-of-sample halves of a split are independent. The trial selected in sample
then has a uniform out-of-sample rank among the `n` trials, so E[PBO] = floor((n + 1) / 2) / n
exactly (1/2 for even `n`; the median rank of odd `n` counts as overfit), and the rank
correlation between periods has mean 0. Measure: the mean over R replications. Bound: within
z * s / sqrt(R) of the exact value, with s the standard deviation across replications and z the
two-sided normal quantile of a 99% family over the null checks of the run (Bonferroni). Every
replication must have a result.

Alternative: one trial with skill among trials without. Measure: the mean PBO and the share of
replications with PBO of at least 1/2, against predeclared upper bounds derived below.

Effective trials. Estimand: Galwey's count of the population correlation matrix. With `n`
independent trials it is `n`; sampling noise spreads the eigenvalues and lowers the estimate by
about n**2 / (4 T) for T timestamps (a second-order expansion of sqrt over the Marchenko-Pastur
spread). With `k` sources of `m` trials each, trial = source + sigma * noise, the population
correlation is 1 / (1 + sigma**2) within a source (for Spearman, 6 / pi * asin(rho / 2)) and 0
between, and the count is k * (sqrt(1 + (m - 1) * rho) + (m - 1) * sqrt(1 - rho))**2 / m.
"""

from math import asin, comb, pi, sqrt

import numpy as np
import pandas as pd
import pytest
from numpy.lib.stride_tricks import sliding_window_view
from scipy.stats import norm

from alphatonic.selection import (
    backtest_overfitting,
    effective_trials,
    ic_correlation,
    rank_stability,
)


def ics_without_skill(rng, rows, trials, *, common=0.0, horizon=1, skill=None):
    """ICs with standard deviation 0.1: a share `common` of a shock that all trials see, the rest
    their own, each the mean of `horizon` consecutive innovations, as the IC of labels that
    overlap for `horizon` bars is. `skill` adds a mean IC to each trial."""
    innovations = rng.normal(size=(rows + horizon - 1, trials))
    shock = rng.normal(size=(rows + horizon - 1, 1))
    raw = sqrt(1 - common**2) * innovations + common * shock
    ics = 0.1 * sqrt(horizon) * sliding_window_view(raw, horizon, axis=0).mean(axis=-1)
    if skill is not None:
        ics = ics + np.asarray(skill)
    return pd.DataFrame(ics)


def null_bound(values, expected, z):
    mean, spread = float(np.mean(values)), float(np.std(values, ddof=1))
    return mean, spread, abs(mean - expected) <= z * spread / sqrt(len(values))


# Four null checks in the default run: a 99% family.
Z_COMPACT = float(norm.ppf(1 - 0.01 / (2 * 4)))


@pytest.mark.statistical
@pytest.mark.parametrize(
    ("common", "horizon", "purge"),
    [(0.0, 1, 0), (0.8, 1, 0), (0.0, 10, 9)],
    ids=["independent", "common-shock", "overlapping-purged"],
)
def test_pbo_without_skill_centres_on_one_half(common, horizon, purge, record_property):
    # Mechanism: 10 trials, 320 timestamps; independent ICs, a common shock that correlates the
    # trials 0.64, or ICs of labels overlapping for 10 bars (a moving average of 10). Method: 16
    # blocks, mean IC, a purge of horizon - 1. R = 300 replications; PBO's spread across
    # replications is at most 0.5, so the bound is at most 3.02 * 0.5 / sqrt(300) = 0.087 wide.
    repetitions, pbo, unpurged, unavailable = 300, [], [], 0
    for replication in range(repetitions):
        rng = np.random.default_rng(
            np.random.SeedSequence([5101, horizon, int(10 * common), replication])
        )
        ics = ics_without_skill(rng, 320, 10, common=common, horizon=horizon)
        result = backtest_overfitting(ics, purge=purge)
        unavailable += result.status != "valid"
        pbo.append(result.pbo)
        if purge:
            unpurged.append(backtest_overfitting(ics).pbo)
    mean, spread, inside = null_bound(pbo, 0.5, Z_COMPACT)
    record_property("repetitions", repetitions)
    record_property("unavailable", unavailable)
    record_property("mean_pbo", mean)
    record_property("sd_pbo", spread)
    if unpurged:
        record_property("mean_pbo_without_purge", float(np.mean(unpurged)))
    assert unavailable == 0
    assert inside, {"mean": mean, "sd": spread, "repetitions": repetitions}


@pytest.mark.statistical
def test_rank_stability_without_skill_centres_on_zero(record_property):
    # Mechanism: 10 independent trials, 320 timestamps, two halves. R = 300; a rank correlation
    # of 10 trials has a spread of about 1 / 3 under the null, so the bound is about 0.058 wide.
    repetitions, correlations, unavailable = 300, [], 0
    for replication in range(repetitions):
        rng = np.random.default_rng(np.random.SeedSequence([5102, replication]))
        result = rank_stability(ics_without_skill(rng, 320, 10))
        unavailable += result.status != "valid"
        correlations.append(result.rank_correlation)
    mean, spread, inside = null_bound(correlations, 0.0, Z_COMPACT)
    record_property("repetitions", repetitions)
    record_property("unavailable", unavailable)
    record_property("mean_rank_correlation", mean)
    assert unavailable == 0
    assert inside, {"mean": mean, "sd": spread}


@pytest.mark.statistical
@pytest.mark.parametrize("common", [0.0, 0.8], ids=["independent", "common-shock"])
def test_pbo_is_small_when_one_trial_has_skill(common, record_property):
    # Mechanism: 10 trials, 320 timestamps, IC standard deviation 0.1; trial 0 has a mean IC of
    # 0.025 (a t-statistic of 3.2 on each half), the others none. Expected PBO: trial 0 loses
    # the in-sample selection to the best of nine trials without skill in about 7% of the splits
    # (0.025 against their expected maximum of 1.49 * 0.0079, both with spread about 0.008),
    # and a trial without skill selected that way ranks at or below the median out of sample
    # with probability about 5/9; trial 0 itself almost never does. So about 0.04. With a
    # common shock the trials' differences are less noisy and PBO is smaller still.
    # Predeclared: mean PBO at most 0.10 and PBO of 1/2 or more in at most 5% of R = 200.
    repetitions, pbo, chosen, unavailable = 200, [], [], 0
    skill = [0.025] + [0.0] * 9
    for replication in range(repetitions):
        rng = np.random.default_rng(np.random.SeedSequence([5103, int(10 * common), replication]))
        result = backtest_overfitting(ics_without_skill(rng, 320, 10, common=common, skill=skill))
        unavailable += result.status != "valid"
        pbo.append(result.pbo)
        chosen.append(float(np.mean(result.combinations["selected"] == 0)))
    mean, high = float(np.mean(pbo)), float(np.mean(np.array(pbo) >= 0.5))
    record_property("repetitions", repetitions)
    record_property("unavailable", unavailable)
    record_property("mean_pbo", mean)
    record_property("share_pbo_at_least_half", high)
    record_property("share_of_splits_selecting_skill", float(np.mean(chosen)))
    assert unavailable == 0
    assert mean <= 0.10, {"mean": mean}
    assert high <= 0.05, {"share": high}


def population_effective_trials(sources, per_source, rho):
    """Galwey's count of `sources` uncorrelated blocks of `per_source` equicorrelated trials."""
    leading = sqrt(1 + (per_source - 1) * rho)
    return sources * (leading + (per_source - 1) * sqrt(1 - rho)) ** 2 / per_source


def sourced_ics(rng, rows, sources, per_source, noise):
    common = np.repeat(rng.normal(size=(rows, sources)), per_source, axis=1)
    return pd.DataFrame(common + noise * rng.normal(size=common.shape))


@pytest.mark.statistical
@pytest.mark.parametrize("method", ["spearman", "pearson"])
def test_effective_trials_counts_independent_trials(method, record_property):
    # Mechanism: 10 independent trials, 500 timestamps. Expected: at most 10 always
    # (Cauchy-Schwarz), and about 10 - 100 / 2000 = 9.95 on average. Predeclared: mean at
    # least 9.8 (four times the expected shortfall) and every one of R = 100 at least 9.5.
    estimates = []
    for replication in range(100):
        rng = np.random.default_rng(np.random.SeedSequence([5104, replication]))
        ics = pd.DataFrame(rng.normal(size=(500, 10)))
        estimates.append(effective_trials(ic_correlation(ics, method=method)))
    estimates = np.array(estimates)
    record_property("mean_effective_trials", float(estimates.mean()))
    record_property("min_effective_trials", float(estimates.min()))
    assert np.isfinite(estimates).all()
    assert estimates.max() <= 10 + 1e-9
    assert estimates.mean() >= 9.8 and estimates.min() >= 9.5, estimates.mean()


@pytest.mark.statistical
@pytest.mark.parametrize("method", ["spearman", "pearson"])
def test_effective_trials_counts_near_copies_of_few_sources(method, record_property):
    # Mechanism: 4 independent sources, 5 trials each that add noise of standard deviation
    # 0.05 (correlation 0.9975 within a source), 500 timestamps. Estimand: the population count,
    # 4.74 (Pearson) or 4.78 (Spearman), between 4 and 5: near-copies of a source count for a
    # little more than one, because their small differences are chances too. Sampling noise
    # moves the small eigenvalues by about one per cent. Predeclared: the mean of R = 100
    # within 5% of the population count, which itself lies between k and 1.25 k.
    rho = 1 / (1 + 0.05**2)
    if method == "spearman":
        rho = 6 / pi * asin(rho / 2)
    population = population_effective_trials(4, 5, rho)
    estimates = []
    for replication in range(100):
        rng = np.random.default_rng(np.random.SeedSequence([5105, replication]))
        ics = sourced_ics(rng, 500, 4, 5, 0.05)
        estimates.append(effective_trials(ic_correlation(ics, method=method)))
    mean = float(np.mean(estimates))
    record_property("population_effective_trials", population)
    record_property("mean_effective_trials", mean)
    assert 4 <= population <= 5
    assert abs(mean / population - 1) <= 0.05, {"mean": mean, "population": population}


# --- Expanded experiments ------------------------------------------------------------------------

# Seven null PBO checks in the expanded run (five regimes, the purged overlap, and heteroskedastic
# ICs with gaps): a 99% family.
Z_EXPANDED = float(norm.ppf(1 - 0.01 / (2 * 7)))


@pytest.mark.statistical
@pytest.mark.slow
@pytest.mark.timeout(600)
@pytest.mark.parametrize(
    ("trials", "common", "horizon", "blocks", "statistic"),
    [
        (2, 0.0, 1, 16, "mean"),
        (5, 0.0, 1, 16, "mean"),
        (30, 0.8, 1, 16, "ic_ir"),
        (10, 0.0, 1, 8, "mean"),
        (10, 0.5, 5, 16, "ic_ir"),
    ],
    ids=["two", "odd-five", "thirty-ic-ir-shock", "eight-blocks", "overlapping-ic-ir"],
)
def test_expanded_pbo_without_skill_is_its_exact_null_value(
    trials, common, horizon, blocks, statistic, record_property
):
    # As the compact experiment, R = 1000: the bound is at most 3.19 * 0.5 / sqrt(1000) = 0.050
    # wide. Five trials: E[PBO] = 3/5. The overlapping case purges horizon - 1 = 4.
    repetitions, pbo, unavailable = 1000, [], 0
    expected = ((trials + 1) // 2) / trials
    for replication in range(repetitions):
        seed = [5201, trials, int(10 * common), horizon, blocks, replication]
        rng = np.random.default_rng(np.random.SeedSequence(seed))
        ics = ics_without_skill(rng, 400, trials, common=common, horizon=horizon)
        result = backtest_overfitting(ics, blocks=blocks, statistic=statistic, purge=horizon - 1)
        unavailable += result.status != "valid"
        pbo.append(result.pbo)
    mean, spread, inside = null_bound(pbo, expected, Z_EXPANDED)
    record_property("mean_pbo", mean)
    record_property("sd_pbo", spread)
    assert result.n_combinations == comb(blocks, blocks // 2)
    assert unavailable == 0
    assert inside, {"mean": mean, "expected": expected, "sd": spread}


@pytest.mark.statistical
@pytest.mark.slow
@pytest.mark.timeout(600)
def test_expanded_overlapping_labels_without_purge_flatter_selection(record_property):
    # Mechanism: 10 trials without skill, ICs of labels overlapping for 10 bars, 320 timestamps,
    # 16 blocks of 20, no purge. Adjacent blocks then share 9 bars of returns: a trial's
    # in-sample and out-of-sample means correlate about 0.1, which lifts the selected trial's
    # out-of-sample rank and lowers PBO to about 0.43. Predeclared, one-sided: the mean of
    # R = 1000 lies below 1/2 by more than 3.09 standard errors; with the purge of 9 it lies
    # within the two-sided null bound above. This is the reason for the purge.
    repetitions, purged, unpurged = 1000, [], []
    for replication in range(repetitions):
        rng = np.random.default_rng(np.random.SeedSequence([5202, replication]))
        ics = ics_without_skill(rng, 320, 10, horizon=10)
        purged.append(backtest_overfitting(ics, purge=9).pbo)
        unpurged.append(backtest_overfitting(ics).pbo)
    z = float(norm.ppf(1 - 0.001))
    mean, spread = float(np.mean(unpurged)), float(np.std(unpurged, ddof=1))
    record_property("mean_pbo_without_purge", mean)
    record_property("mean_pbo_with_purge", float(np.mean(purged)))
    assert mean < 0.5 - z * spread / sqrt(repetitions), {"mean": mean, "sd": spread}
    assert null_bound(purged, 0.5, Z_EXPANDED)[2], float(np.mean(purged))


@pytest.mark.statistical
@pytest.mark.slow
@pytest.mark.timeout(600)
def test_expanded_pbo_without_skill_with_heteroskedastic_ics_and_gaps(record_property):
    # Mechanism: 10 trials without skill, 400 timestamps. Each trial has its own IC volatility
    # (0.05 to 0.2), and the volatility of every trial doubles in the second half; 4% of each
    # trial's ICs are missing at random, so about two thirds of the timestamps are shared. The
    # trials are not exchangeable, but the halves of a split are independent and each trial's
    # out-of-sample performance is symmetric about zero, so the selected trial's out-of-sample
    # rank is symmetric about the median and E[PBO] = 1/2 exactly for 10 trials. Method: 16
    # blocks, ICIR, which the volatilities affect most. Measure: mean over R = 1000, within the
    # two-sided null bound of the expanded family; every replication must have a result.
    repetitions, pbo, unavailable, shared = 1000, [], 0, []
    scale = np.linspace(0.5, 2.0, 10)
    for replication in range(repetitions):
        rng = np.random.default_rng(np.random.SeedSequence([5206, replication]))
        ics = ics_without_skill(rng, 400, 10) * scale
        ics.iloc[200:] *= 2.0
        ics = ics.mask(rng.random(ics.shape) < 0.04)
        result = backtest_overfitting(ics, statistic="ic_ir")
        unavailable += result.status != "valid"
        shared.append(result.n_timestamps)
        pbo.append(result.pbo)
    mean, spread, inside = null_bound(pbo, 0.5, Z_EXPANDED)
    record_property("unavailable", unavailable)
    record_property("mean_shared_timestamps", float(np.mean(shared)))
    record_property("mean_pbo", mean)
    record_property("sd_pbo", spread)
    assert unavailable == 0
    assert inside, {"mean": mean, "sd": spread}


@pytest.mark.statistical
@pytest.mark.slow
@pytest.mark.timeout(600)
def test_expanded_pbo_is_small_when_one_of_twenty_trials_has_skill(record_property):
    # Mechanism: 20 trials, 480 timestamps, one with a mean IC of 0.025 (a t-statistic of 3.9
    # on each half), ranked by ICIR. Its lead over the expected best of 19 trials without skill
    # (1.87 * 0.0065) is about 1.7 spreads, so it loses about 5% of the selections, and PBO is
    # about 0.03. Predeclared: mean at most 0.10 over R = 300.
    repetitions, pbo = 300, []
    for replication in range(repetitions):
        rng = np.random.default_rng(np.random.SeedSequence([5203, replication]))
        ics = ics_without_skill(rng, 480, 20, skill=[0.025] + [0.0] * 19)
        result = backtest_overfitting(ics, statistic="ic_ir")
        assert result.status == "valid"
        pbo.append(result.pbo)
    record_property("mean_pbo", float(np.mean(pbo)))
    assert np.mean(pbo) <= 0.10, float(np.mean(pbo))


@pytest.mark.statistical
@pytest.mark.slow
@pytest.mark.timeout(600)
def test_expanded_rank_stability_without_skill_over_four_periods(record_property):
    # Mechanism: 12 independent trials, 400 timestamps, four periods, ICIR. Expected mean 0;
    # bound z * s / sqrt(R) with a 99% two-sided z for this single check, R = 1000.
    values = []
    for replication in range(1000):
        rng = np.random.default_rng(np.random.SeedSequence([5204, replication]))
        result = rank_stability(ics_without_skill(rng, 400, 12), periods=4, statistic="ic_ir")
        assert result.status == "valid"
        values.append(result.rank_correlation)
    mean, spread, inside = null_bound(values, 0.0, float(norm.ppf(0.995)))
    record_property("mean_rank_correlation", mean)
    assert inside, {"mean": mean, "sd": spread}


@pytest.mark.statistical
@pytest.mark.slow
@pytest.mark.timeout(600)
def test_expanded_effective_trials_many_trials(record_property):
    # Independent: 50 trials, 1000 timestamps; expected shortfall 2500 / 4000 = 0.625, so the
    # mean of R = 100 must lie between 50 - 2 * 0.625 and 50. Sources: 8 sources of 5 trials
    # with noise 0.05, Spearman; the mean must lie within 5% of the population count.
    independent, sourced = [], []
    for replication in range(100):
        rng = np.random.default_rng(np.random.SeedSequence([5205, replication]))
        independent.append(
            effective_trials(ic_correlation(pd.DataFrame(rng.normal(size=(1000, 50)))))
        )
        sourced.append(effective_trials(ic_correlation(sourced_ics(rng, 1000, 8, 5, 0.05))))
    population = population_effective_trials(8, 5, 6 / pi * asin(1 / (1 + 0.05**2) / 2))
    record_property("mean_independent", float(np.mean(independent)))
    record_property("mean_sourced", float(np.mean(sourced)))
    record_property("population_sourced", population)
    assert 50 - 2 * 0.625 <= np.mean(independent) <= 50
    assert abs(np.mean(sourced) / population - 1) <= 0.05
