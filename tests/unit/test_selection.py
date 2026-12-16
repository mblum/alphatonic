from math import comb, log, sqrt

import numpy as np
import pandas as pd
import pytest

from alphatonic.selection import (
    MAX_BLOCKS,
    MIN_BLOCK,
    MIN_OVERLAP,
    backtest_overfitting,
    effective_trials,
    ic_correlation,
    rank_stability,
)
from tests.support.oracles import correlation as scalar_correlation
from tests.support.oracles import cscv, period_rank_correlations


def blocks_of(*columns, size=4):
    """A table whose column `name` repeats each of its values `size` times, one value per block."""
    return pd.DataFrame({name: np.repeat(values, size) for name, values in columns})


# --- Correlation between trials ------------------------------------------------------------------


@pytest.mark.parametrize("method", ["spearman", "pearson"])
def test_ic_correlation_pairwise_complete_matches_scalar_oracle(method):
    rng = np.random.default_rng(3)
    values = rng.normal(size=(12, 4))
    values[[0, 3, 7], 0] = np.nan
    values[[1, 2, 3, 4, 5, 6], 2] = np.nan  # six rows left: below the overlap of 7
    values[5, 1] = values[6, 1] = values[8, 1]  # ties in a column
    values[9, 3] = np.inf  # infinite means no IC
    ics = pd.DataFrame(values, columns=["a", "b", "c", "d"])
    result = ic_correlation(ics, method=method, min_overlap=7)
    finite = np.isfinite(values)
    for i, left in enumerate(ics.columns):
        for j, right in enumerate(ics.columns):
            both = finite[:, i] & finite[:, j]
            if i == j:
                expected = 1.0 if both.sum() >= 7 else np.nan
            elif both.sum() < 7:
                expected = np.nan
            else:
                expected = scalar_correlation(values[both, i], values[both, j], method)
            actual = result.loc[left, right]
            assert np.isnan(actual) == np.isnan(expected), (left, right)
            if not np.isnan(expected):
                assert actual == pytest.approx(expected, rel=1e-12, abs=1e-14), (left, right)
    assert list(result.index) == list(result.columns) == ["a", "b", "c", "d"]


@pytest.mark.parametrize("method", ["spearman", "pearson"])
def test_ic_correlation_without_gaps_matches_scalar_oracle(method):
    rng = np.random.default_rng(4)
    values = rng.normal(size=(40, 5))
    values[:, 4] = 0.25  # a constant IC has no correlation, not zero
    values[::5, 1] = values[::5, 0]
    result = ic_correlation(pd.DataFrame(values), method=method).to_numpy()
    for i in range(5):
        for j in range(5):
            expected = scalar_correlation(values[:, i], values[:, j], method)
            if i == j and i != 4:
                expected = 1.0
            assert np.isnan(result[i, j]) == np.isnan(expected)
            if not np.isnan(expected):
                assert result[i, j] == pytest.approx(expected, rel=1e-12, abs=1e-14)
    assert np.isnan(result[4]).all() and np.isnan(result[:, 4]).all()


def test_ic_correlation_short_table_is_missing_not_zero():
    rng = np.random.default_rng(5)
    ics = pd.DataFrame(rng.normal(size=(MIN_OVERLAP - 1, 3)))
    assert np.isnan(ic_correlation(ics).to_numpy()).all()
    assert ic_correlation(ics, min_overlap=3).notna().all().all()


@pytest.mark.parametrize(
    ("arguments", "error"),
    [
        ({"ics": np.zeros((5, 2))}, TypeError),
        ({"ics": pd.DataFrame([[1.0, 2.0]], columns=["a", "a"])}, ValueError),
        ({"ics": pd.DataFrame({"a": ["x", "y"]})}, ValueError),
        ({"method": "kendall"}, ValueError),
        ({"min_overlap": 2}, ValueError),
        ({"min_overlap": True}, ValueError),
    ],
    ids=["not-a-frame", "repeated-columns", "text", "method", "overlap-2", "overlap-bool"],
)
def test_ic_correlation_rejects_invalid_input(arguments, error):
    options = {"ics": pd.DataFrame(np.eye(4)), **arguments}
    with pytest.raises(error):
        ic_correlation(options.pop("ics"), **options)


def test_values_equal_to_twelve_decimals_are_ties_whatever_their_last_bit():
    # Rank ICs of five assets take few values; a negated trial's ICs are the negatives up to a
    # bit of rounding, which must not split ties differently in the two series.
    base = np.tile([0.1, 0.3, -0.5, 0.7, 0.3, 0.1], 6)
    nudged = np.where(np.arange(36) % 4 == 0, np.nextafter(base, np.inf), base)
    ics = pd.DataFrame({"a": base, "b": -nudged})
    assert ic_correlation(ics).loc["a", "b"] == pytest.approx(-1.0, rel=1e-12)
    assert effective_trials(ic_correlation(ics)) == pytest.approx(1.0, rel=1e-12)
    # In sample, y ties with x at 12 decimals: x, the first column, is selected.
    x = np.repeat([0.25, 0.0], 4)
    ics = pd.DataFrame({"x": x, "y": np.where(np.arange(8) == 1, np.nextafter(x, 1), x)})
    result = backtest_overfitting(ics, blocks=2)
    assert result.combinations["selected"].tolist() == ["x", "x"]
    assert result.combinations["out_of_sample_rank"].tolist() == [1.5, 1.5]


# --- Effective number of trials ------------------------------------------------------------------


def block_matrix(*sizes, within=1.0):
    matrix = np.zeros((sum(sizes), sum(sizes)))
    start = 0
    for size in sizes:
        matrix[start : start + size, start : start + size] = within
        start += size
    np.fill_diagonal(matrix, 1.0)
    return matrix


@pytest.mark.parametrize(
    ("matrix", "expected"),
    [
        (np.eye(1), 1.0),
        (np.eye(7), 7.0),
        (np.ones((5, 5)), 1.0),
        (block_matrix(3, 3, 3), 3.0),
        # Groups of unequal size count for less than their number: eigenvalues 2, 3, 4 and 0.
        (block_matrix(2, 3, 4), (sqrt(2) + sqrt(3) + 2) ** 2 / 9),
        # Eigenvalues 1 + r and 1 - r: (sqrt(1 + r) + sqrt(1 - r))**2 / 2 = 1 + sqrt(1 - r**2).
        (np.array([[1, 0.6], [0.6, 1]]), 1.8),
        (np.array([[1, -0.6], [-0.6, 1]]), 1.8),
        (np.array([[1, 0.8], [0.8, 1]]), 1.6),
        # Equicorrelation 1/2 of three: eigenvalues 2, 1/2, 1/2, so (sqrt 2 + 2 sqrt(1/2))**2 / 3.
        (block_matrix(3, within=0.5), 8 / 3),
        # Two near-copies of each of two sources, correlation 0.99 within: eigenvalues 1.99
        # twice and 0.01 twice.
        (block_matrix(2, 2, within=0.99), (2 * sqrt(1.99) + 2 * 0.1) ** 2 / 4),
        # Not positive semi-definite: eigenvalues 1 + sqrt 2, 1 and 1 - sqrt 2 (set to zero).
        (
            np.array([[1, 1, 0], [1, 1, 1], [0, 1, 1]]),
            (sqrt(1 + sqrt(2)) + 1) ** 2 / (2 + sqrt(2)),
        ),
    ],
    ids=[
        "one",
        "independent",
        "identical",
        "three-groups",
        "unequal-groups",
        "pair-0.6",
        "pair-negative",
        "pair-0.8",
        "equicorrelated",
        "near-copies",
        "not-psd",
    ],
)
def test_effective_trials_matches_eigenvalues_computed_by_hand(matrix, expected):
    assert effective_trials(matrix) == pytest.approx(expected, rel=1e-12)
    frame = pd.DataFrame(matrix)
    assert effective_trials(frame) == pytest.approx(expected, rel=1e-12)


def test_effective_trials_is_missing_for_an_empty_or_incomplete_matrix():
    assert np.isnan(effective_trials(np.empty((0, 0))))
    assert np.isnan(effective_trials(np.array([[1, np.nan], [np.nan, 1]])))


@pytest.mark.parametrize(
    "matrix",
    [np.ones((2, 3)), np.array([[1, 0.5], [0.4, 1]]), np.array([[2, 0.5], [0.5, 2]])],
    ids=["not-square", "asymmetric", "not-unit-diagonal"],
)
def test_effective_trials_rejects_matrices_that_are_not_correlations(matrix):
    with pytest.raises(ValueError, match="correlation"):
        effective_trials(matrix)


# --- Probability of backtest overfitting ---------------------------------------------------------


def test_backtest_overfitting_two_trials_that_swap_places_by_hand():
    # Two blocks of four timestamps. In block A trial a leads (1/8 against 0), in block B trial
    # b does (1/16 against -1/8). Each split selects the leader of its in-sample block, which is
    # last out of sample: rank 1 of 2, logit log(1/2), so every split overfits.
    ics = blocks_of(("a", [0.125, -0.125]), ("b", [0.0, 0.0625]))
    result = backtest_overfitting(ics, blocks=2)
    assert result.status == "valid" and result.pbo == 1.0
    assert (result.n_trials, result.n_timestamps, result.blocks, result.purge) == (2, 8, 2, 0)
    assert result.n_combinations == 2 and result.statistic == "mean"
    table = result.combinations
    assert table["selected"].tolist() == ["a", "b"]
    np.testing.assert_allclose(table["in_sample"], [0.125, 0.0625], rtol=0, atol=1e-15)
    np.testing.assert_allclose(table["out_of_sample"], [-0.125, 0.0], rtol=0, atol=1e-15)
    assert table["out_of_sample_rank"].tolist() == [1.0, 1.0]
    np.testing.assert_allclose(table["logit"], [-log(2), -log(2)], rtol=1e-15)
    # Out of sample (-1/8, 0) against in sample (1/8, 1/16): slope 0.125 / -0.0625.
    assert result.slope == pytest.approx(-2.0, rel=1e-12)
    assert result.mean_in_sample == pytest.approx(0.09375, rel=1e-12)
    assert result.mean_out_of_sample == pytest.approx(-0.0625, rel=1e-12)
    assert result.probability_of_loss == 0.5


def test_backtest_overfitting_persistent_leader_never_overfits_by_hand():
    ics = blocks_of(("a", [0.25, 0.25]), ("b", [0.0, 0.0]), ("c", [-0.25, 0.125]))
    result = backtest_overfitting(ics, blocks=2)
    assert result.pbo == 0.0 and result.combinations["selected"].tolist() == ["a", "a"]
    assert result.combinations["out_of_sample_rank"].tolist() == [3.0, 3.0]
    np.testing.assert_allclose(result.combinations["logit"], [log(3), log(3)], rtol=1e-15)
    assert result.probability_of_loss == 0.0


def test_backtest_overfitting_median_rank_counts_as_overfit_by_hand():
    # Split {A} selects a, which is second of three in block B: logit log(2 / 2) = 0, which
    # counts. Split {B} selects b, last in block A.
    ics = blocks_of(("a", [0.25, 0.125]), ("b", [0.0, 0.25]), ("c", [0.125, 0.0]))
    result = backtest_overfitting(ics, blocks=2)
    assert result.combinations["out_of_sample_rank"].tolist() == [2.0, 1.0]
    np.testing.assert_allclose(result.combinations["logit"], [0.0, -log(3)], atol=1e-15)
    assert result.pbo == 1.0


def test_backtest_overfitting_ties_select_first_column_and_share_ranks_by_hand():
    # a and a2 are the same trial run twice: a ties with a2 in sample and is selected, and
    # out of sample both share ranks 1 and 2, so a's rank is 1.5.
    ics = blocks_of(("a", [0.25, 0.0]), ("a2", [0.25, 0.0]), ("b", [0.0, 0.25]))
    result = backtest_overfitting(ics, blocks=2)
    assert result.combinations["selected"].tolist() == ["a", "b"]
    assert result.combinations["out_of_sample_rank"].tolist() == [1.5, 1.0]
    assert result.combinations["logit"].iloc[0] == pytest.approx(log(1.5 / 2.5), rel=1e-15)


@pytest.mark.parametrize(
    ("rows", "trials", "blocks", "statistic", "purge", "duplicate"),
    [
        (16, 2, 4, "mean", 0, False),
        (40, 3, 4, "mean", 0, False),
        (53, 5, 6, "mean", 2, False),
        (57, 4, 6, "ic_ir", 1, False),
        (48, 6, 8, "mean", 0, True),
        (66, 3, 8, "ic_ir", 3, True),
    ],
    ids=["minimal", "even-blocks", "uneven-purged", "ic-ir", "duplicates", "ic-ir-duplicates"],
)
def test_backtest_overfitting_matches_brute_force_oracle(
    rows, trials, blocks, statistic, purge, duplicate
):
    rng = np.random.default_rng(rows * 100 + trials)
    values = rng.normal(0, 0.1, size=(rows + 3, trials)) + np.linspace(0, 0.02, trials)
    if duplicate:
        values[:, -1] = values[:, 0]
    values[[2, 9, rows], rng.integers(0, trials, 3)] = np.nan  # rows lacking an IC are left out
    ics = pd.DataFrame(values, columns=[f"t{j}" for j in range(trials)])
    pbo, splits = cscv(values, blocks, statistic, purge)
    result = backtest_overfitting(ics, blocks=blocks, statistic=statistic, purge=purge)
    assert result.status == "valid" and result.n_timestamps == rows
    assert result.n_combinations == len(splits) == comb(blocks, blocks // 2)
    table = result.combinations
    assert table["selected"].tolist() == [f"t{best}" for best, *_ in splits]
    for column, position in [("in_sample", 1), ("out_of_sample", 2), ("logit", 4)]:
        expected = [split[position] for split in splits]
        np.testing.assert_allclose(table[column], expected, rtol=1e-12, atol=1e-14)
    assert table["out_of_sample_rank"].tolist() == [split[3] for split in splits]
    assert result.pbo == pbo
    inside, outside = np.array([s[1] for s in splits]), np.array([s[2] for s in splits])
    expected_slope = np.cov(inside, outside, ddof=0)[0, 1] / np.var(inside)
    assert result.slope == pytest.approx(expected_slope, rel=1e-10)
    assert result.probability_of_loss == np.mean(outside < 0)


def test_backtest_overfitting_mean_ignores_shocks_common_to_every_trial():
    rng = np.random.default_rng(8)
    ics = pd.DataFrame(rng.normal(0, 0.1, size=(96, 5)))
    shocked = ics.add(rng.normal(0, 0.3, size=96), axis=0)
    plain, common = backtest_overfitting(ics, blocks=8), backtest_overfitting(shocked, blocks=8)
    assert plain.pbo == common.pbo
    assert plain.combinations["selected"].tolist() == common.combinations["selected"].tolist()


@pytest.mark.parametrize(
    ("trials", "rows", "purge", "status"),
    [
        (1, 64, 0, "too_few_trials"),
        (0, 64, 0, "too_few_trials"),
        (3, 16 * MIN_BLOCK - 1, 0, "too_few_timestamps"),
        (3, 16 * MIN_BLOCK, 0, "valid"),
        (3, 16 * MIN_BLOCK + 2 * 15 - 1, 2, "too_few_timestamps"),
        (3, 16 * MIN_BLOCK + 2 * 15, 2, "valid"),
    ],
)
def test_backtest_overfitting_unavailable_is_missing_with_a_status(trials, rows, purge, status):
    rng = np.random.default_rng(9)
    result = backtest_overfitting(pd.DataFrame(rng.normal(size=(rows, trials))), purge=purge)
    assert result.status == status
    if status != "valid":
        assert np.isnan(result.pbo) and np.isnan(result.slope)
        assert np.isnan(result.probability_of_loss) and result.n_combinations == 0
        assert result.combinations.empty
    assert "BacktestOverfitting(pbo=" in repr(result)


def test_backtest_overfitting_ic_ir_of_a_constant_half_is_undefined():
    values = np.random.default_rng(10).normal(size=(16, 2))
    values[:8, 0] = 0.1  # trial 0 does not vary in the first two of four blocks
    result = backtest_overfitting(pd.DataFrame(values), blocks=4, statistic="ic_ir")
    assert result.status == "undefined_statistic" and np.isnan(result.pbo)
    assert backtest_overfitting(pd.DataFrame(values), blocks=4).status == "valid"


@pytest.mark.parametrize(
    "options",
    [
        {"blocks": 3},
        {"blocks": 0},
        {"blocks": MAX_BLOCKS + 2},
        {"blocks": True},
        {"blocks": 2.0},
        {"statistic": "sharpe"},
        {"purge": -1},
        {"purge": False},
    ],
    ids=["odd", "zero", "too-many", "bool", "float", "statistic", "negative-purge", "bool-purge"],
)
def test_backtest_overfitting_rejects_invalid_options(options):
    with pytest.raises(ValueError):
        backtest_overfitting(pd.DataFrame(np.zeros((100, 3))), **options)


# --- Rank stability ------------------------------------------------------------------------------


def test_rank_stability_two_halves_by_hand():
    # Ranks 1, 2, 3, 4 in the first half and 2, 1, 4, 3 in the second: rho = 1 - 6 * 4 / 60.
    ics = blocks_of(
        ("a", [0.125, 0.25]), ("b", [0.25, 0.125]), ("c", [0.375, 0.5]), ("d", [0.5, 0.375])
    )
    ics.index = pd.date_range("2024-01-01", periods=8, tz="UTC")
    result = rank_stability(ics)
    assert result.status == "valid" and result.rank_correlation == pytest.approx(0.6, rel=1e-12)
    assert (result.n_trials, result.n_timestamps, result.periods, result.purge) == (4, 8, 2, 0)
    assert list(result.performance.index) == [ics.index[0], ics.index[4]]
    np.testing.assert_allclose(result.performance.loc[ics.index[4]], [0.25, 0.125, 0.5, 0.375])
    assert list(result.rank_correlations.index) == [ics.index[4]]
    assert "RankStability(rank_correlation=0.6" in repr(result)


@pytest.mark.parametrize(
    ("rows", "trials", "periods", "statistic", "purge"),
    [(30, 5, 3, "mean", 1), (45, 6, 4, "ic_ir", 2), (24, 3, 2, "mean", 0)],
)
def test_rank_stability_matches_scalar_oracle(rows, trials, periods, statistic, purge):
    rng = np.random.default_rng(rows + trials)
    values = rng.normal(0, 0.1, size=(rows + 1, trials)) + np.linspace(0, 0.05, trials)
    values[4, 1] = np.nan
    expected = period_rank_correlations(values, periods, statistic, purge)
    result = rank_stability(pd.DataFrame(values), periods=periods, statistic=statistic, purge=purge)
    assert result.status == "valid" and result.n_timestamps == rows
    np.testing.assert_allclose(result.rank_correlations, expected, rtol=1e-12, atol=1e-14)
    assert result.rank_correlation == pytest.approx(np.mean(expected), rel=1e-12, abs=1e-14)


@pytest.mark.parametrize(
    ("trials", "rows", "statistic", "status"),
    [
        (2, 40, "mean", "too_few_trials"),
        (3, 2 * MIN_BLOCK - 1, "mean", "too_few_timestamps"),
        (3, 2 * MIN_BLOCK, "mean", "valid"),
        (3, 40, "same", "constant_performance"),
        (3, 40, "flat", "undefined_statistic"),
    ],
)
def test_rank_stability_unavailable_is_missing_with_a_status(trials, rows, statistic, status):
    values = np.random.default_rng(11).normal(size=(rows, trials))
    if statistic == "same":
        values[:] = values[:, :1]
    if statistic == "flat":
        values[:20, 0] = 0.5
    options = {"statistic": "ic_ir" if statistic == "flat" else "mean"}
    result = rank_stability(pd.DataFrame(values), **options)
    assert result.status == status
    assert np.isnan(result.rank_correlation) == (status != "valid")


@pytest.mark.parametrize(
    "options", [{"periods": 1}, {"periods": True}, {"statistic": "median"}, {"purge": -2}]
)
def test_rank_stability_rejects_invalid_options(options):
    with pytest.raises(ValueError):
        rank_stability(pd.DataFrame(np.zeros((40, 3))), **options)
