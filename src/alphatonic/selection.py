"""Check a family of trials for selection effects from the ICs their evaluations saved.

A [`Study`][alphatonic.Study] multiplies each p-value by the number of trials in its family. That
count treats every trial as a separate chance of a false discovery, which over-penalises variants
that are nearly the same signal, and it says nothing about whether the variant that looks best
keeps its place on other data. Every saved evaluation holds its cross-sectional rank IC at each
timestamp, and three checks need nothing more:

- [`ic_correlation`][alphatonic.selection.ic_correlation] and
  [`effective_trials`][alphatonic.selection.effective_trials]: how correlated the trials' IC
  series are, and how many independent trials they are worth (Galwey, 2009).
- [`backtest_overfitting`][alphatonic.selection.backtest_overfitting]: how often the trial that
  performs best in sample ranks at or below the median out of sample, by combinatorially
  symmetric cross-validation (Bailey, Borwein, López de Prado and Zhu, 2017).
- [`rank_stability`][alphatonic.selection.rank_stability]: how well the trials' ranking in one
  period predicts their ranking in the next.

Each function takes a table of ICs with one row per timestamp and one column per trial, such as
[`Study.ic_by_timestamp`][alphatonic.Study.ic_by_timestamp] returns, so the checks also work on a
subset of a family or on evaluations kept outside a study. `NaN` means no IC. A check that cannot
be computed is `NaN` with a `status`, never zero. ICs, and performances, that agree to 12 decimal
places are equal when they are ranked or compared: rank ICs of small cross-sections take few
distinct values, and rounding error must not split their ties.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations
from math import comb
from pathlib import Path
from typing import Any, Final, Literal

import numpy as np
import pandas as pd

from alphatonic.persistence import load_ic
from alphatonic.stats import BLOCK_ROWS, ZERO_TOLERANCE, average_ranks, correlations

MIN_OVERLAP: Final = 30
"""Fewest timestamps at which two trials must both have an IC for their correlation to be given.

The standard error of a correlation near zero is about `1 / sqrt(n)` for `n` timestamps, 0.18 at
30; fewer leave the correlation too noisy to say how alike two trials are."""

MIN_BLOCK: Final = 4
"""Fewest timestamps in each block of `backtest_overfitting` and each period of `rank_stability`."""

MAX_BLOCKS: Final = 24
"""Most blocks `backtest_overfitting` accepts, which evaluates C(24, 12) = 2,704,156 splits."""

Statistic = Literal["mean", "ic_ir"]
"""How a trial's performance on a set of timestamps is measured: its mean IC, or the mean divided
by the standard deviation (the ICIR, not annualised), which ranks trials as their t-statistics
without a dependence correction do."""

_STATUS_TOLERANCE: Final = 1e-12
"""A standard deviation at or below this is zero, as in `summarize_ic`."""

_DECIMALS: Final = 12
"""Values that agree to this many decimal places are equal when they are ranked or compared.

Rank ICs of small cross-sections take few distinct values, and the same value computed twice can
differ in the last bit; without this, rounding would decide ties."""

_CHUNK: Final = 1 << 21
"""Values held at once by the combination loop of `backtest_overfitting`."""


@dataclass(eq=False)
class BacktestOverfitting:
    """The probability of backtest overfitting of a set of trials, and the splits behind it.

    The timestamps at which every trial has an IC are cut into `blocks` consecutive blocks. Each
    of the C(blocks, blocks / 2) ways of taking half of them is one split: the trial with the best
    performance on that half (in sample) is selected, and its rank among all trials on the other
    half (out of sample) is recorded. The splits are listed in `combinations`; the other fields
    summarise them. Without a result (`status` other than `valid`) the numbers are `NaN`,
    `n_combinations` is 0 and `combinations` is empty.
    """

    pbo: float
    """Share of the splits whose selected trial ranks at or below the median out of sample (its
    logit is at most 0): the probability of backtest overfitting. About one half when no trial is
    better than the others; with an odd number of trials `n`, the median rank also counts, which
    makes it `(n + 1) / (2 * n)`."""

    status: str
    """`valid`; `too_few_trials` with fewer than two trials; `too_few_timestamps` with fewer than
    `MIN_BLOCK` timestamps per block after the purge; `undefined_statistic` when the `ic_ir` of a
    trial is undefined on some half because its IC does not vary there."""

    n_trials: int
    """Trials compared: the columns of the table of ICs."""

    n_timestamps: int
    """Timestamps at which every trial has an IC, before the purge."""

    blocks: int
    """Consecutive blocks the timestamps are cut into."""

    purge: int
    """Timestamps left out between consecutive blocks."""

    statistic: str
    """The performance measure: `mean` or `ic_ir`."""

    n_combinations: int
    """Splits evaluated: C(blocks, blocks / 2)."""

    slope: float
    """Least-squares slope of the selected trial's out-of-sample performance on its in-sample
    performance across the splits. Negative when the trials that look best in sample do worse
    out of sample; `NaN` if the in-sample performance does not vary."""

    mean_in_sample: float
    """Mean over the splits of the selected trial's in-sample performance."""

    mean_out_of_sample: float
    """Mean over the splits of the selected trial's out-of-sample performance."""

    probability_of_loss: float
    """Share of the splits whose selected trial has a negative mean IC out of sample."""

    combinations: pd.DataFrame
    """One row per split, in the order `itertools.combinations(range(blocks), blocks // 2)`
    lists the in-sample blocks (numbered from 0 in time order): `selected` (the column label of
    the trial selected), `in_sample` and `out_of_sample` (its performance on each half),
    `out_of_sample_rank` (its rank among the trials out of sample, from 1 for the worst to
    `n_trials` for the best, ties sharing their average rank) and `logit`
    (`log(rank / (n_trials + 1 - rank))`)."""

    def __repr__(self) -> str:
        """Summarise the result without the table of splits."""
        return (
            f"BacktestOverfitting(pbo={self.pbo:.4g}, status={self.status!r}, "
            f"n_trials={self.n_trials}, n_timestamps={self.n_timestamps}, blocks={self.blocks}, "
            f"purge={self.purge}, statistic={self.statistic!r}, "
            f"n_combinations={self.n_combinations})"
        )


@dataclass(eq=False)
class RankStability:
    """How well the trials' ranking in one period predicts their ranking in the next.

    The timestamps at which every trial has an IC are cut into `periods` consecutive periods, the
    trials' performance is measured in each, and consecutive periods are compared by the
    Spearman correlation of the trials' performance. Without a result (`status` other than
    `valid`) `rank_correlation` is `NaN`, and the tables hold what could be computed.
    """

    rank_correlation: float
    """The mean of `rank_correlations`; with two periods, the one correlation."""

    status: str
    """`valid`; `too_few_trials` with fewer than three trials; `too_few_timestamps` with fewer
    than `MIN_BLOCK` timestamps per period after the purge; `undefined_statistic` when the
    `ic_ir` of a trial is undefined in some period; `constant_performance` when every trial
    performs the same in some period."""

    n_trials: int
    """Trials compared: the columns of the table of ICs."""

    n_timestamps: int
    """Timestamps at which every trial has an IC, before the purge."""

    periods: int
    """Consecutive periods compared."""

    purge: int
    """Timestamps left out between consecutive periods."""

    statistic: str
    """The performance measure: `mean` or `ic_ir`."""

    performance: pd.DataFrame
    """Each trial's performance (columns) in each period (rows, indexed by the period's first
    timestamp)."""

    rank_correlations: pd.Series
    """The Spearman correlation between each period and the one before, indexed by the later
    period's first timestamp."""

    def __repr__(self) -> str:
        """Summarise the result without its tables."""
        return (
            f"RankStability(rank_correlation={self.rank_correlation:.4g}, "
            f"status={self.status!r}, n_trials={self.n_trials}, "
            f"n_timestamps={self.n_timestamps}, periods={self.periods}, purge={self.purge}, "
            f"statistic={self.statistic!r})"
        )


def ic_correlation(
    ics: pd.DataFrame, *, method: str = "spearman", min_overlap: int = MIN_OVERLAP
) -> pd.DataFrame:
    """Correlate the IC series of every pair of trials.

    Each pair is correlated over the timestamps at which both have an IC, so different pairs can
    use different timestamps. A matrix of such pairwise correlations need not be positive
    semi-definite; correlate `ics.dropna()` instead to use only the timestamps at which every
    trial has an IC, which gives one that is.

    Args:
        ics: ICs with one row per timestamp and one column per trial; `NaN` means no IC.
        method: `spearman` (the correlation of the ranks of the shared timestamps, ties sharing
            their average rank) or `pearson`.
        min_overlap: Fewest shared timestamps a correlation needs; at least 3.

    Returns:
        A square table indexed both ways by the columns of `ics`. A pair with fewer than
            `min_overlap` shared timestamps, or whose IC does not vary over them, is `NaN`. The
            diagonal is 1 for a trial with `min_overlap` ICs that vary, and `NaN` otherwise.

    Raises:
        TypeError: If `ics` is not a DataFrame.
        ValueError: If the columns repeat, a value is not a number, `method` is unknown or
            `min_overlap` is below 3.

    Examples:
        ```python
        import numpy as np
        import pandas as pd

        from alphatonic.selection import ic_correlation

        rng = np.random.default_rng(0)
        base = rng.normal(size=250)
        ics = pd.DataFrame({"a": base, "b": base + 0.1 * rng.normal(size=250)})
        print(ic_correlation(ics).round(2).loc["a", "b"])  # 0.99
        ```
    """
    values, labels = _values(ics)
    _check_correlation(method, min_overlap)
    if method == "spearman":
        values = np.round(values, _DECIMALS)
    n = values.shape[1]
    finite = np.isfinite(values)
    high = np.max(np.where(finite, values, -np.inf), axis=0, initial=-np.inf)
    low = np.min(np.where(finite, values, np.inf), axis=0, initial=np.inf)
    defined = (finite.sum(axis=0) >= min_overlap) & (high > low)
    if finite.all():
        matrix = _complete_correlation(values, method, defined)
    else:
        matrix = np.full((n, n), np.nan)
        left, right = np.triu_indices(n, k=1)
        for start in range(0, len(left), BLOCK_ROWS):
            i, j = left[start : start + BLOCK_ROWS], right[start : start + BLOCK_ROWS]
            overlap = (finite[:, i] & finite[:, j]).sum(axis=0)
            pair = correlations(values[:, i], values[:, j], method)
            matrix[i, j] = matrix[j, i] = np.where(overlap >= min_overlap, pair, np.nan)
    matrix[np.diag_indices(n)] = np.where(defined, 1.0, np.nan)
    return pd.DataFrame(matrix, index=pd.Index(labels), columns=pd.Index(labels))


def effective_trials(correlation: pd.DataFrame | np.ndarray) -> float:
    """Return the effective number of independent trials of a correlation matrix (Galwey, 2009).

    With `lambda_i` the eigenvalues of the matrix, negative ones set to zero, the effective
    number is

        (sum_i sqrt(lambda_i)) ** 2 / sum_i lambda_i

    It is `n` for `n` uncorrelated trials, 1 for `n` identical ones, `k` for `k` groups of the
    same size whose trials are identical within a group and uncorrelated between groups, and in
    between otherwise: for two trials with correlation `r`, `1 + sqrt(1 - r ** 2)`. Groups of
    different sizes count for less than their number: a trial run five times beside one other
    trial counts as `(sqrt(5) + 1) ** 2 / 6`, about 1.75. It counts negatively correlated trials
    as alike, as two-sided p-values do. Eigenvalues below the rounding error of the computation
    (the largest times `n` times machine epsilon) count as zero.

    The formula assumes a positive semi-definite matrix, such as a correlation over the
    timestamps at which every trial has an IC. Setting negative eigenvalues to zero, as Galwey
    proposes, makes it usable on a pairwise matrix that is only close to one.

    Args:
        correlation: A symmetric matrix with ones on the diagonal.

    Returns:
        The effective number, between 1 and the number of trials; `NaN` if the matrix is empty
            or has a `NaN`.

    Raises:
        ValueError: If the matrix is not square and symmetric with a unit diagonal.

    Examples:
        ```python
        import numpy as np

        from alphatonic.selection import effective_trials

        print(effective_trials(np.eye(3)))  # 3.0
        print(round(effective_trials(np.array([[1, 0.6], [0.6, 1]])), 6))  # 1.8
        ```
    """
    matrix = np.asarray(correlation, dtype=float)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError(f"expected a square correlation matrix, not one of shape {matrix.shape}")
    n = len(matrix)
    if n == 0 or not np.isfinite(matrix).all():
        return float("nan")
    if np.abs(matrix - matrix.T).max() > 1e-10 or np.abs(np.diag(matrix) - 1).max() > 1e-10:
        raise ValueError("expected a symmetric correlation matrix with ones on the diagonal")
    eigenvalues = np.linalg.eigvalsh(matrix)
    tolerance = eigenvalues.max() * n * np.finfo(float).eps
    eigenvalues = np.where(eigenvalues > tolerance, eigenvalues, 0.0)
    return float(np.sqrt(eigenvalues).sum() ** 2 / eigenvalues.sum())


def backtest_overfitting(
    ics: pd.DataFrame,
    *,
    blocks: int = 16,
    statistic: Statistic = "mean",
    purge: int = 0,
) -> BacktestOverfitting:
    """Estimate the probability of backtest overfitting by combinatorially symmetric splits.

    This is the method of Bailey, Borwein, López de Prado and Zhu (2017), with each trial's IC in
    place of a strategy's return. Only timestamps at which every trial has an IC take part. They
    are cut into `blocks` consecutive blocks, of equal length or one timestamp apart, with
    `purge` timestamps left out between consecutive blocks. For each of the
    C(blocks, blocks / 2) ways of taking half of the blocks as the in-sample set, the trial with
    the best in-sample performance is selected (the first column among equals) and its rank `r`
    among the `n` trials on the other half, from 1 for the worst, is turned into the logit
    `log(r / (n + 1 - r))`. The probability of backtest overfitting is the share of logits at
    most 0: how often the selected trial does no better than the median trial out of sample.
    Every split is evaluated, so the result is deterministic.

    The ICs of nearby timestamps share price moves when the horizon is longer than one bar.
    Without a purge, the in-sample set then knows part of the out-of-sample returns at every
    block boundary, which makes selection look more reliable than it is. Pass a purge of
    `horizon - 1` to separate them, as
    [`Study.backtest_overfitting`][alphatonic.Study.backtest_overfitting] does.

    Args:
        ics: ICs with one row per timestamp in time order and one column per trial; `NaN`
            means no IC.
        blocks: Number of blocks, even, from 2 to `MAX_BLOCKS`; 16 gives 12,870 splits.
        statistic: Performance of a trial on a set of timestamps: `mean` IC, or `ic_ir`, the mean
            divided by the standard deviation.
        purge: Timestamps left out between consecutive blocks.

    Returns:
        The probability and the splits behind it. It needs at least two trials and
            `blocks * MIN_BLOCK + purge * (blocks - 1)` timestamps at which every trial has an IC.

    Raises:
        TypeError: If `ics` is not a DataFrame.
        ValueError: If the columns repeat, a value is not a number, or an option is invalid.

    Examples:
        ```python
        import numpy as np
        import pandas as pd

        from alphatonic.selection import backtest_overfitting

        rng = np.random.default_rng(1)
        ics = pd.DataFrame(rng.normal(0, 0.1, size=(400, 10)))  # ten trials without skill
        result = backtest_overfitting(ics)
        print(result.status, result.n_combinations)  # valid 12870
        ```
    """
    _check_blocks(blocks, "blocks", even=True)
    _check_statistic(statistic)
    _check_purge(purge)
    values, labels, _ = _common(ics)
    n_timestamps, n_trials = values.shape
    shape: dict[str, Any] = {
        "n_trials": n_trials,
        "n_timestamps": n_timestamps,
        "blocks": blocks,
        "purge": purge,
        "statistic": statistic,
    }
    if n_trials < 2:
        return _no_overfitting("too_few_trials", shape)
    if n_timestamps < blocks * MIN_BLOCK + purge * (blocks - 1):
        return _no_overfitting("too_few_timestamps", shape)
    sums, squares, counts, centre = _block_moments(values, _blocks(n_timestamps, blocks, purge))
    splits = _splits(blocks)
    selected = np.empty(len(splits), dtype=np.intp)
    inside = np.empty(len(splits))
    outside = np.empty(len(splits))
    rank = np.empty(len(splits))
    step = max(1, _CHUNK // n_trials)
    for start in range(0, len(splits), step):
        part = slice(start, start + step)
        own_blocks, other_blocks = splits[part], 1.0 - splits[part]
        own = _statistic(
            *(_combine(own_blocks, moment) for moment in (sums, squares, counts)),
            centre,
            statistic,
        )
        rest = _statistic(
            *(_combine(other_blocks, moment) for moment in (sums, squares, counts)),
            centre,
            statistic,
        )
        if np.isnan(own).any() or np.isnan(rest).any():
            return _no_overfitting("undefined_statistic", shape)
        best = np.argmax(np.round(own, _DECIMALS), axis=1)
        rows = np.arange(len(best))
        settled = np.round(rest, _DECIMALS)
        mark = settled[rows, best]
        below = (settled < mark[:, None]).sum(axis=1)
        tied = (settled == mark[:, None]).sum(axis=1)
        selected[part], inside[part], outside[part] = best, own[rows, best], rest[rows, best]
        rank[part] = below + (tied + 1) / 2
    logit = np.log(rank) - np.log(n_trials + 1 - rank)
    spread = np.ptp(inside) > _STATUS_TOLERANCE * max(1.0, float(np.abs(inside).max()))
    # Sums of products rather than `@`: a multi-threaded BLAS takes longer to start than this.
    centred = inside - inside.mean()
    covariance = np.sum(centred * (outside - outside.mean()))
    slope = float(covariance / np.sum(centred * centred)) if spread else np.nan
    table = pd.DataFrame(
        {
            "selected": np.asarray(labels, dtype=object)[selected],
            "in_sample": inside,
            "out_of_sample": outside,
            "out_of_sample_rank": rank,
            "logit": logit,
        }
    )
    return BacktestOverfitting(
        # A logit is at most 0 exactly when the rank is at most (n + 1) / 2.
        pbo=float(np.mean(2 * rank <= n_trials + 1)),
        status="valid",
        **shape,
        n_combinations=len(splits),
        slope=slope,
        mean_in_sample=float(inside.mean()),
        mean_out_of_sample=float(outside.mean()),
        probability_of_loss=float(np.mean(outside < 0)),
        combinations=table,
    )


def rank_stability(
    ics: pd.DataFrame,
    *,
    periods: int = 2,
    statistic: Statistic = "mean",
    purge: int = 0,
) -> RankStability:
    """Correlate the trials' performance between consecutive periods.

    Only timestamps at which every trial has an IC take part. They are cut into `periods`
    consecutive periods, of equal length or one timestamp apart, with `purge` timestamps left out
    between consecutive periods (`horizon - 1` keeps overlapping labels apart). Each pair of
    consecutive periods is compared by the Spearman correlation of the trials' performance in
    them, ties sharing their average rank. Near 0, the ranking of the trials in one period says
    nothing about the next, which is what selecting the best of many trials without skill looks
    like; near 1, the ranking holds.

    Args:
        ics: ICs with one row per timestamp in time order and one column per trial; `NaN`
            means no IC.
        periods: Number of consecutive periods, at least 2.
        statistic: Performance of a trial in a period: `mean` IC, or `ic_ir`, the mean divided
            by the standard deviation.
        purge: Timestamps left out between consecutive periods.

    Returns:
        The correlations and the performance behind them. They need at least three trials and
            `periods * MIN_BLOCK + purge * (periods - 1)` timestamps at which every trial has an IC.

    Raises:
        TypeError: If `ics` is not a DataFrame.
        ValueError: If the columns repeat, a value is not a number, or an option is invalid.

    Examples:
        ```python
        import numpy as np
        import pandas as pd

        from alphatonic.selection import rank_stability

        rng = np.random.default_rng(2)
        skill = np.linspace(0, 0.05, 8)  # eight trials whose skill differs and persists
        ics = pd.DataFrame(skill + rng.normal(0, 0.05, size=(500, 8)))
        print(rank_stability(ics).status)  # valid
        ```
    """
    _check_blocks(periods, "periods", even=False)
    _check_statistic(statistic)
    _check_purge(purge)
    values, labels, index = _common(ics)
    n_timestamps, n_trials = values.shape
    shape: dict[str, Any] = {
        "n_trials": n_trials,
        "n_timestamps": n_timestamps,
        "periods": periods,
        "purge": purge,
        "statistic": statistic,
    }
    if n_trials < 3 or n_timestamps < periods * MIN_BLOCK + purge * (periods - 1):
        status = "too_few_trials" if n_trials < 3 else "too_few_timestamps"
        return RankStability(
            rank_correlation=np.nan,
            status=status,
            **shape,
            performance=pd.DataFrame(columns=pd.Index(labels), dtype=float),
            rank_correlations=pd.Series(dtype=float),
        )
    parts = _blocks(n_timestamps, periods, purge)
    starts = pd.Index([index[start] for start, _ in parts], name="start")
    sums, squares, counts, centre = _block_moments(values, parts)
    performance = _statistic(sums, squares, counts, centre, statistic)
    settled = np.round(performance, _DECIMALS)
    correlated = correlations(settled[:-1].T, settled[1:].T, "spearman")
    status = "valid"
    if np.isnan(performance).any():
        status = "undefined_statistic"
    elif np.isnan(correlated).any():
        status = "constant_performance"
    return RankStability(
        rank_correlation=float(correlated.mean()) if status == "valid" else np.nan,
        status=status,
        **shape,
        performance=pd.DataFrame(performance, index=starts, columns=pd.Index(labels)),
        rank_correlations=pd.Series(correlated, index=starts[1:], name="rank_correlation"),
    )


def read_ics(directories: Mapping[str, Path], horizon: int) -> pd.DataFrame:
    """Read the cross-sectional rank IC at `horizon` of saved evaluations into one table.

    Args:
        directories: The directory of each evaluation's tables, by the label of its column.
        horizon: The horizon, in bars.

    Returns:
        One row per timestamp at which any evaluation has a row, in time order, and one column
            per evaluation, named as in `directories`; `NaN` where an evaluation has no IC.
    """
    series = {label: load_ic(directory, horizon) for label, directory in directories.items()}
    if not series:
        empty = pd.DatetimeIndex([], tz="UTC", name="timestamp")
        return pd.DataFrame(index=empty, columns=pd.Index([], name="trial"), dtype=float)
    table = pd.concat(series, axis=1).sort_index()
    table.columns.name = "trial"
    table.index.name = "timestamp"
    return table


def _effective(
    ics: pd.DataFrame, groups: Mapping[str, list[Any]], method: str, min_overlap: int
) -> dict[str, tuple[float, int, str]]:
    """The effective number of trials of each group of columns of `ics`.

    Each is computed over the timestamps at which every trial of the group has an IC, and comes
    with the count of those timestamps and a status: `valid`, `no_trials`, `too_few_timestamps`
    or `constant_ic`.
    """
    _check_correlation(method, min_overlap)
    result = {}
    for name, members in groups.items():
        common = ics[members].dropna()
        if not members:
            result[name] = (np.nan, 0, "no_trials")
        elif len(members) == 1:
            result[name] = (1.0, len(common), "valid")
        elif len(common) < min_overlap:
            result[name] = (np.nan, len(common), "too_few_timestamps")
        else:
            matrix = ic_correlation(common, method=method, min_overlap=min_overlap)
            value = effective_trials(matrix)
            result[name] = (value, len(common), "valid" if np.isfinite(value) else "constant_ic")
    return result


def _check_correlation(method: Any, min_overlap: Any) -> None:
    if method not in ("spearman", "pearson"):
        raise ValueError(f"method must be 'spearman' or 'pearson', not {method!r}")
    if isinstance(min_overlap, bool) or not isinstance(min_overlap, int) or min_overlap < 3:
        raise ValueError(f"min_overlap must be an integer of at least 3, not {min_overlap!r}")


def _values(ics: pd.DataFrame) -> tuple[np.ndarray, list[Any]]:
    """The ICs as floats, with infinities missing, and the column labels."""
    if not isinstance(ics, pd.DataFrame):
        raise TypeError(
            f"expected a DataFrame of ICs with one column per trial, not {type(ics).__name__}"
        )
    if ics.columns.has_duplicates:
        raise ValueError("the columns of the ICs name trials and must not repeat")
    try:
        values = ics.to_numpy(dtype=float, na_value=np.nan)
    except (TypeError, ValueError) as error:
        raise ValueError("the ICs must be numbers") from error
    return np.where(np.isfinite(values), values, np.nan), list(ics.columns)


def _complete_correlation(values: np.ndarray, method: str, defined: np.ndarray) -> np.ndarray:
    """Correlate every pair of columns of a table without missing values at once.

    The same correlations as `stats.correlations` gives pair by pair: ranks (for `spearman`) are
    those of the whole column, because every pair shares every row. Pairs involving a column that
    is not `defined` are `NaN`.
    """
    if method == "spearman":
        values = average_ranks(values)
    scale = np.max(np.abs(values), axis=0, initial=0)
    scaled = values / np.where(scale > 0, scale, 1)
    centred = scaled - scaled.mean(axis=0)
    norm = np.sqrt((centred * centred).sum(axis=0))
    unit = np.divide(centred, norm, out=np.zeros(centred.shape), where=defined & (norm > 0))
    matrix = unit.T @ unit
    matrix = np.clip((matrix + matrix.T) / 2, -1, 1)
    matrix = np.where(np.abs(matrix) < ZERO_TOLERANCE, 0.0, matrix)
    return np.where(defined[:, None] & defined[None, :], matrix, np.nan)


def _common(ics: pd.DataFrame) -> tuple[np.ndarray, list[Any], pd.Index]:
    """The rows at which every trial has an IC, their labels, and the column labels."""
    values, labels = _values(ics)
    keep = np.isfinite(values).all(axis=1)
    return values[keep], labels, ics.index[keep]


def _blocks(rows: int, count: int, gap: int) -> list[tuple[int, int]]:
    """Cut `rows` into `count` consecutive blocks `gap` rows apart, as equal as they can be."""
    usable = rows - gap * (count - 1)
    size, extra = divmod(usable, count)
    parts, start = [], 0
    for block in range(count):
        stop = start + size + (block < extra)
        parts.append((start, stop))
        start = stop + gap
    return parts


@lru_cache(maxsize=4)
def _splits(blocks: int) -> np.ndarray:
    """Mark the blocks of each split: one row per way of taking half of the blocks.

    A row holds 1 for a block taken and 0 otherwise; rows follow `itertools.combinations`.
    """
    chosen = np.array(list(combinations(range(blocks), blocks // 2)), dtype=np.intp)
    splits = np.zeros((len(chosen), blocks))
    splits[np.arange(len(chosen))[:, None], chosen] = 1.0
    splits.setflags(write=False)
    return splits


def _combine(weights: np.ndarray, moments: np.ndarray) -> np.ndarray:
    """Add up the blocks' moments (blocks by columns) with each split's 0 or 1 weights.

    `einsum` instead of a matrix product: for so thin a product, starting a multi-threaded BLAS
    costs more than the arithmetic.
    """
    return np.einsum("cs,sn->cn", weights, moments)


def _block_moments(
    values: np.ndarray, parts: list[tuple[int, int]]
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Sums and sums of squares of each block of rows, about each column's overall mean.

    Centring keeps the variance of `ic_ir` free of cancellation. Returns the sums and squares
    (blocks by columns), the rows of each block (a column) and the column means.
    """
    centre = values.mean(axis=0)
    centred = values - centre
    sums = np.array([centred[start:stop].sum(axis=0) for start, stop in parts])
    squares = np.array([(centred[start:stop] ** 2).sum(axis=0) for start, stop in parts])
    counts = np.array([[stop - start] for start, stop in parts], dtype=float)
    return sums, squares, counts, centre


def _statistic(
    sums: np.ndarray, squares: np.ndarray, counts: np.ndarray, centre: np.ndarray, statistic: str
) -> np.ndarray:
    """Performance from centred sums: the mean, or the mean over the standard deviation."""
    shift = sums / counts
    mean = shift + centre
    if statistic == "mean":
        return mean
    variance = (squares - sums * shift) / (counts - 1)
    std = np.sqrt(np.maximum(variance, 0.0))
    return np.divide(mean, std, out=np.full(mean.shape, np.nan), where=std > _STATUS_TOLERANCE)


def _no_overfitting(status: str, shape: dict[str, Any]) -> BacktestOverfitting:
    columns = ["selected", "in_sample", "out_of_sample", "out_of_sample_rank", "logit"]
    return BacktestOverfitting(
        pbo=np.nan,
        status=status,
        **shape,
        n_combinations=0,
        slope=np.nan,
        mean_in_sample=np.nan,
        mean_out_of_sample=np.nan,
        probability_of_loss=np.nan,
        combinations=pd.DataFrame(columns=columns),
    )


def _check_blocks(value: Any, name: str, *, even: bool) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 2:
        raise ValueError(f"{name} must be an integer of at least 2, not {value!r}")
    if even and (value % 2 or value > MAX_BLOCKS):
        raise ValueError(
            f"{name} must be even and at most {MAX_BLOCKS}, not {value}; "
            f"C({MAX_BLOCKS}, {MAX_BLOCKS // 2}) = {comb(MAX_BLOCKS, MAX_BLOCKS // 2):,} splits"
        )


def _check_statistic(statistic: Any) -> None:
    if statistic not in ("mean", "ic_ir"):
        raise ValueError(f"statistic must be 'mean' or 'ic_ir', not {statistic!r}")


def _check_purge(purge: Any) -> None:
    if isinstance(purge, bool) or not isinstance(purge, int) or purge < 0:
        raise ValueError(f"purge must be a non-negative integer, not {purge!r}")


__all__ = [
    "MAX_BLOCKS",
    "MIN_BLOCK",
    "MIN_OVERLAP",
    "BacktestOverfitting",
    "RankStability",
    "Statistic",
    "backtest_overfitting",
    "effective_trials",
    "ic_correlation",
    "rank_stability",
]
