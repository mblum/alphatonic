"""Time-series IC: how well an asset's scores predict its own returns over time."""

from __future__ import annotations

from dataclasses import dataclass
from typing import cast

import numpy as np
import pandas as pd

from alphatonic.config import TS_METHODS, EvaluationConfig, parse_duration
from alphatonic.progress import ProgressFactory, silent, track
from alphatonic.returns import label_endpoints
from alphatonic.stats import (
    ZERO_TOLERANCE,
    ResampledCorrelations,
    bucket_means,
    correlations,
    cosine_parts,
    ewc_dof,
    ewc_long_run_variance,
    standardized_products,
    t_p_value,
)

TABLES = ("assets", "monthly", "rolling", "summary", "quantiles")


@dataclass
class TimeSeriesEvaluation:
    """Time-series results, one table per view.

    Every table except `summary` and `quantiles` has one row per asset, horizon and method (and
    window, for `monthly` and `rolling`); see the results reference for the columns.
    """

    assets: pd.DataFrame
    """Full-period IC per asset with eligibility, monthly statistics, bootstrap intervals and
    t-tests."""

    monthly: pd.DataFrame
    """IC recomputed inside each UTC calendar month."""

    rolling: pd.DataFrame
    """IC recomputed inside trailing windows."""

    summary: pd.DataFrame
    """Equal-asset summaries per horizon and method, with bootstrap intervals and t-tests."""

    quantiles: pd.DataFrame
    """Mean return by score bucket within each eligible asset."""

    def tables(self) -> dict[str, pd.DataFrame]:
        """Return the tables by name."""
        return {name: getattr(self, name) for name in TABLES}


WINDOW_COLUMNS = [
    "asset",
    "horizon",
    "method",
    "window_start",
    "window_end",
    "complete",
    "n_expected",
    "n_pairs",
    "boundary_excluded",
    "pair_coverage",
    "long_fraction",
    "status",
    "first_pair",
    "last_pair",
    "ic",
    "ic_timing",
    "ic_static",
]


def _varies(values: np.ndarray, finite: np.ndarray) -> np.ndarray:
    """Whether each column has at least two distinct values among its finite pairs."""
    high = np.max(np.where(finite, values, -np.inf), axis=0, initial=-np.inf)
    low = np.min(np.where(finite, values, np.inf), axis=0, initial=np.inf)
    return high > low


def _first_reason(conditions: list[np.ndarray], reasons: list) -> np.ndarray:
    """Label each entry with the reason of its first true condition, or `valid`."""
    # Chained `where` calls: `np.select` costs more than the work in a small window.
    status = np.asarray("valid", dtype=object)
    for condition, reason in zip(reversed(conditions), reversed(reasons), strict=True):
        status = np.where(condition, reason, status)
    return status


def _nonzero(values: np.ndarray, finite: np.ndarray) -> np.ndarray:
    """Whether each column has a non-zero value among its finite pairs."""
    return (finite & (values != 0)).any(axis=0)


_UNBOUNDED = np.iinfo(np.int64).max // 4
"""Row of the last price of an asset whose listing is not known: later than any label ends."""


@dataclass(frozen=True)
class Listing:
    """Each asset's listed life: the rows of its first and last price on the evaluation grid.

    An asset priced before the grid starts has its first price at row 0, so a gap at the start
    of the grid counts as missing data rather than as a later listing. One never priced has its
    first price after the grid and its last before it, so it is listed at no row.
    """

    first: np.ndarray
    last: np.ndarray

    @classmethod
    def of(cls, history: pd.DataFrame, grid: pd.DatetimeIndex) -> Listing:
        """Find each column's first and last price in `history`, as rows of `grid`.

        Args:
            history: Prices up to the end of the grid, including rows before its start.
            grid: The bars of the evaluation window, in time order.
        """
        priced = history.notna().to_numpy()
        if not len(priced):
            return cls(first=np.full(priced.shape[1], len(grid)), last=np.full(priced.shape[1], -1))
        stamps = cast(pd.DatetimeIndex, history.index).as_unit("ns").view("int64")
        rows = grid.as_unit("ns").view("int64")
        ever = priced.any(axis=0)
        first = stamps[priced.argmax(axis=0)]
        last = stamps[len(priced) - 1 - priced[::-1].argmax(axis=0)]
        return cls(
            first=np.where(ever, np.searchsorted(rows, first, side="left"), len(grid)),
            last=np.where(ever, np.searchsorted(rows, last, side="right") - 1, -1),
        )

    @classmethod
    def throughout(cls, assets: int) -> Listing:
        """Treat every asset as listed before the grid starts and after it ends."""
        return cls(first=np.zeros(assets, dtype=int), last=np.full(assets, _UNBOUNDED))


@dataclass(frozen=True)
class WindowData:
    """Scores, targets and timestamps of one horizon as arrays, converted once for all windows.

    Times are nanoseconds since the epoch (UTC). A row without a label has the largest `int64`
    as its label end, so it never ends inside a window.
    """

    assets: np.ndarray
    scores: np.ndarray
    returns: np.ndarray
    stamps: np.ndarray
    label_ends: np.ndarray
    listing: Listing
    members: np.ndarray | None = None
    """Point-in-time universe: `True` where the asset is a member at a row. `None` for none."""

    @classmethod
    def of(
        cls,
        x: pd.DataFrame,
        y: pd.DataFrame,
        endpoints: pd.DatetimeIndex,
        listing: Listing | None = None,
        members: pd.DataFrame | None = None,
    ) -> WindowData:
        """Convert scores `x`, targets `y` and the label end of each row (`NaT` for none).

        `listing` gives the rows of each asset's first and last price; by default every asset is
        listed throughout. `members` says where each asset is in the universe, on the rows and
        columns of `x`; by default every asset is a member throughout.
        """
        ends = pd.DatetimeIndex(endpoints).as_unit("ns")
        return cls(
            assets=x.columns.to_numpy(),
            scores=x.to_numpy(float),
            returns=y.to_numpy(float),
            stamps=cast(pd.DatetimeIndex, x.index).as_unit("ns").view("int64"),
            label_ends=np.where(ends.isna(), np.iinfo(np.int64).max, ends.view("int64")),
            listing=Listing.throughout(x.shape[1]) if listing is None else listing,
            members=None if members is None else members.to_numpy(bool),
        )


def _rows_between(
    rows: np.ndarray, low: np.ndarray, high: np.ndarray, members: np.ndarray | None = None
) -> np.ndarray:
    """Count, for each asset, the sorted `rows` that lie in `[low, high]`.

    Given `members`, a row counts for an asset only where it is a member.
    """
    if members is None:
        counts = np.searchsorted(rows, high, side="right") - np.searchsorted(rows, low, side="left")
        return np.maximum(counts, 0)
    inside = (rows[:, None] >= low) & (rows[:, None] <= high) & members[rows]
    return inside.sum(axis=0)


def window_arrays(
    data: WindowData,
    config: EvaluationConfig,
    horizon: int,
    start: pd.Timestamp,
    end: pd.Timestamp,
    *,
    complete: bool = True,
) -> dict[str, np.ndarray]:
    """Compute each asset's IC inside the half-open window `[start, end)`, as column arrays.

    A bar takes part only if its label also ends inside the window. Rows that are in the window
    but whose label ends outside it are counted in `boundary_excluded`. The arrays hold one
    entry per asset and method, assets first, in the order of `WINDOW_COLUMNS`; timestamps are
    `datetime64[ns]` in UTC.

    An asset is judged on the part of the window in which it is listed, from its first price to
    its last (`data.listing`). It needs `min_horizons` horizons of listed bars, `min_pairs`
    pairs, and pairs at `min_coverage` of its expected bars: those whose label ends inside the
    window and lies within the listing. A gap while it is listed counts as missing; the bars
    before it is listed or after it stops do not. With a point-in-time universe
    (`data.members`), only the bars at which the asset is a member count, as listed bars and as
    expected bars, and it needs `min_horizons` horizons of them.

    Eligibility is shared by the methods; what else makes an IC undefined is not. Spearman and
    Pearson need variation in scores and targets. The cosine accepts a constant score, which is
    a valid position, and needs only a non-zero value on each side. Its row also carries the
    exact split of the cosine into `ic_timing` and `ic_static`, which are `NaN` for the other
    methods.
    """
    options = config.time_series
    in_window = (data.stamps >= start.value) & (data.stamps < end.value)
    eligible = in_window & (data.label_ends < end.value)
    stamps = data.stamps[eligible]
    scores, returns = data.scores[eligible], data.returns[eligible]
    finite = np.isfinite(scores) & np.isfinite(returns)
    counts = finite.sum(axis=0)
    first_price, last_price = data.listing.first, data.listing.last
    window_rows = np.flatnonzero(in_window)
    listed = _rows_between(window_rows, first_price, last_price)
    member = _rows_between(window_rows, first_price, last_price, data.members)
    # A label from row t spans the prices of rows t + delay through t + delay + horizon, so it
    # can exist only from `delay` rows before the first price until `delay + horizon` rows
    # before the last.
    expected = _rows_between(
        np.flatnonzero(eligible),
        first_price - config.delay,
        last_price - config.delay - horizon,
        data.members,
    )
    coverage = np.divide(counts, expected, out=np.full(len(counts), np.nan), where=expected > 0)
    needed = options.min_horizons * horizon
    eligibility = _first_reason(
        [
            np.full(len(counts), not complete),
            np.full(len(counts), int(in_window.sum()) < needed),
            listed < needed,
            member < needed,
            counts < options.min_pairs,
            coverage < options.min_coverage,
        ],
        [
            "partial_window",
            "short_window",
            "short_listing",
            "short_membership",
            "insufficient_pairs",
            "low_coverage",
        ],
    )
    ineligible = eligibility != "valid"
    if ineligible.all():
        # Common for windows shorter than the eligibility rules allow, such as 30-day windows of
        # daily bars: every method reports the eligibility reason.
        centred = uncentred = eligibility
    else:
        centred = _first_reason(
            [ineligible, ~_varies(scores, finite), ~_varies(returns, finite)],
            [eligibility, "constant_signal", "constant_returns"],
        )
        uncentred = _first_reason(
            [ineligible, ~_nonzero(scores, finite), ~_nonzero(returns, finite)],
            [eligibility, "zero_signal", "zero_returns"],
        )
    status = np.column_stack([uncentred if m == "cosine" else centred for m in TS_METHODS])
    valid = status == "valid"
    ic, static = np.full(status.shape, np.nan), np.full(status.shape, np.nan)
    for j, method in enumerate(TS_METHODS):
        if not valid[:, j].any():
            continue  # Short windows often have no eligible asset; their ICs stay NaN.
        if method == "cosine":
            cosine, parts = cosine_parts(scores, returns)
            ic[:, j] = np.where(valid[:, j], cosine, np.nan)
            static[:, j] = np.where(valid[:, j], parts, np.nan)
        else:
            ic[:, j] = np.where(valid[:, j], correlations(scores, returns, method), np.nan)
    timing = ic - static
    timing = np.where(np.abs(timing) < ZERO_TOLERANCE, 0.0, timing)
    positive = (finite & (scores > 0)).sum(axis=0)
    long_fraction = np.divide(positive, counts, out=np.full(len(counts), np.nan), where=counts > 0)
    missing = np.iinfo(np.int64).min
    if len(stamps):
        first = np.where(counts > 0, stamps[finite.argmax(axis=0)], missing)
        last = np.where(counts > 0, stamps[len(stamps) - 1 - finite[::-1].argmax(axis=0)], missing)
    else:
        first = last = np.full(len(counts), missing)
    each = len(TS_METHODS)
    rows = len(counts) * each
    return {
        "asset": np.repeat(data.assets, each),
        "horizon": np.full(rows, horizon),
        "method": np.tile(TS_METHODS, len(counts)),
        "window_start": np.full(rows, start.value, dtype="int64"),
        "window_end": np.full(rows, end.value, dtype="int64"),
        "complete": np.full(rows, complete),
        "n_expected": np.repeat(expected, each),
        "n_pairs": np.repeat(counts, each),
        "boundary_excluded": np.full(rows, int(in_window.sum()) - len(stamps)),
        "pair_coverage": np.repeat(coverage, each),
        "long_fraction": np.repeat(long_fraction, each),
        "status": status.ravel(),
        "first_pair": np.repeat(first, each),
        "last_pair": np.repeat(last, each),
        "ic": ic.ravel(),
        "ic_timing": timing.ravel(),
        "ic_static": static.ravel(),
    }


def window_table(
    x: pd.DataFrame,
    y: pd.DataFrame,
    config: EvaluationConfig,
    horizon: int,
    start: pd.Timestamp,
    end: pd.Timestamp,
    endpoints: pd.DatetimeIndex,
    *,
    complete: bool = True,
    listing: Listing | None = None,
    members: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Compute one window of scores `x` and targets `y` as a table; see `window_arrays`.

    `endpoints` holds the timestamp at which each row of `x` has its label end (`NaT` where it
    has none), `listing` the rows of each asset's first and last price (by default, every
    asset is listed throughout), and `members` where each asset is in the universe (by
    default, everywhere).
    """
    data = WindowData.of(x, y, endpoints, listing, members)
    return _table([window_arrays(data, config, horizon, start, end, complete=complete)])


def _table(windows: list[dict[str, np.ndarray]]) -> pd.DataFrame:
    """Stack windows into one table with timezone-aware timestamp columns."""
    if not windows:
        return pd.DataFrame(columns=WINDOW_COLUMNS)
    columns: dict[str, np.ndarray | pd.DatetimeIndex] = {
        name: np.concatenate([w[name] for w in windows]) for name in WINDOW_COLUMNS
    }
    for name in ("window_start", "window_end", "first_pair", "last_pair"):
        # Nanoseconds since the epoch; the smallest int64 is NaT.
        nanoseconds = np.asarray(columns[name], dtype="int64")
        columns[name] = pd.DatetimeIndex(nanoseconds.view("datetime64[ns]"), tz="UTC")
    return pd.DataFrame(columns)


def bootstrap_intervals(
    x: pd.DataFrame,
    y: pd.DataFrame,
    assets: pd.DataFrame,
    config: EvaluationConfig,
    horizon: int,
    progress: ProgressFactory = silent,
) -> tuple[dict, dict]:
    """Bootstrap percentile intervals with circular paired blocks.

    The same sampled time indices serve every asset and every method, so cross-asset dependence
    is preserved, and the set of eligible assets is fixed across draws. A method without eligible
    assets reports `no_eligible_assets`.

    Returns:
        Per-asset results keyed by `(method, asset)` and aggregate results keyed by method.
    """
    options = config.time_series
    n = len(x)
    block = max(horizon, options.block_bars or int(np.ceil(n ** (1 / 3))))
    asset_results, aggregate_results = {}, {}
    for method in TS_METHODS:
        aggregate_results[method] = {
            "bootstrap_block_bars": block,
            "bootstrap_samples": options.bootstrap_samples,
            "bootstrap_valid": 0,
            "bootstrap_status": "disabled",
            "ci95_lower": np.nan,
            "ci95_upper": np.nan,
        }
    if not options.bootstrap_samples:
        return asset_results, aggregate_results
    if n < 5 * block:
        for result in aggregate_results.values():
            result["bootstrap_status"] = "too_few_blocks"
        return asset_results, aggregate_results
    masks = {
        m: assets.loc[assets.method == m]
        .set_index("asset")
        .reindex(x.columns)
        .ic.notna()
        .to_numpy()
        for m in TS_METHODS
    }
    active = [m for m in TS_METHODS if masks[m].any()]
    for method in TS_METHODS:
        if method not in active:
            aggregate_results[method]["bootstrap_status"] = "no_eligible_assets"
    if not active:
        return asset_results, aggregate_results
    rng = np.random.default_rng(np.random.SeedSequence([options.seed, horizon]))
    draws = {m: np.full((options.bootstrap_samples, x.shape[1]), np.nan) for m in active}
    resampled = ResampledCorrelations(x.to_numpy(float), y.to_numpy(float))
    for b in track(range(options.bootstrap_samples), f"TS bootstrap · h{horizon}", progress):
        starts = rng.integers(0, n, size=int(np.ceil(n / block)))
        indices = ((starts[:, None] + np.arange(block)) % n).ravel()[:n]
        multiplicity = np.bincount(indices, minlength=n).astype(float)
        for method in active:
            draws[method][b] = resampled(multiplicity, method)
    minimum = max(100, int(np.ceil(0.8 * options.bootstrap_samples)))
    for method in active:
        mask = masks[method]
        for i, asset in enumerate(x.columns):
            sample = draws[method][:, i]
            sample = sample[np.isfinite(sample)] if mask[i] else np.array([])
            lo, hi = (
                np.quantile(sample, [0.025, 0.975]) if len(sample) >= minimum else (np.nan, np.nan)
            )
            asset_results[method, asset] = {
                "ci95_lower": lo,
                "ci95_upper": hi,
                "bootstrap_valid": len(sample),
                "bootstrap_status": "valid" if len(sample) >= minimum else "insufficient_draws",
            }
        selected = draws[method][:, mask]
        # Do not let the asset composition change between bootstrap draws.
        good = np.isfinite(selected).all(axis=1)
        sample = selected[good].mean(axis=1)
        result = aggregate_results[method]
        result["bootstrap_valid"] = len(sample)
        result["bootstrap_status"] = "valid" if len(sample) >= minimum else "insufficient_draws"
        if len(sample) >= minimum:
            result["ci95_lower"], result["ci95_upper"] = np.quantile(sample, [0.025, 0.975])
    return asset_results, aggregate_results


def hac_tests(
    x: pd.DataFrame,
    y: pd.DataFrame,
    assets: pd.DataFrame,
    horizon: int,
    dof: int | None = None,
) -> tuple[dict, dict]:
    """Test that each asset's IC, and the mean IC over eligible assets, is zero.

    Each bar contributes the product of the asset's standardised score and target, divided by the
    asset's number of pairs, so the contributions add up to the IC (see `standardized_products`).
    Under the null of no association they average zero. A bar without a pair contributes zero and
    keeps its place in time. The mean over assets adds the eligible assets' contributions bar by
    bar, as Driscoll and Kraay (1998) do, so dependence between assets enters its standard error.
    A standard error is the square root of `n` times the equal-weighted cosine long-run variance of
    the contributions of the `n` rows, with `dof` terms (by default `ewc_dof(n, horizon)`). The
    t-statistic is the IC divided by it, and the p-value is two-sided, from Student's t with `dof`
    degrees of freedom.

    Args:
        x: Scores of the bars whose label ends inside the window, as for the bootstrap.
        y: Targets of the same bars.
        assets: The full-period table, whose `ic` decides eligibility per method.
        horizon: Label length in bars.
        dof: Number of cosine terms; default: `ewc_dof(len(x), horizon)`.

    Returns:
        Per-asset results keyed by `(method, asset)` and aggregate results keyed by method, each
        with `hac_dof`, `hac_se`, `hac_t` and `hac_p_value`. The last three are `NaN` where the IC
        is `NaN`, where the rows are too few for one cosine term, and where the standard error is
        zero.
    """
    n = len(x)
    dof = ewc_dof(n, horizon) if dof is None else dof
    scores, targets = x.to_numpy(float), y.to_numpy(float)
    asset_results, aggregate_results = {}, {}
    for method in TS_METHODS:
        ic = (
            assets.loc[assets.method == method]
            .set_index("asset")
            .ic.reindex(x.columns)
            .to_numpy(float)
        )
        eligible = np.isfinite(ic)
        # One entry per asset, then the mean over the eligible ones.
        estimates = np.append(ic, ic[eligible].mean() if eligible.any() else np.nan)
        se = np.full(len(estimates), np.nan)
        if dof >= 1 and eligible.any():
            products, counts = standardized_products(
                scores[:, eligible], targets[:, eligible], method
            )
            contributions = products / counts
            series = np.column_stack([contributions, contributions.mean(axis=1)])
            se[np.append(eligible, True)] = np.sqrt(n * ewc_long_run_variance(series, dof))
        se = np.where(se > 1e-12, se, np.nan)
        t = estimates / se
        p = t_p_value(t, dof) if dof >= 1 else np.full(len(t), np.nan)
        results = [
            {"hac_dof": dof, "hac_se": se[i], "hac_t": t[i], "hac_p_value": p[i]}
            for i in range(len(estimates))
        ]
        asset_results.update({(method, asset): results[i] for i, asset in enumerate(x.columns)})
        aggregate_results[method] = results[-1]
    return asset_results, aggregate_results


def monthly_statistics(series: pd.Series, minimum: int) -> dict:
    """Summarize monthly ICs, with an ICIR (mean / std) once `minimum` months are valid."""
    valid = series.dropna()
    n = len(valid)
    std = float(valid.std()) if n > 1 else np.nan
    return {
        "valid_months": n,
        "skipped_months": len(series) - n,
        "monthly_mean_ic": float(valid.mean()),
        "monthly_std_ic": std,
        "monthly_ic_ir": float(valid.mean() / std) if n >= minimum and std > 1e-12 else np.nan,
        "monthly_ir_status": (
            "insufficient_months"
            if n < minimum
            else "constant_ic"
            if not std > 1e-12
            else "preliminary"
            if n < 12
            else "available"
        ),
    }


def evaluate_time_series(
    factor: pd.DataFrame,
    labels: dict[int, pd.DataFrame],
    config: EvaluationConfig,
    grid: pd.DatetimeIndex,
    start: pd.Timestamp,
    end: pd.Timestamp,
    progress: ProgressFactory = silent,
    *,
    history: pd.DataFrame | None = None,
    members: pd.DataFrame | None = None,
) -> TimeSeriesEvaluation:
    """Evaluate every asset over time for each horizon in `labels`.

    Args:
        factor: Scores. Rows missing from `grid` are treated as missing scores.
        labels: Forward returns by horizon.
        config: Evaluation options.
        grid: The bars of the evaluation window, in time order. Horizons count its rows.
        start: Inclusive start of the window.
        end: Exclusive end of the window.
        progress: Progress display for the bootstrap.
        history: Prices up to `end`, including rows before `start`, which say when each asset
            is listed: from its first price to its last. `None` treats every asset as listed
            throughout.
        members: Point-in-time universe on `grid` and the columns of `factor`: `True` where the
            asset is a member. Only member bars count towards an asset's expected bars. The
            scores of non-members should already be missing. `None` counts every bar.

    Returns:
        The full-period, monthly, rolling and summary tables and the quantile response.
    """
    x = factor.reindex(grid)
    options = config.time_series
    month_starts = pd.date_range(start.normalize().replace(day=1), end, freq="MS", inclusive="left")
    window = parse_duration(options.rolling_window)
    # Fixed steps after start, through end. A string freq would be read as a pandas offset alias,
    # which rejects durations such as "1 days" and anchors "1W" to Sundays.
    step = parse_duration(options.rolling_step)
    endpoints = pd.date_range(start, end, freq=step, inclusive="right")
    positions = {asset: i for i, asset in enumerate(x.columns)}
    listing = None if history is None else Listing.of(history.reindex(columns=x.columns), grid)
    universe = (
        None
        if members is None
        else members.reindex(index=grid, columns=x.columns, fill_value=False)
    )
    assets_all, monthly_all, rolling_all, summaries, quantiles = [], [], [], [], []
    for horizon, target in labels.items():
        y = target.reindex(index=grid, columns=x.columns)
        ends = label_endpoints(grid, horizon + config.delay)
        data = WindowData.of(x, y, ends, listing, universe)
        assets = _table([window_arrays(data, config, horizon, start, end)])
        months, rolling = [], []
        for month in month_starts:
            boundary = month + pd.offsets.MonthBegin(1)
            months.append(
                window_arrays(
                    data,
                    config,
                    horizon,
                    max(month, start),
                    min(boundary, end),
                    complete=month >= start and boundary <= end,
                )
            )
        for endpoint in endpoints:
            rolling.append(
                window_arrays(
                    data,
                    config,
                    horizon,
                    max(start, endpoint - window),
                    endpoint,
                    complete=endpoint - window >= start,
                )
            )
        monthly = _table(months)
        monthly_all.extend(months)
        rolling_all.extend(rolling)
        # Remove only deterministic end-of-evaluation label exclusions, preserving interior gaps.
        mature = np.asarray(ends < end)
        intervals, aggregate = bootstrap_intervals(
            x.loc[mature], y.loc[mature], assets, config, horizon, progress
        )
        tests, aggregate_tests = hac_tests(x.loc[mature], y.loc[mature], assets, horizon)
        monthly_ic = {
            key: group.ic for key, group in monthly.groupby(["asset", "method"], sort=False)
        }
        # Original grid positions are kept in this dependence diagnostic.
        current = x.loc[mature].to_numpy(float)
        lagged = np.vstack([np.full((1, current.shape[1]), np.nan), current[:-1]])
        autocorrelation = {m: correlations(current, lagged, m) for m in TS_METHODS}
        for row in assets.to_dict("records"):
            method, asset = row["method"], row["asset"]
            row.update(monthly_statistics(monthly_ic[asset, method], options.min_months))
            row.update(
                intervals.get(
                    (method, asset),
                    {
                        "ci95_lower": np.nan,
                        "ci95_upper": np.nan,
                        "bootstrap_valid": 0,
                        "bootstrap_status": aggregate[method]["bootstrap_status"],
                    },
                )
            )
            row["bootstrap_block_bars"] = aggregate[method]["bootstrap_block_bars"]
            row["signal_autocorr_lag1"] = autocorrelation[method][positions[asset]]
            row.update(tests[method, asset])
            assets_all.append(row)
        for method in TS_METHODS:
            group = assets.loc[assets.method == method]
            valid = group.ic.dropna()
            parts = group.loc[valid.index]
            by_month = monthly.loc[monthly.method == method].groupby("window_start").ic.mean()
            month_stats = monthly_statistics(by_month, options.min_months)
            summaries.append(
                {
                    "horizon": horizon,
                    "method": method,
                    "n_assets": len(valid),
                    "total_assets": len(group),
                    "mean": float(valid.mean()),
                    "mean_timing": float(parts.ic_timing.mean()),
                    "mean_static": float(parts.ic_static.mean()),
                    "median": float(valid.median()) if len(valid) else np.nan,
                    "q25": float(valid.quantile(0.25)) if len(valid) else np.nan,
                    "q75": float(valid.quantile(0.75)) if len(valid) else np.nan,
                    "positive_fraction": float((valid > 0).mean()) if len(valid) else np.nan,
                    "mean_pair_coverage": float(group.pair_coverage.mean()),
                    **{f"universe_{k}": v for k, v in month_stats.items()},
                    **aggregate[method],
                    **aggregate_tests[method],
                }
            )
        eligible_assets = assets.loc[(assets.method == "spearman") & assets.ic.notna(), "asset"]
        for asset in eligible_assets:
            scores = x.loc[mature, asset].to_numpy(float)[None, :]
            returns = y.loc[mature, asset].to_numpy(float)[None, :]
            means, counts, usable = bucket_means(scores, returns, config.quantiles)
            if usable[0]:
                quantiles.extend(
                    {
                        "asset": asset,
                        "horizon": horizon,
                        "quantile": q + 1,
                        "mean_return": float(means[0, q]),
                        "n_pairs": int(counts[0, q]),
                    }
                    for q in range(config.quantiles)
                )
    return TimeSeriesEvaluation(
        pd.DataFrame(assets_all),
        _table(monthly_all),
        _table(rolling_all),
        pd.DataFrame(summaries),
        pd.DataFrame(quantiles, columns=["asset", "horizon", "quantile", "mean_return", "n_pairs"]),
    )
