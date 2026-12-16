"""Diagnostics of an IC, computed from tables the evaluation already has.

Does the IC hinge on a few bars, on hours or weekdays, on groups of assets or on regimes, and how
good are the prices behind it? These tables describe the sample. None of them carries a test: a
standard error is given where a reader needs to judge noise, and the documentation explains why
searching the cells for one that "works" finds noise.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Hashable, Mapping
from typing import Any, cast

import numpy as np
import pandas as pd

from alphatonic.config import EvaluationConfig
from alphatonic.cross_section import cross_sectional_ic
from alphatonic.inputs import Labels
from alphatonic.returns import label_endpoints
from alphatonic.stats import standardized_products, summarize_ic
from alphatonic.time_series import TimeSeriesEvaluation

TOP_PER_PERIODS = 100
"""The top 1% of a sample of `n` observations is its `n // 100` largest: no observation below 100,
so the top-1% statistics need at least 100 observations."""

CONCENTRATION_COLUMNS = [
    "analysis",
    "horizon",
    "method",
    "n_periods",
    "n_top",
    "mean",
    "mean_without_top",
    "top_share",
    "top_status",
    "n_months",
    "best_month",
    "best_month_share",
    "month_status",
]
CELL_COLUMNS = ["total_periods", "n_periods", "mean", "hac_se", "hac_lags", "status"]
CALENDAR_COLUMNS = ["horizon", "method", "dimension", "value", *CELL_COLUMNS]
REGIME_COLUMNS = ["horizon", "method", "regime", *CELL_COLUMNS]
GROUP_COLUMNS = [
    "horizon",
    "group",
    "method",
    "total_periods",
    "skipped_periods",
    "mean_pair_coverage",
    "mean_n_pairs",
    "n_periods",
    "hac_lags",
    "mean",
    "positive_fraction",
    "std",
    "ic_ir",
    "hac_se",
    "status",
]
QUALITY_COLUMNS = [
    "asset",
    "n_bars",
    "n_priced",
    "missing_fraction",
    "stale_fraction",
    "longest_unchanged",
    "longest_gap",
    "first_priced",
    "last_priced",
    "status",
]


def _shares(
    values: np.ndarray, stamps: pd.DatetimeIndex, *, averaged: bool, empty: str
) -> dict[str, Any]:
    """Concentration statistics of the valid observations `values` at times `stamps`.

    With `averaged`, the estimate is the mean of the values (the cross-sectional mean IC);
    otherwise it is their sum (the time-series mean IC, whose bar contributions add up to it).
    """
    n = len(values)
    result: dict[str, Any] = {
        "n_periods": n,
        "n_top": n // TOP_PER_PERIODS,
        "mean": np.nan,
        "mean_without_top": np.nan,
        "top_share": np.nan,
        "top_status": empty,
        "n_months": 0,
        "best_month": pd.NaT,
        "best_month_share": np.nan,
        "month_status": empty,
    }
    if not n:
        return result
    total = float(values.sum())
    result["mean"] = total / n if averaged else total
    k = result["n_top"]
    # The k largest values have one sum, whichever of the values tied at the cut-off are taken.
    top = float(np.sort(values)[n - k :].sum()) if k else 0.0
    if k:
        rest = total - top
        result["mean_without_top"] = rest / (n - k) if averaged else rest
    months, position = np.unique(
        np.asarray(stamps.year * 12 + stamps.month - 1), return_inverse=True
    )
    by_month = np.bincount(position.ravel(), weights=values)
    best = int(np.argmax(by_month))  # The earliest of the months with the largest sum.
    month = int(months[best])
    result.update(
        n_months=len(months),
        best_month=pd.Timestamp(year=month // 12, month=month % 12 + 1, day=1, tz="UTC"),
    )
    positive = total > 0
    if positive:
        result["best_month_share"] = float(by_month[best]) / total
        if k:
            result["top_share"] = top / total
    result["month_status"] = "valid" if positive else "nonpositive_total"
    result["top_status"] = (
        "too_few_periods" if not k else "valid" if positive else "nonpositive_total"
    )
    return result


def bar_contributions(
    time_series: TimeSeriesEvaluation,
    factor: pd.DataFrame,
    targets: dict[int, pd.DataFrame],
    config: EvaluationConfig,
    end: pd.Timestamp,
) -> dict[int, pd.Series | None]:
    """Return what each bar contributes to the mean time-series rank IC over eligible assets.

    An eligible asset's bar contributes its standardised score times its standardised target,
    divided by the asset's number of pairs (see `standardized_products`), so an asset's
    contributions add up to its IC. The bar's contribution averages those of the eligible
    assets, an asset without a pair at the bar adding zero, so the bars' contributions add up to
    the mean IC over eligible assets. These are the contributions behind the time-series test of
    the mean IC.

    Args:
        time_series: The time-series results, whose `assets` table decides eligibility.
        factor: Scores on the evaluation grid.
        targets: The time-series targets by horizon, on the same grid.
        config: The evaluation options.
        end: Exclusive end of the window: only bars whose label ends before it contribute.

    Returns:
        For each horizon, the contributions of the bars where an eligible asset has a pair,
        indexed by timestamp, or `None` when no asset is eligible.
    """
    grid = cast(pd.DatetimeIndex, factor.index)
    assets = time_series.assets
    result: dict[int, pd.Series | None] = {}
    for horizon in config.horizons:
        eligible = (
            assets.loc[(assets.horizon == horizon) & (assets.method == "spearman")]
            .set_index("asset")
            .ic.reindex(factor.columns)
            .notna()
            .to_numpy()
        )
        if not eligible.any():
            result[horizon] = None
            continue
        mature = np.asarray(label_endpoints(grid, horizon + config.delay) < end)
        x = factor.to_numpy(float)[mature][:, eligible]
        y = targets[horizon].reindex(index=grid, columns=factor.columns)
        y = y.to_numpy(float)[mature][:, eligible]
        products, counts = standardized_products(x, y, "spearman")
        paired = (np.isfinite(x) & np.isfinite(y)).any(axis=1)
        contributions = (products / counts).mean(axis=1)
        result[horizon] = pd.Series(contributions[paired], index=grid[mature][paired])
    return result


def concentration(
    periods: pd.DataFrame,
    horizons: tuple[int, ...],
    contributions: dict[int, pd.Series | None] | None = None,
) -> pd.DataFrame:
    """Measure how much of each horizon's mean rank IC comes from a few bars and from one month.

    The cross-sectional rows use the valid Spearman ICs of `periods`, whose mean is the
    estimate. The time-series rows use the bars' contributions of
    [`bar_contributions`][alphatonic.diagnostics.bar_contributions], whose sum is the estimate.

    Args:
        periods: The cross-sectional IC per timestamp and horizon.
        horizons: The horizons to list.
        contributions: The time-series contributions by horizon; `None` lists no time-series
            rows.

    Returns:
        One row per analysis (`cs`, then `ts`) and horizon (ascending), in
        `CONCENTRATION_COLUMNS`.
    """
    rows = []
    for horizon in sorted(horizons):
        group = periods.loc[periods.horizon == horizon]
        valid = group.spearman.notna().to_numpy()
        rows.append(
            {
                "analysis": "cs",
                "horizon": horizon,
                "method": "spearman",
                **_shares(
                    group.spearman.to_numpy(float)[valid],
                    pd.DatetimeIndex(group.timestamp)[valid],
                    averaged=True,
                    empty="no_valid_periods",
                ),
            }
        )
    for horizon in sorted(horizons):
        if contributions is None:
            break
        series = contributions[horizon]
        values = series.to_numpy(float) if series is not None else np.empty(0)
        stamps = pd.DatetimeIndex(series.index if series is not None else [], tz="UTC")
        rows.append(
            {
                "analysis": "ts",
                "horizon": horizon,
                "method": "spearman",
                **_shares(
                    values,
                    stamps,
                    averaged=False,
                    empty="no_eligible_assets" if series is None else "no_valid_periods",
                ),
            }
        )
    table = pd.DataFrame(rows, columns=CONCENTRATION_COLUMNS)
    table["best_month"] = pd.to_datetime(table["best_month"], utc=True)
    return table


def _cell(series: pd.Series, member: np.ndarray, lags: int) -> dict[str, Any]:
    """Summarise the ICs of the timestamps in `member`, keeping every timestamp's position."""
    result = summarize_ic(series.where(member), lags)
    n = int(result["n_periods"])
    if "mean" not in result:
        status = "no_valid_periods"
    elif "hac_se" in result:
        status = "valid"
    elif n <= lags + 1:
        status = "too_few_periods"
    elif "ic_ir" not in result:
        status = "constant_ic"
    else:
        status = "zero_se"
    return {
        "total_periods": int(member.sum()),
        "n_periods": n,
        "mean": result.get("mean", np.nan),
        "hac_se": result.get("hac_se", np.nan),
        "hac_lags": lags,
        "status": status,
    }


def _series(periods: pd.DataFrame, summary: pd.DataFrame, horizon: int) -> tuple[pd.Series, int]:
    """The Spearman IC series of one horizon in time order, and its Newey–West lag count."""
    group = periods.loc[periods.horizon == horizon].sort_values("timestamp")
    selected = summary.loc[(summary.horizon == horizon) & (summary.method == "spearman")]
    lags = int(selected.hac_lags.iloc[0]) if len(selected) else max(horizon - 1, 0)
    series = pd.Series(group.spearman.to_numpy(float), index=pd.DatetimeIndex(group.timestamp))
    return series, lags


def calendar(
    periods: pd.DataFrame, summary: pd.DataFrame, horizons: tuple[int, ...], *, hours: bool
) -> pd.DataFrame:
    """Average the cross-sectional rank IC by UTC hour of day and by UTC weekday.

    Each cell's mean has the Newey–West standard error of the main summary, with the same lag
    count, computed on the IC series with the timestamps outside the cell left out but their
    positions kept: lag `k` still means `k` bars, so labels that overlap within the cell count.
    A dimension is listed only if the timestamps fall in at least two of its cells, and a cell
    only if it has a timestamp.

    Args:
        periods: The cross-sectional IC per timestamp and horizon.
        summary: The cross-sectional summary, whose `hac_lags` the cells use.
        horizons: The horizons to list.
        hours: Whether to list hours of the day (for bars shorter than a day).

    Returns:
        One row per horizon (ascending), dimension (`hour`, then `weekday`) and cell, in
        `CALENDAR_COLUMNS`. Weekdays count from Monday (0) to Sunday (6).
    """
    rows = []
    for horizon in sorted(horizons):
        series, lags = _series(periods, summary, horizon)
        stamps = cast(pd.DatetimeIndex, series.index)
        dimensions = {"hour": stamps.hour, "weekday": stamps.day_of_week}
        for dimension, keys in dimensions.items():
            cells = np.unique(np.asarray(keys))
            if (dimension == "hour" and not hours) or len(cells) < 2:
                continue
            for value in cells:
                member = np.asarray(keys == value)
                rows.append(
                    {
                        "horizon": horizon,
                        "method": "spearman",
                        "dimension": dimension,
                        "value": int(value),
                        **_cell(series, member, lags),
                    }
                )
    return pd.DataFrame(rows, columns=CALENDAR_COLUMNS)


def regime_table(
    periods: pd.DataFrame, summary: pd.DataFrame, horizons: tuple[int, ...], regimes: Labels
) -> pd.DataFrame:
    """Average the cross-sectional rank IC within each regime label.

    The cells and their standard errors are those of [`calendar`][alphatonic.diagnostics.calendar],
    with a cell per label. Timestamps without a label are in no cell.

    Returns:
        One row per horizon (ascending) and regime (sorted as text), in `REGIME_COLUMNS`.
    """
    rows = []
    for horizon in sorted(horizons):
        series, lags = _series(periods, summary, horizon)
        for code, regime in enumerate(regimes.names):
            rows.append(
                {
                    "horizon": horizon,
                    "method": "spearman",
                    "regime": regime,
                    **_cell(series, regimes.codes == code, lags),
                }
            )
    return pd.DataFrame(rows, columns=REGIME_COLUMNS)


def group_table(
    factor: pd.DataFrame,
    targets: dict[int, pd.DataFrame],
    prices: pd.DataFrame,
    groups: Labels,
    config: EvaluationConfig,
) -> pd.DataFrame:
    """Compute the cross-sectional IC within each group, and summarise it like the main summary.

    At each timestamp, a group's IC correlates the scores and targets of the assets labelled with
    it at that timestamp, under the rules of the main IC: `min_assets` pairs, and variation in
    both. The group's series is then summarised per horizon and method with the main summary's
    mean, counts and Newey–West standard error, without its test and interval.

    Returns:
        One row per horizon (ascending), group (sorted as text) and method, in `GROUP_COLUMNS`.
        A group without a valid IC has the commonest reason of its timestamps as its `status`.
    """
    parts = []
    for code, name in enumerate(groups.names):
        member = groups.codes == code
        periods, summary, _ = cross_sectional_ic(
            factor.where(member), targets, prices.where(member), config
        )
        reasons = {
            horizon: Counter(group.status).most_common(1)[0][0]
            for horizon, group in periods.groupby("horizon")
        }
        summary = summary.assign(group=name)
        summary["status"] = [
            _summary_status(row, reasons[row["horizon"]]) for row in summary.to_dict("records")
        ]
        parts.append(summary)
    table = pd.concat(parts, ignore_index=True).reindex(columns=GROUP_COLUMNS)
    order = {method: i for i, method in enumerate(("spearman", "pearson"))}
    return table.sort_values(
        ["horizon", "group", "method"],
        key=lambda column: column.map(order) if column.name == "method" else column,
        kind="stable",
    ).reset_index(drop=True)


def _summary_status(row: Mapping[Hashable, Any], reason: str) -> str:
    """The status of a summary row: why its mean or its standard error is missing, or `valid`."""
    if not row["n_periods"]:
        return reason
    if np.isfinite(row.get("hac_se", np.nan)):
        return "valid"
    if row["n_periods"] <= row["hac_lags"] + 1:
        return "too_few_periods"
    if not np.isfinite(row.get("ic_ir", np.nan)):
        return "constant_ic"
    return "zero_se"


def data_quality(prices: pd.DataFrame) -> pd.DataFrame:
    """Describe each asset's prices over the evaluation window, in bars.

    A priced bar is stale when its price equals the previous priced bar's, even across a gap.
    `longest_unchanged` counts the most stale bars in a row among the priced bars: a gap neither
    ends nor extends a run. `longest_gap` is the longest run of bars without a price between the
    first and the last priced bar; bars before the first or after the last are missing but form
    no gap, and `first_priced` and `last_priced` show them.

    Returns:
        One row per asset of the price table, in `QUALITY_COLUMNS`. `stale_fraction` needs two
        priced bars; the run lengths need one.
    """
    values = prices.to_numpy(float)
    rows = len(values)
    priced = np.isfinite(values)
    n_priced = priced.sum(axis=0)
    previous = prices.ffill().shift(1).to_numpy(float)
    comparable = priced & np.isfinite(previous)
    stale = comparable & (values == previous)
    stale_fraction = np.divide(
        stale.sum(axis=0),
        comparable.sum(axis=0),
        out=np.full(len(n_priced), np.nan),
        where=comparable.sum(axis=0) > 0,
    )
    # Stale bars since the last priced bar that changed: the length of the current run.
    stale_count = np.cumsum(stale, axis=0)
    restart = np.maximum.accumulate(np.where(priced & ~stale, stale_count, 0), axis=0)
    unchanged = (stale_count - restart).max(axis=0, initial=0).astype(float)
    # Missing bars since the last priced bar; a gap counts when a priced bar ends it and another
    # came before it, which is when the run is shorter than the bars before it.
    missing_count = np.cumsum(~priced, axis=0)
    since = missing_count - np.maximum.accumulate(np.where(priced, missing_count, 0), axis=0)
    before = np.vstack([np.zeros((1, values.shape[1]), dtype=since.dtype), since[:-1]])
    position = np.arange(rows)[:, None]
    gap = np.where(priced & (before < position), before, 0).max(axis=0, initial=0).astype(float)
    none = n_priced == 0
    unchanged[none] = gap[none] = np.nan
    stamps = cast(pd.DatetimeIndex, prices.index)
    first = np.where(none, -1, priced.argmax(axis=0))
    last = np.where(none, -1, rows - 1 - priced[::-1].argmax(axis=0))
    table = pd.DataFrame(
        {
            "asset": prices.columns,
            "n_bars": np.full(len(n_priced), rows),
            "n_priced": n_priced,
            "missing_fraction": 1 - n_priced / rows,
            "stale_fraction": stale_fraction,
            "longest_unchanged": unchanged,
            "longest_gap": gap,
            "first_priced": stamps[np.maximum(first, 0)].where(~none),
            "last_priced": stamps[np.maximum(last, 0)].where(~none),
            "status": np.where(none, "no_prices", np.where(n_priced == 1, "single_price", "valid")),
        }
    )
    return table.reindex(columns=QUALITY_COLUMNS)
