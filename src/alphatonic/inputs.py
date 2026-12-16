"""Validate and align the factor and price tables an evaluation reads."""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd

from alphatonic.config import RESIDUAL_TARGETS, EvaluationConfig


@dataclass(frozen=True)
class Panel:
    """Factor and prices aligned on the evaluation grid."""

    factor: pd.DataFrame
    """Scores, one row per bar of the window and one column per priced asset."""

    prices: pd.DataFrame
    """Prices on the same rows and columns."""

    history: pd.DataFrame
    """Every price before the end of the window, including rows before its start. Only the
    volatility and beta estimates of the scaled and residual targets read the rows before the
    start."""

    benchmark: pd.Series | None
    """The benchmark's prices on the rows of `history`, `NaN` where it has none; `None` without
    a benchmark."""

    start: pd.Timestamp
    """Inclusive start of the window (UTC)."""

    end: pd.Timestamp
    """Exclusive end of the window (UTC)."""

    bar: pd.Timedelta | None
    """Spacing of the grid if it is perfectly regular, otherwise `None`."""


def utc_index(index: pd.Index, name: str) -> pd.DatetimeIndex:
    """Return `index` as nanosecond UTC timestamps named `timestamp`, without a frequency.

    Naive timestamps are read as UTC.
    """
    if not isinstance(index, pd.DatetimeIndex):
        raise TypeError(
            f"{name} must be indexed by timestamps (a DatetimeIndex), not {type(index).__name__}"
        )
    if index.hasnans:
        raise ValueError(f"{name} has missing timestamps (NaT) in its index")
    index = index.tz_localize("UTC") if index.tz is None else index.tz_convert("UTC")
    # pandas-stubs omits None, which pandas accepts to clear the frequency.
    return pd.DatetimeIndex(
        index.as_unit("ns"),
        freq=None,  # ty: ignore[invalid-argument-type]
        name="timestamp",
    )


def _numeric(frame: pd.DataFrame, name: str) -> pd.DataFrame:
    try:
        return frame.astype(float)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be numeric: {error}") from error


def clean_prices(prices: pd.DataFrame, name: str = "prices") -> pd.DataFrame:
    """Check a price table and return it with a sorted UTC index and float columns.

    `name` is how error messages call the table.
    """
    if not isinstance(prices, pd.DataFrame):
        raise TypeError(
            f"{name} must be a DataFrame with one row per bar and one column per asset, "
            f"not {type(prices).__name__}"
        )
    if prices.columns.nlevels != 1:
        raise ValueError(
            f"{name} must have one column level (the asset); select a field first, "
            "e.g. market['close']"
        )
    index = utc_index(prices.index, name)
    if prices.columns.has_duplicates:
        raise ValueError(f"{name} has duplicate asset columns")
    if index.has_duplicates:
        raise ValueError(f"{name} has duplicate timestamps; each bar needs exactly one row")
    if not index.is_monotonic_increasing:
        raise ValueError(f"{name} must be sorted by time; call sort_index() first")
    frame = _numeric(prices, name).set_axis(index, axis=0)
    values = frame.to_numpy()
    if np.isinf(values).any():
        raise ValueError(f"{name} must be finite; use NaN for a missing price")
    if (values <= 0).any():
        raise ValueError(
            f"{name} must be positive because returns are ratios; "
            f"mask other values with NaN, e.g. {name}.where({name} > 0)"
        )
    return frame


def clean_benchmark(benchmark: pd.Series) -> pd.Series:
    """Check a benchmark's prices as `clean_prices` checks a table, and return them as floats.

    The name of the Series is kept.
    """
    if not isinstance(benchmark, pd.Series):
        raise TypeError(
            "benchmark must be a Series of the benchmark's prices indexed by timestamp, not "
            f"{type(benchmark).__name__}; select one column of a table, e.g. prices['BTC']"
        )
    frame = clean_prices(benchmark.to_frame(name="benchmark"), "benchmark")
    cleaned = frame["benchmark"]
    # An attribute, not rename(), which would read a callable or a mapping as an index mapper.
    cleaned.name = benchmark.name
    return cleaned


def check_benchmark(config: EvaluationConfig, given: bool) -> None:
    """Refuse a residual target without a benchmark, and a benchmark that no target would use.

    Raises:
        ValueError: If a target is residual and no benchmark is given, or the other way round.
    """
    targets = {"target": config.target, "time_series.target": config.time_series.target}
    residual = [
        f"{option}={kind!r}" for option, kind in targets.items() if kind in RESIDUAL_TARGETS
    ]
    if residual and not given:
        raise ValueError(
            f"{' and '.join(residual)} needs a benchmark: pass benchmark=, a Series of the "
            "benchmark's prices on the same bars as prices"
        )
    if given and not residual:
        raise ValueError(
            "a benchmark is used only by the residual targets, and neither target nor "
            "time_series.target is one; choose 'residual' or 'residual_vol_scaled', or leave "
            "out the benchmark"
        )


def clean_factor(factor: pd.DataFrame | pd.Series) -> pd.DataFrame:
    """Return scores as a wide table: a sorted UTC index, one column per asset, `NaN` for none.

    A `Series` with a two-level `(timestamp, asset)` index, in either level order, is unstacked.
    Infinities are treated as missing scores.
    """
    if isinstance(factor, pd.Series):
        index = factor.index
        if index.nlevels != 2:
            raise ValueError(
                "a factor Series needs a two-level (timestamp, asset) MultiIndex; "
                "pass a wide DataFrame (timestamps by assets) otherwise"
            )
        time_level = next(
            (
                level
                for level in (0, 1)
                if pd.api.types.is_datetime64_any_dtype(index.get_level_values(level))
            ),
            None,
        )
        if time_level is None:
            raise TypeError("neither level of the factor's MultiIndex holds timestamps")
        if index.has_duplicates:
            raise ValueError("factor has duplicate (timestamp, asset) entries")
        wide = _numeric(factor.to_frame("factor"), "factor")["factor"].unstack(level=1 - time_level)
        wide.columns.name = None
    elif isinstance(factor, pd.DataFrame):
        if factor.index.nlevels != 1 or factor.columns.nlevels != 1:
            raise ValueError(
                "a factor DataFrame must be wide: one index level (timestamps) and one column "
                "level (assets). Pass a (timestamp, asset) Series for long data"
            )
        wide = _numeric(factor, "factor")
    else:
        raise TypeError(
            f"factor must be a wide DataFrame or a (timestamp, asset) Series, not "
            f"{type(factor).__name__}"
        )
    index = utc_index(wide.index, "factor")
    if wide.columns.has_duplicates:
        raise ValueError("factor has duplicate asset columns")
    if index.has_duplicates:
        raise ValueError("factor has duplicate timestamps; each bar needs exactly one row")
    wide = wide.set_axis(index, axis=0).sort_index()
    return wide.where(np.isfinite(wide))


def prepare(
    factor: pd.DataFrame | pd.Series,
    prices: pd.DataFrame,
    config: EvaluationConfig,
    benchmark: pd.Series | None = None,
) -> Panel:
    """Align `factor` and `benchmark` with `prices` on the evaluation window of `config`.

    The grid is the rows of `prices` inside `[start, end)`. Prices at or after `end` are dropped,
    so no label can end beyond the window, and factor rows outside the window are ignored.
    Assets without prices are dropped with a warning. The benchmark is read on the rows of
    `prices`: a row it lacks is a missing price, and its other rows are ignored.

    Raises:
        ValueError: If a table is malformed, the factor has scores on timestamps without prices,
            the window contains no bars, a residual target has no benchmark or a benchmark no
            residual target, or the benchmark has no price in the window.
    """
    check_benchmark(config, benchmark is not None)
    prices = clean_prices(prices)
    market = None if benchmark is None else clean_benchmark(benchmark)
    wide = clean_factor(factor)
    unpriced = ~wide.columns.isin(prices.columns)
    if len(unpriced) and unpriced.all():
        raise ValueError(
            "no factor asset has prices: the asset labels of the two tables do not match "
            f"(factor columns such as {list(wide.columns[:3])}, price columns such as "
            f"{list(prices.columns[:3])})"
        )
    if unpriced.any():
        names = ", ".join(map(str, wide.columns[unpriced][:5]))
        warnings.warn(
            f"{int(unpriced.sum())} factor assets have no prices and are ignored: {names}"
            + (", ..." if unpriced.sum() > 5 else ""),
            UserWarning,
            stacklevel=3,
        )
        wide = wide.loc[:, ~unpriced]
    if len(prices) < 2:
        raise ValueError("prices need at least two rows to define a horizon")

    if config.start is not None:
        start = pd.Timestamp(config.start)
    else:
        scored = wide.index[wide.notna().any(axis=1)]
        if not len(scored):
            raise ValueError("the factor has no finite scores for any priced asset")
        start = max(scored[0], prices.index[0])
    if config.end is not None:
        end = pd.Timestamp(config.end)
    else:
        end = prices.index[-1] + prices.index.to_series().diff().median()
    if end <= start:
        raise ValueError(f"the window is empty: start {start} is not before end {end}")
    start, end = start.as_unit("ns"), end.as_unit("ns")

    grid = prices.index[(prices.index >= start) & (prices.index < end)]
    if not len(grid):
        raise ValueError(f"prices have no rows in the window [{start}, {end})")
    in_window = wide.index[(wide.index >= start) & (wide.index < end)]
    stray = in_window[~in_window.isin(grid)]
    if len(stray) and wide.loc[stray].notna().any(axis=None):
        raise ValueError(
            f"the factor has scores at {int(wide.loc[stray].notna().any(axis=1).sum())} "
            f"timestamps that are not in prices, the first at {stray[0]}. Align both tables to "
            "the same bars, or narrow start and end."
        )
    steps = grid.to_series().diff().dropna()
    bar = steps.iloc[0] if len(steps) and steps.nunique() == 1 else None
    history = prices.loc[prices.index < end]
    if market is not None:
        market = market.reindex(history.index)
        if not market.loc[grid].notna().any():
            raise ValueError(
                f"the benchmark has no price on the bars of prices in the window [{start}, {end}); "
                "give it prices at the same timestamps as prices"
            )
    return Panel(
        factor=wide.reindex(index=grid, columns=prices.columns),
        prices=prices.loc[grid],
        history=history,
        benchmark=market,
        start=start,
        end=end,
        bar=bar,
    )
