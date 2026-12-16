"""Validate and align the factor, price and cash-flow tables an evaluation reads."""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd

from alphatonic.config import EvaluationConfig


@dataclass(frozen=True)
class Panel:
    """Factor and prices aligned on the evaluation grid."""

    factor: pd.DataFrame
    """Scores, one row per bar of the window and one column per priced asset."""

    prices: pd.DataFrame
    """Prices on the same rows and columns."""

    history: pd.DataFrame
    """Every price before the end of the window, including rows before its start. Only the
    volatility estimate of `vol_scaled` targets reads the rows before the start."""

    start: pd.Timestamp
    """Inclusive start of the window (UTC)."""

    end: pd.Timestamp
    """Exclusive end of the window (UTC)."""

    bar: pd.Timedelta | None
    """Spacing of the grid if it is perfectly regular, otherwise `None`."""

    cash_flows: pd.DataFrame | None = None
    """Cash flows on the rows and columns of `history`, `NaN` where unknown, or `None` for price
    returns."""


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


def _bar_table(table: pd.DataFrame, name: str, field: str) -> pd.DataFrame:
    """Check a table of bars by assets and return it with a sorted UTC index and float columns."""
    if not isinstance(table, pd.DataFrame):
        raise TypeError(
            f"{name} must be a DataFrame with one row per bar and one column per asset, "
            f"not {type(table).__name__}"
        )
    if table.columns.nlevels != 1:
        raise ValueError(
            f"{name} must have one column level (the asset); select a field first, "
            f"e.g. market[{field!r}]"
        )
    index = utc_index(table.index, name)
    if table.columns.has_duplicates:
        raise ValueError(f"{name} has duplicate asset columns")
    if index.has_duplicates:
        raise ValueError(f"{name} has duplicate timestamps; each bar needs exactly one row")
    if not index.is_monotonic_increasing:
        raise ValueError(f"{name} must be sorted by time; call sort_index() first")
    return _numeric(table, name).set_axis(index, axis=0)


def clean_prices(prices: pd.DataFrame) -> pd.DataFrame:
    """Check a price table and return it with a sorted UTC index and float columns."""
    frame = _bar_table(prices, "prices", "close")
    values = frame.to_numpy()
    if np.isinf(values).any():
        raise ValueError("prices must be finite; use NaN for a missing price")
    if (values <= 0).any():
        raise ValueError(
            "prices must be positive because returns are ratios; "
            "mask other values with NaN, e.g. prices.where(prices > 0)"
        )
    return frame


def clean_cash_flows(cash_flows: pd.DataFrame, prices: pd.DataFrame) -> pd.DataFrame:
    """Check a cash-flow table against the cleaned `prices` and return its columns in their order.

    Every priced asset needs a column; columns of other assets are ignored. The rows are left as
    they are: `prepare` matches them to the bars.
    """
    frame = _bar_table(cash_flows, "cash_flows", "funding")
    if np.isinf(frame.to_numpy()).any():
        raise ValueError(
            "cash_flows must be finite; use NaN for an unknown cash flow and 0 for none"
        )
    missing = prices.columns[~prices.columns.isin(frame.columns)]
    if len(missing):
        names = ", ".join(map(str, missing[:5])) + (", ..." if len(missing) > 5 else "")
        raise ValueError(
            f"cash_flows has no column for {len(missing)} priced assets: {names}. A missing "
            "cash flow is unknown, not zero; if these assets had none, pass "
            "cash_flows.reindex(columns=prices.columns, fill_value=0)"
        )
    return frame.loc[:, prices.columns]


def _align_cash_flows(
    cash_flows: pd.DataFrame, history: pd.DataFrame, grid: pd.Index, end: pd.Timestamp
) -> pd.DataFrame:
    """Put cash flows on the rows of `history`, refusing ones that no bar would receive.

    A cash flow belongs to the bar that ends at its row, so one between two price rows, before
    `end`, would be lost. Rows at or before the first price, or at or after `end`, belong to no
    bar the evaluation reads and are ignored.
    """
    index = cash_flows.index
    inside = index[(index > history.index[0]) & (index < end)]
    stray = inside[~inside.isin(history.index)]
    if len(stray) and cash_flows.loc[stray].notna().any(axis=None):
        rows = cash_flows.loc[stray].notna().any(axis=1)
        raise ValueError(
            f"cash_flows has values at {int(rows.sum())} timestamps that are not rows of prices, "
            f"the first at {stray[rows.to_numpy()][0]}. A cash flow belongs to the bar that ends "
            "at a price row: add up those within each bar, as fractions of the price at its start"
        )
    flows = cash_flows.reindex(index=history.index)
    values = flows.to_numpy(dtype=float)
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        ratios = (history / history.shift(1)).to_numpy(dtype=float)
        ruinous = ratios + values <= 0
    if ruinous.any():
        row, column = (int(i[0]) for i in np.nonzero(ruinous))
        raise ValueError(
            f"the cash flow of {history.columns[column]} at {history.index[row]} makes its "
            f"one-bar total return -100% or less (a price return of {ratios[row, column] - 1:.4%} "
            f"plus a cash flow of {values[row, column]:.4%}). Cash flows are fractions of the "
            "previous bar's price: one basis point of funding paid by a long is -0.0001"
        )
    # Labels of the window cross the bars that end at its rows after the first, and a bar's cash
    # flow matters only where both of its prices are known.
    window = history.index > grid[0]
    priced = (history.notna() & history.shift(1).notna()).loc[window]
    unknown = int((priced & flows.loc[window].isna()).to_numpy().sum())
    if unknown:
        total = int(priced.to_numpy().sum())
        warnings.warn(
            f"cash flows are unknown (NaN) on {unknown:,} of {total:,} priced bars in the window, "
            "so every label across them is missing; fill a bar with 0 only if nothing was paid "
            "over it",
            UserWarning,
            stacklevel=4,
        )
    return flows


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
    cash_flows: pd.DataFrame | None = None,
) -> Panel:
    """Align `factor` with `prices`, and `cash_flows` if given, on the window of `config`.

    The grid is the rows of `prices` inside `[start, end)`. Prices at or after `end` are dropped,
    so no label can end beyond the window, and factor rows outside the window are ignored.
    Assets without prices are dropped with a warning. Cash flows are put on the price rows
    before `end`, `NaN` where a row has none, with a warning when a priced bar of the window
    has an unknown cash flow.

    Raises:
        ValueError: If a table is malformed, the factor has scores on timestamps without prices,
            a cash flow falls between price rows or makes a one-bar total return -100% or
            less, or the window contains no bars.
    """
    prices = clean_prices(prices)
    wide = clean_factor(factor)
    flows = None if cash_flows is None else clean_cash_flows(cash_flows, prices)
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
    return Panel(
        factor=wide.reindex(index=grid, columns=prices.columns),
        prices=prices.loc[grid],
        history=history,
        start=start,
        end=end,
        bar=bar,
        cash_flows=None if flows is None else _align_cash_flows(flows, history, grid, end),
    )
