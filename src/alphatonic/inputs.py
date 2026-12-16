"""Validate and align the factor and price tables an evaluation reads."""

from __future__ import annotations

import warnings
from collections.abc import Hashable, Mapping
from dataclasses import dataclass
from typing import Any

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


def clean_prices(prices: pd.DataFrame) -> pd.DataFrame:
    """Check a price table and return it with a sorted UTC index and float columns."""
    if not isinstance(prices, pd.DataFrame):
        raise TypeError(
            "prices must be a DataFrame with one row per bar and one column per asset, "
            f"not {type(prices).__name__}"
        )
    if prices.columns.nlevels != 1:
        raise ValueError(
            "prices must have one column level (the asset); select a field first, "
            "e.g. market['close']"
        )
    index = utc_index(prices.index, "prices")
    if prices.columns.has_duplicates:
        raise ValueError("prices has duplicate asset columns")
    if index.has_duplicates:
        raise ValueError("prices has duplicate timestamps; each bar needs exactly one row")
    if not index.is_monotonic_increasing:
        raise ValueError("prices must be sorted by time; call sort_index() first")
    frame = _numeric(prices, "prices").set_axis(index, axis=0)
    values = frame.to_numpy()
    if np.isinf(values).any():
        raise ValueError("prices must be finite; use NaN for a missing price")
    if (values <= 0).any():
        raise ValueError(
            "prices must be positive because returns are ratios; "
            "mask other values with NaN, e.g. prices.where(prices > 0)"
        )
    return frame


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
    factor: pd.DataFrame | pd.Series, prices: pd.DataFrame, config: EvaluationConfig
) -> Panel:
    """Align `factor` with `prices` on the evaluation window of `config`.

    The grid is the rows of `prices` inside `[start, end)`. Prices at or after `end` are dropped,
    so no label can end beyond the window, and factor rows outside the window are ignored.
    Assets without prices are dropped with a warning.

    Raises:
        ValueError: If a table is malformed, the factor has scores on timestamps without prices,
            or the window contains no bars.
    """
    prices = clean_prices(prices)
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
    return Panel(
        factor=wide.reindex(index=grid, columns=prices.columns),
        prices=prices.loc[grid],
        history=prices.loc[prices.index < end],
        start=start,
        end=end,
        bar=bar,
    )


@dataclass(frozen=True)
class Labels:
    """Labels of the bars or of the assets of the evaluation grid, as integer codes.

    `codes` holds the position of each label in `names`, or `-1` where there is none. Group
    labels have one row per bar and one column per asset; a static mapping is broadcast, so it
    takes no more memory than one row. Regime labels have one entry per bar.
    """

    names: tuple[str, ...]
    """The labels as text, sorted."""

    codes: np.ndarray
    """Codes with shape `(bars, assets)` for groups, or `(bars,)` for regimes."""


def _codes(values: np.ndarray, name: str) -> tuple[tuple[str, ...], np.ndarray]:
    """Encode labels as text: missing values (`None`, `NaN`, `pd.NA`) get the code `-1`."""
    flat = np.asarray(values, dtype=object).ravel()
    missing = pd.isna(flat)
    text = np.array([str(label) for label in flat[~missing]], dtype=object)
    if (text == "").any():
        raise ValueError(f"{name} labels must not be empty text; use None or NaN for no label")
    codes = np.full(len(flat), -1, dtype=np.int64)
    found, names = pd.factorize(text, sort=True)
    codes[~missing] = found
    return tuple(str(label) for label in names), codes.reshape(np.shape(values))


def _require_bars(index: pd.DatetimeIndex, grid: pd.DatetimeIndex, name: str) -> None:
    """Refuse labels that leave out bars of the evaluation window."""
    absent = grid[~grid.isin(index)]
    if len(absent):
        raise ValueError(
            f"{name} has no row for {len(absent)} of the {len(grid)} bars of the evaluation "
            f"window, the first at {absent[0]}. Give a row for every bar of the price table "
            f"in the window, with NaN where a bar has no label; to repeat a label known at an "
            f"earlier bar, reindex with method='ffill'"
        )


def clean_groups(
    groups: Mapping[Hashable, Any] | pd.Series | pd.DataFrame,
    grid: pd.DatetimeIndex,
    assets: pd.Index,
) -> Labels:
    """Check the group labels of `evaluate` and put them on the evaluation grid.

    A mapping or `Series` gives each asset one label for the whole window; a `DataFrame` gives a
    label per bar (rows, timestamps) and asset (columns), as known at that bar. A missing label
    (`None` or `NaN`), and an asset the labels do not name, puts that asset in no group at that
    bar. Labels are compared as text, so `1` and `"1"` are the same group. Assets that the labels
    name but the prices do not are ignored.

    Raises:
        TypeError: If `groups` has the wrong type or index.
        ValueError: If the labels name no priced asset, repeat an asset or a timestamp, leave
            out a bar of the window, or contain empty text.
    """
    if isinstance(groups, pd.DataFrame):
        if groups.index.nlevels != 1 or groups.columns.nlevels != 1:
            raise ValueError(
                "groups as a DataFrame needs one row per bar (timestamps) and one column per asset"
            )
        index = utc_index(groups.index, "groups")
        if index.has_duplicates:
            raise ValueError("groups has duplicate timestamps; each bar needs exactly one row")
        if groups.columns.has_duplicates:
            raise ValueError("groups has duplicate asset columns")
        _require_bars(index, grid, "groups")
        named = groups.columns
        frame = groups.set_axis(index, axis=0).reindex(index=grid, columns=assets)
        names, codes = _codes(frame.to_numpy(dtype=object), "group")
    elif isinstance(groups, pd.Series | Mapping):
        series = groups if isinstance(groups, pd.Series) else pd.Series(dict(groups), dtype=object)
        if series.index.nlevels != 1:
            raise ValueError(
                "groups as a Series gives each asset one label; for labels that change over time "
                "pass a DataFrame with one row per bar and one column per asset, e.g. "
                "series.unstack()"
            )
        if series.index.has_duplicates:
            duplicated = series.index[series.index.duplicated()][0]
            raise ValueError(f"groups names asset {duplicated!r} more than once")
        named = series.index
        names, row = _codes(series.reindex(assets).to_numpy(dtype=object), "group")
        codes = np.broadcast_to(row, (len(grid), len(assets)))
    else:
        raise TypeError(
            "groups must be a mapping or Series from asset to label, or a DataFrame of labels "
            f"with one row per bar and one column per asset, not {type(groups).__name__}"
        )
    if not assets.isin(named).any():
        raise ValueError(
            "groups labels none of the priced assets: the asset labels do not match (groups "
            f"names assets such as {list(named[:3])}, prices has {list(assets[:3])})"
        )
    return Labels(names=names, codes=codes)


def clean_regimes(regimes: pd.Series, grid: pd.DatetimeIndex) -> Labels:
    """Check the regime labels of `evaluate` and put them on the evaluation grid.

    `regimes` labels timestamps; it must have a row for every bar of the window. A missing label
    (`None` or `NaN`) leaves that timestamp out of every regime. Labels are compared as text.

    Raises:
        TypeError: If `regimes` is not a Series indexed by timestamps.
        ValueError: If it repeats a timestamp, leaves out a bar of the window, labels no bar of
            it, or contains empty text.
    """
    if not isinstance(regimes, pd.Series):
        raise TypeError(
            f"regimes must be a Series of labels indexed by timestamp, not {type(regimes).__name__}"
        )
    if regimes.index.nlevels != 1:
        raise ValueError("regimes needs one label per timestamp: a Series with one index level")
    index = utc_index(regimes.index, "regimes")
    if index.has_duplicates:
        raise ValueError("regimes has duplicate timestamps; each bar needs exactly one label")
    _require_bars(index, grid, "regimes")
    aligned = pd.Series(regimes.to_numpy(dtype=object), index=index).reindex(grid)
    names, codes = _codes(aligned.to_numpy(dtype=object), "regime")
    if not names:
        raise ValueError("regimes has no label at any bar of the evaluation window")
    return Labels(names=names, codes=codes)
