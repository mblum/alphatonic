"""Check that a factor uses no future data, and no more history than it declares.

A score that depends on later prices makes every statistic of an evaluation meaningless, and
nothing in the factor and price tables shows it. These checks recompute the factor on truncated
history and compare the scores with those computed from all of it. They test the function they
are given, on the data they are given, at the cuts they are given: they find dependence on later
rows, not data that was already wrong when it was loaded.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Hashable, Iterable
from dataclasses import dataclass
from numbers import Integral, Real
from typing import Any, Literal

import numpy as np
import pandas as pd

from alphatonic.inputs import clean_factor, utc_index


@dataclass(frozen=True)
class Mismatch:
    """A score that changed when the history given to the factor changed."""

    check: Literal["look-ahead", "lookback"]
    """The check that found it."""

    cut: int
    """The cut, in bars: the truncated history was the first `cut` bars of the data (look-ahead
    check) or the `lookback` bars before the cut (lookback check)."""

    row: int
    """Position of the score's bar among the timestamps of the data, from 0. For a wide table
    this is the row number."""

    timestamp: pd.Timestamp
    """Timestamp of the score's bar, as in the data."""

    asset: Hashable
    """The asset, as labelled by the factor."""

    expected: float
    """The score computed from all the data; `NaN` if there was none."""

    found: float
    """The score computed from the truncated history; `NaN` if there was none."""


@dataclass(frozen=True)
class CausalityReport:
    """The outcome of [`check_causal`][alphatonic.check_causal].

    Print it for a summary. Two scores agree when both are missing, or when both are present
    and `abs(found - expected) <= atol + rtol * abs(expected)`. A score present on one side
    only disagrees, and its difference counts as infinite.
    """

    causal: bool
    """`True` if no score before a cut changed when the bars from the cut on were removed."""

    bounded: bool | None
    """`True` if the score at the bar before each cut was the same when computed from the last
    `lookback` bars alone, `False` if one differed, and `None` without a `lookback`."""

    bars: int
    """Number of bars (distinct timestamps) in the data."""

    cuts: tuple[int, ...]
    """The cuts checked, in bars, in increasing order."""

    lookback: int | None
    """The number of bars the factor declared it needs, including the bar it scores."""

    rtol: float
    """Relative tolerance of the comparison."""

    atol: float
    """Absolute tolerance of the comparison."""

    lookahead_mismatches: int
    """Number of scores that changed in the look-ahead check, summed over the cuts. A bar
    before several cuts is compared once at each of them."""

    lookahead_difference: float
    """Largest absolute difference between a score from all the data and the same score from
    the bars before a cut; infinite if a score was present on one side only."""

    first_lookahead: Mismatch | None
    """The earliest score that changed in the look-ahead check, or `None`. Among scores of the
    same bar, the one at the smallest cut, then the first asset."""

    lookback_mismatches: int | None
    """Number of scores that differed in the lookback check; `None` without a `lookback`."""

    lookback_difference: float | None
    """Largest absolute difference in the lookback check, infinite if a score was present on
    one side only; `None` without a `lookback`."""

    first_lookback: Mismatch | None
    """The earliest score that differed in the lookback check, or `None`."""

    def __str__(self) -> str:
        """Summarise both checks, with the first mismatch of each."""
        cuts = ", ".join(map(str, self.cuts))
        lines = [
            f"Causality check of {self.bars} bars at cuts {cuts} "
            f"(rtol {self.rtol:g}, atol {self.atol:g})"
        ]
        largest = f"largest difference {_difference(self.lookahead_difference)}"
        if self.causal:
            lines.append(
                "look-ahead: passed. No score before a cut changed when the bars from the cut "
                f"on were removed ({largest})."
            )
        else:
            lines.append(
                f"look-ahead: failed. {self.lookahead_mismatches} scores before a cut changed "
                f"when the bars from the cut on were removed; {largest}."
            )
            if self.first_lookahead is not None:
                lines.append(
                    _first_line(self.first_lookahead, "the first", self.first_lookahead.cut)
                )
        if self.bounded is None or self.lookback_difference is None:
            lines.append("lookback: not checked. Pass lookback to check it.")
            return "\n".join(lines)
        largest = f"largest difference {_difference(self.lookback_difference)}"
        if self.bounded:
            lines.append(
                "lookback: passed. Each score at the bar before a cut was the same from its last "
                f"{self.lookback} bars alone ({largest})."
            )
        else:
            lines.append(
                f"lookback: failed. {self.lookback_mismatches} scores at the bar before a cut "
                f"differed when computed from their last {self.lookback} bars alone; {largest}."
            )
            if self.first_lookback is not None:
                lines.append(_first_line(self.first_lookback, "the last", self.lookback))
        return "\n".join(lines)


def check_causal(
    compute: Callable[[Any], pd.DataFrame | pd.Series],
    data: pd.DataFrame | pd.Series,
    *,
    cuts: Iterable[int] | None = None,
    lookback: int | None = None,
    rtol: float = 1e-9,
    atol: float = 1e-12,
) -> CausalityReport:
    """Check that a factor's scores do not change when later data is removed.

    `compute` turns history into scores. It is called once on all of `data`, then once on the
    first `cut` bars for each cut (the look-ahead check): every score before the cut must equal
    the score computed from all of the data. Removing later data must change no earlier score,
    so this finds `shift(-k)`, centred windows, statistics over the whole sample and anything
    else that reads ahead, at any bar before the cut, not only the last one.

    With `lookback`, the number of bars the factor says a score needs (counting the bar it
    scores), `compute` is also called on the `lookback` bars before each cut (the lookback
    check): the score at the bar before the cut must equal the one computed from all the data.
    This finds factors that use more history than they declare, such as an expanding mean.
    A 20-bar momentum, `prices / prices.shift(20) - 1`, needs 21 bars.

    Each cut costs one call to `compute`, two with `lookback`, after the call on all the data.
    Each call gets its own copy of the rows, so `compute` cannot change `data` or the other
    calls, even if it modifies its input.

    The checks show dependence on later rows of `data`. They cannot see information that was
    already in `data` too early, such as restated fundamentals or a universe chosen from
    today's survivors, and they test only the cuts they are given.

    Args:
        compute: The factor: it takes rows of `data` and returns their scores, either as a
            DataFrame with one row per timestamp and one column per asset or as a Series indexed
            by `(timestamp, asset)`, the shapes [`evaluate`][alphatonic.evaluate] accepts.
            Scores may sit only on timestamps of the rows it was given; `NaN` and infinity
            mean no score.
        data: The history `compute` reads: a DataFrame or Series indexed by timestamp, one row
            per bar, such as prices, or with candle fields in a column level; or a long table
            whose index has one level of timestamps, such as `(timestamp, asset)`. It must be
            sorted by time. Each distinct timestamp is a bar.
        cuts: Where to cut, as numbers of bars to keep, each from 1 to one less than the number
            of bars, and at least `lookback`. By default the cuts a quarter, a half and three
            quarters of the way from `lookback` (or 0) to the number of bars, rounded down.
        lookback: The number of bars a score needs, including the bar it scores. `None` skips
            the lookback check.
        rtol: Relative tolerance, taken relative to the score from all the data.
        atol: Absolute tolerance.

    Returns:
        A [`CausalityReport`][alphatonic.CausalityReport] with both outcomes, the largest
            differences and the first mismatch of each check.

    Raises:
        TypeError: If `data`, the options or a result of `compute` have the wrong type or index.
        ValueError: If `data` is unsorted or too short, a cut or option is out of range,
            `compute` returns scores at timestamps it was not given, or a check had no score to
            compare at any cut.

    Examples:
        ```python
        from alphatonic import check_causal
        from alphatonic.demo import synthetic_market

        _, prices = synthetic_market(n_assets=10, n_bars=300, seed=0)


        def momentum(prices):
            return prices / prices.shift(20) - 1


        report = check_causal(momentum, prices, lookback=21)
        print(report.causal, report.bounded, report.cuts)  # True True (90, 160, 230)

        peeking = check_causal(lambda prices: prices.shift(-1) / prices - 1, prices)
        print(peeking.causal, peeking.first_lookahead.row)  # False 74
        print(peeking)
        ```
    """
    if not isinstance(data, pd.DataFrame | pd.Series):
        raise TypeError(f"data must be a DataFrame or a Series, not {type(data).__name__}")
    if not callable(compute):
        raise TypeError(f"compute must be callable, not {type(compute).__name__}")
    lookback = _bar_count(lookback, "lookback")
    rtol, atol = _tolerance(rtol, "rtol"), _tolerance(atol, "atol")
    times, bounds = _bars(data)
    bars = len(times)
    if lookback is not None and lookback >= bars:
        raise ValueError(
            f"lookback is {lookback} bars but data has only {bars}; the lookback check needs a "
            "cut with lookback bars before it and at least one bar after it"
        )
    cuts = _default_cuts(bars, lookback) if cuts is None else _cuts(cuts, bars, lookback)
    utc = utc_index(times, "data")

    full = _scores(compute, data, utc, f"all {bars} bars of data")
    lookahead = _Tally()
    for cut in cuts:
        truncated = _scores(
            compute,
            data.iloc[: bounds[cut]],
            utc[:cut],
            f"the first {cut} of the {bars} bars of data",
        )
        lookahead.add(full, truncated, utc, times, 0, cut, "look-ahead", rtol, atol)
    if not lookahead.compared:
        raise ValueError(
            "the look-ahead check compared nothing: no bar before any cut has a score from "
            f"compute (cuts {', '.join(map(str, cuts))}). Choose later cuts or give more history"
        )
    tally = None
    if lookback is not None:
        tally = _Tally()
        for cut in cuts:
            window = _scores(
                compute,
                data.iloc[bounds[cut - lookback] : bounds[cut]],
                utc[cut - lookback : cut],
                f"the {lookback} bars of data before cut {cut}",
            )
            tally.add(full, window, utc, times, cut - 1, cut, "lookback", rtol, atol)
        if not tally.compared:
            raise ValueError(
                "the lookback check compared nothing: the bar before each cut "
                f"({', '.join(str(cut - 1) for cut in cuts)}) has no score from compute. Choose "
                "cuts just after bars that have scores"
            )
    return CausalityReport(
        causal=not lookahead.mismatches,
        bounded=None if tally is None else not tally.mismatches,
        bars=bars,
        cuts=cuts,
        lookback=lookback,
        rtol=rtol,
        atol=atol,
        lookahead_mismatches=lookahead.mismatches,
        lookahead_difference=lookahead.difference,
        first_lookahead=lookahead.first,
        lookback_mismatches=None if tally is None else tally.mismatches,
        lookback_difference=None if tally is None else tally.difference,
        first_lookback=None if tally is None else tally.first,
    )


def assert_causal(
    compute: Callable[[Any], pd.DataFrame | pd.Series],
    data: pd.DataFrame | pd.Series,
    *,
    cuts: Iterable[int] | None = None,
    lookback: int | None = None,
    rtol: float = 1e-9,
    atol: float = 1e-12,
) -> CausalityReport:
    """Raise `AssertionError` unless a factor passes [`check_causal`][alphatonic.check_causal].

    The arguments are those of `check_causal`. Use it in a test of your factor code, or before
    an evaluation.

    Returns:
        The report, when every check that ran passed.

    Raises:
        AssertionError: If a score changed when later data was removed, or, with `lookback`,
            differed when computed from its last `lookback` bars. The message is the printed
            report, with the first score that changed.
        TypeError: As for `check_causal`.
        ValueError: As for `check_causal`.

    Examples:
        ```python
        from alphatonic import assert_causal
        from alphatonic.demo import synthetic_market

        _, prices = synthetic_market(n_assets=10, n_bars=300, seed=0)
        assert_causal(lambda prices: prices / prices.shift(20) - 1, prices, lookback=21)

        try:
            assert_causal(lambda prices: prices - prices.mean(), prices)
        except AssertionError as error:
            print(error)
        ```
    """
    report = check_causal(compute, data, cuts=cuts, lookback=lookback, rtol=rtol, atol=atol)
    if not report.causal or report.bounded is False:
        raise AssertionError(str(report))
    return report


class _Tally:
    """Mismatches of one check, accumulated over the cuts."""

    def __init__(self) -> None:
        self.compared = 0
        self.mismatches = 0
        self.difference = 0.0
        self.first: Mismatch | None = None

    def add(
        self,
        full: pd.DataFrame,
        other: pd.DataFrame,
        utc: pd.DatetimeIndex,
        times: pd.DatetimeIndex,
        first_row: int,
        cut: int,
        check: Literal["look-ahead", "lookback"],
        rtol: float,
        atol: float,
    ) -> None:
        """Compare the scores of the bars from `first_row` to `cut` (exclusive)."""
        rows = utc[first_row:cut]
        columns = full.columns.union(other.columns, sort=False)
        expected = full.reindex(index=rows, columns=columns).to_numpy(dtype=float)
        found = other.reindex(index=rows, columns=columns).to_numpy(dtype=float)
        has_expected, has_found = ~np.isnan(expected), ~np.isnan(found)
        both = has_expected & has_found
        with np.errstate(over="ignore", invalid="ignore"):
            difference = np.where(both, np.abs(found - expected), np.inf)
            differs = np.where(
                both, difference > atol + rtol * np.abs(expected), has_expected | has_found
            )
        compared = has_expected | has_found
        if not compared.any():
            return
        self.compared += int(compared.sum())
        self.difference = max(self.difference, float(difference[compared].max()))
        count = int(differs.sum())
        if not count:
            return
        self.mismatches += count
        position = int(np.argmax(differs))  # Row-major: the earliest bar, then the first asset.
        i, j = divmod(position, differs.shape[1])
        row = first_row + i
        if self.first is None or row < self.first.row:
            self.first = Mismatch(
                check=check,
                cut=cut,
                row=row,
                timestamp=times[row],
                asset=columns[j],
                expected=float(expected[i, j]),
                found=float(found[i, j]),
            )


def _bars(data: pd.DataFrame | pd.Series) -> tuple[pd.DatetimeIndex, np.ndarray]:
    """Return the distinct timestamps of `data` and the row where each bar starts.

    The second array has one more entry than the first, the number of rows, so the rows of bars
    `a` to `b` (exclusive) are `bounds[a]:bounds[b]`.
    """
    index = data.index
    if isinstance(index, pd.MultiIndex):
        levels = [
            level
            for level in range(index.nlevels)
            if pd.api.types.is_datetime64_any_dtype(index.get_level_values(level).dtype)
        ]
        if len(levels) != 1:
            raise TypeError(
                "a data MultiIndex needs exactly one level of timestamps, the bars; "
                f"this one has {len(levels)}"
            )
        stamps = index.get_level_values(levels[0])
    elif isinstance(index, pd.DatetimeIndex):
        stamps = index
        if stamps.has_duplicates:
            raise ValueError(
                "data has duplicate timestamps; each bar needs exactly one row, or use a long "
                "table indexed by (timestamp, asset)"
            )
    else:
        raise TypeError(
            "data must be indexed by timestamps (a DatetimeIndex), or by a MultiIndex with one "
            f"level of timestamps, not {type(index).__name__}"
        )
    stamps = pd.DatetimeIndex(stamps)
    if stamps.hasnans:
        raise ValueError("data has missing timestamps (NaT) in its index")
    if not stamps.is_monotonic_increasing:
        raise ValueError("data must be sorted by time; call sort_index() first")
    times = pd.DatetimeIndex(stamps.unique())
    if len(times) < 2:
        raise ValueError(
            f"data has {len(times)} bars; the check needs at least two, one to keep and one to "
            "remove"
        )
    bounds = np.append(stamps.searchsorted(times, side="left"), len(stamps))
    return times, bounds


def _scores(
    compute: Callable[[Any], pd.DataFrame | pd.Series],
    rows: pd.DataFrame | pd.Series,
    given: pd.DatetimeIndex,
    description: str,
) -> pd.DataFrame:
    """Call `compute` on a copy of `rows` and return its scores as a wide UTC table."""
    try:
        result = compute(rows.copy(deep=True))
    except Exception as error:
        error.add_note(f"alphatonic.check_causal: raised by compute on {description}")
        raise
    try:
        wide = clean_factor(result)
    except (TypeError, ValueError) as error:
        kind = TypeError if isinstance(error, TypeError) else ValueError
        raise kind(
            f"compute on {description} returned scores that evaluate cannot read: {error}"
        ) from error
    stray = ~wide.index.isin(given)
    if stray.any():
        scored = wide.loc[stray].notna().any(axis=1)
        if scored.any():
            raise ValueError(
                f"compute on {description} returned scores at {int(scored.sum())} timestamps "
                f"that are not among the bars it was given, the first at {scored[scored].index[0]}"
                ". Scores must sit on the bars of its input"
            )
        wide = wide.loc[~stray]
    return wide


def _default_cuts(bars: int, lookback: int | None) -> tuple[int, ...]:
    """Spread three cuts evenly over the bars from `lookback` (or the first) to the last."""
    floor = lookback or 0
    candidates = {floor + (bars - floor) * quarter // 4 for quarter in (1, 2, 3)}
    return tuple(sorted(c for c in candidates if max(floor, 1) <= c <= bars - 1))


def _cuts(cuts: Iterable[int], bars: int, lookback: int | None) -> tuple[int, ...]:
    if isinstance(cuts, str | bytes) or not isinstance(cuts, Iterable):
        raise TypeError(
            f"cuts must be numbers of bars to keep, such as (100, 200), not {type(cuts).__name__}"
        )
    values = []
    for cut in cuts:
        if not isinstance(cut, Integral) or isinstance(cut, bool):
            raise TypeError(f"each cut must be a whole number of bars, not {cut!r}")
        cut = int(cut)
        if not 1 <= cut <= bars - 1:
            raise ValueError(
                f"cut {cut} is out of range: a cut is the number of bars to keep, from 1 to "
                f"{bars - 1} for data with {bars} bars, so that some are kept and some removed"
            )
        if lookback is not None and cut < lookback:
            raise ValueError(
                f"cut {cut} keeps fewer bars than lookback={lookback}; each cut needs at least "
                "lookback bars before it"
            )
        values.append(cut)
    if not values:
        raise ValueError("cuts is empty; pass at least one cut, or None for the default cuts")
    return tuple(sorted(set(values)))


def _bar_count(value: int | None, name: str) -> int | None:
    if value is None:
        return None
    if not isinstance(value, Integral) or isinstance(value, bool):
        raise TypeError(f"{name} must be a whole number of bars, not {value!r}")
    if value < 1:
        raise ValueError(f"{name} must be at least 1 bar, not {value}")
    return int(value)


def _tolerance(value: float, name: str) -> float:
    if not isinstance(value, Real) or isinstance(value, bool):
        raise TypeError(f"{name} must be a number, not {value!r}")
    value = float(value)
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be finite and at least 0, not {value}")
    return value


def _difference(value: float) -> str:
    if math.isinf(value):
        return "inf (a score present on one side only)"
    return f"{value:.3g}"


def _first_line(mismatch: Mismatch, which: str, count: int | None) -> str:
    return (
        f"  first: row {mismatch.row} ({mismatch.timestamp}), asset {mismatch.asset!r}, "
        f"cut {mismatch.cut}: {mismatch.expected:.10g} from all the data, "
        f"{mismatch.found:.10g} from {which} {count} bars"
    )
