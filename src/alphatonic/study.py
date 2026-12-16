"""Keep every evaluation of a research question as a trial, and count the trials.

A p-value means what it says only for a test chosen in advance. Evaluate twenty variants of an
idea and the best one looks significant by chance. A [`Study`][alphatonic.Study] keeps each
evaluation it runs as a trial in one directory, counts the trials of each family of signals, and
reports every cross-sectional p-value next to that count. It also keeps a holdout period away from
in-sample evaluations and counts each look at it.

Each trial is a directory `<study>/<id>/`:

    record.json      what was evaluated, on which window and sample, and the flat metrics
    tables/          the tables, reloadable with `Evaluation.load`
    tearsheet.html   the tearsheet, only if the evaluation was asked to write it

`record.json` is written last, so a directory without one is an evaluation that did not finish,
and the study ignores it. A tearsheet can be as large as the compressed tables, so by default none
is stored: [`Study.render_tearsheet`][alphatonic.Study.render_tearsheet] and the server draw it
from the tables when it is asked for.
"""

from __future__ import annotations

import hashlib
import re
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final, Literal, cast
from uuid import uuid4

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, JsonValue, ValidationError, model_validator

from alphatonic.config import EvaluationConfig, _utc
from alphatonic.evaluation import Evaluation, evaluate
from alphatonic.export import FORMAT_VERSION as JSON_FORMAT_VERSION
from alphatonic.export import jsonable
from alphatonic.inputs import utc_index
from alphatonic.persistence import METADATA
from alphatonic.progress import ProgressFactory, silent
from alphatonic.selection import (
    MIN_OVERLAP,
    BacktestOverfitting,
    RankStability,
    Statistic,
    _effective,
    backtest_overfitting,
    ic_correlation,
    rank_stability,
    read_ics,
)

RECORD: Final = "record.json"
"""Name of the record file in a trial's directory."""

TEARSHEET: Final = "tearsheet.html"
"""Name of the tearsheet file in a trial's directory."""

TABLES: Final = "tables"
"""Name of the directory holding a trial's tables."""

IDENTIFIER: Final = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
"""What a trial identifier may look like, so that one never names a path outside the study."""

FORMAT_VERSION: Final = 1
"""Version of the record layout this module writes and reads."""

BOARD_COLUMNS: Final = (
    "created_at",
    "signal",
    "family",
    "parameters",
    "sample",
    "start",
    "end",
    "assets",
    "bar",
    "horizon",
    "cs_ic",
    "cs_z",
    "cs_p",
    "adjusted_p",
    "ts_ic",
    "ts_t",
    "ts_p",
    "ts_adjusted_p",
    "ts_cosine",
    "ts_cosine_t",
    "ts_cosine_p",
    "ts_cosine_adjusted_p",
    "ts_timing",
    "trials",
    "holdout_uses",
    "note",
)
"""Columns of [`Study.board`][alphatonic.Study.board], before those of the caller's context."""

DESCENDING: Final = frozenset(
    {
        "created_at",
        "assets",
        "cs_ic",
        "cs_z",
        "ts_ic",
        "ts_t",
        "ts_cosine",
        "ts_cosine_t",
        "ts_timing",
        "trials",
    }
)
"""Board columns that sort largest first unless asked otherwise; all others sort smallest first."""

_STATISTICS: Final = {
    "cs_ic": "cs.h{horizon}.spearman.mean",
    "cs_z": "cs.h{horizon}.spearman.hac_z",
    "cs_p": "cs.h{horizon}.spearman.hac_p_value",
    "ts_ic": "ts.h{horizon}.spearman.mean",
    "ts_t": "ts.h{horizon}.spearman.hac_t",
    "ts_p": "ts.h{horizon}.spearman.hac_p_value",
    "ts_cosine": "ts.h{horizon}.cosine.mean",
    "ts_cosine_t": "ts.h{horizon}.cosine.hac_t",
    "ts_cosine_p": "ts.h{horizon}.cosine.hac_p_value",
    "ts_timing": "ts.h{horizon}.cosine.mean_timing",
}
"""Board columns read from the metrics, by the metric name at a horizon."""

_ADJUSTED: Final = {
    "adjusted_p": "cs_p",
    "ts_adjusted_p": "ts_p",
    "ts_cosine_adjusted_p": "ts_cosine_p",
}
"""Board columns that scale a p-value by the trials of its family, by the column of the p-value."""

_INTERVALS: Final = {
    "cs_ci": "cs.h{horizon}.spearman.ci95",
    "ts_ci": "ts.h{horizon}.spearman.ci95",
    "ts_cosine_ci": "ts.h{horizon}.cosine.ci95",
}
"""Interval columns of [`Study.to_dict`][alphatonic.Study.to_dict], each with the prefix of the
metrics that hold its `_lower` and `_upper` ends."""

Sample = Literal["in_sample", "holdout"]
"""Which side of the holdout boundary a trial evaluated."""


class HoldoutError(ValueError):
    """Refuse a window that crosses the holdout boundary from the side it was asked for."""


class UnknownTrialError(LookupError):
    """Refuse an identifier that no finished trial of the study has."""


class Trial(BaseModel):
    """The record of one evaluation: what was evaluated, on which sample, and its metrics.

    Fields this version does not know are ignored when a record is read, so a record written by
    another tool with the same core fields still counts as a trial. A record of another
    `format_version` is unreadable.
    """

    model_config = ConfigDict(extra="ignore", frozen=True)

    format_version: Literal[1] = FORMAT_VERSION
    """Version of the record layout."""

    id: str
    """Identifier, which is also the name of the trial's directory."""

    created_at: datetime
    """When the evaluation ran, in UTC."""

    signal: str
    """Name of the signal evaluated."""

    family: str
    """Name the trials are counted under: the signal's name unless the caller pooled several
    signals that test one idea under a common name."""

    summary: str | None = None
    """One line saying what the signal bets on."""

    parameters: dict[str, JsonValue] = Field(default_factory=dict)
    """The signal's parameters."""

    sample: Sample
    """`in_sample` before the holdout boundary, `holdout` from it on."""

    holdout_start: datetime | None = None
    """The study's holdout boundary when the evaluation ran."""

    start: datetime
    """Inclusive start of the evaluated window, in UTC."""

    end: datetime
    """Exclusive end of the evaluated window, in UTC."""

    horizons: list[int]
    """Forward-return horizons, in bars."""

    delay: int = 0
    """Bars between a score and the start of its label."""

    assets: list[str] = Field(default_factory=list)
    """Assets with prices in the evaluation."""

    bar_seconds: float | None = None
    """Spacing of the bars in seconds if regular, otherwise `None`."""

    data_fingerprint: str | None = None
    """SHA-256 of the factor and price tables evaluated."""

    versions: dict[str, str | None] = Field(default_factory=dict)
    """Versions of alphatonic and of whatever the caller names, such as its own code."""

    context: dict[str, str] = Field(default_factory=dict)
    """Facts the caller supplied, such as how returns were adjusted or what checks the signal
    passed, shown in the tearsheet and the board."""

    note: str | None = None
    """The researcher's note, such as why this variant was run."""

    metrics: dict[str, float] = Field(default_factory=dict)
    """The flat metrics of [`Evaluation.metrics`][alphatonic.Evaluation.metrics]."""

    @model_validator(mode="before")
    @classmethod
    def _family_defaults_to_signal(cls, data: Any) -> Any:
        if isinstance(data, dict) and data.get("family") is None and "signal" in data:
            return {**data, "family": data["signal"]}
        return data


class Study:
    """Keep every evaluation of a research question as a trial in one directory.

    Run evaluations through [`evaluate`][alphatonic.Study.evaluate] instead of
    [`alphatonic.evaluate`][alphatonic.evaluate]: the study saves each result, refuses windows
    that cross the holdout boundary, and counts trials per family. Read the trials back with
    [`trials`][alphatonic.Study.trials] and compare them with [`board`][alphatonic.Study.board].
    Delete nothing from the directory: the trial count is what keeps the p-values honest.

    Args:
        directory: Where the trials are kept. It is created by the first evaluation.
        holdout_start: First timestamp of the holdout period. In-sample evaluations end before
            it, and only an evaluation that asks for the holdout reads from it on. `None` means
            no holdout. Naive timestamps are UTC.
        name: The project's name, shown in each tearsheet's specification and on the list of
            trials.
    """

    def __init__(
        self,
        directory: str | Path,
        *,
        holdout_start: datetime | pd.Timestamp | str | None = None,
        name: str | None = None,
    ) -> None:
        self.directory = Path(directory)
        self.holdout_start = _utc(holdout_start)
        self.name = name

    def __repr__(self) -> str:
        """Describe the study by its directory and holdout boundary."""
        return f"Study({str(self.directory)!r}, holdout_start={self.holdout_start!r})"

    def window(
        self,
        start: datetime | pd.Timestamp | str | None = None,
        end: datetime | pd.Timestamp | str | None = None,
        *,
        holdout: bool = False,
    ) -> tuple[datetime | None, datetime | None]:
        """Return the evaluation window after applying the holdout rule.

        An in-sample window ends at the holdout boundary unless it ends earlier; a holdout window
        starts there unless it starts later. Call this before computing a signal to know which
        data it may read.

        Args:
            start: Inclusive start, or `None` for the first score (the boundary on the holdout).
            end: Exclusive end, or `None` for the end of the prices (the boundary in sample).
            holdout: Evaluate the holdout instead of the in-sample period.

        Returns:
            The start and end, as UTC datetimes or `None`.

        Raises:
            HoldoutError: If an in-sample window ends after the boundary, a holdout window starts
                before it, the holdout is asked for and the study has none, or the window is
                empty.
        """
        first, last, boundary = _utc(start), _utc(end), self.holdout_start
        if boundary is None:
            if holdout:
                raise HoldoutError("this study has no holdout; pass holdout_start to Study")
        elif holdout:
            first = first or boundary
            if first < boundary:
                raise HoldoutError(
                    f"a holdout evaluation starts at or after {boundary:%Y-%m-%d %H:%M}, "
                    f"not {first:%Y-%m-%d %H:%M}"
                )
        else:
            last = last or boundary
            if last > boundary:
                raise HoldoutError(
                    f"an in-sample evaluation ends at or before the holdout start "
                    f"{boundary:%Y-%m-%d %H:%M}, not {last:%Y-%m-%d %H:%M}; pass holdout=True to "
                    f"evaluate the holdout"
                )
        if first is not None and last is not None and last <= first:
            raise HoldoutError(f"the window [{first}, {last}) is empty")
        return first, last

    def evaluate(
        self,
        factor: pd.DataFrame | pd.Series,
        prices: pd.DataFrame,
        config: EvaluationConfig | None = None,
        *,
        signal: str,
        summary: str | None = None,
        family: str | None = None,
        parameters: dict[str, JsonValue] | None = None,
        holdout: bool = False,
        context: dict[str, str] | None = None,
        versions: dict[str, str | None] | None = None,
        note: str | None = None,
        report: bool = False,
        progress: ProgressFactory = silent,
        **options: Any,
    ) -> Trial:
        """Evaluate `factor` against `prices`, save the result as a trial, and return its record.

        The window of `config` passes through [`window`][alphatonic.Study.window] first. When the
        prices end before the window does, the window ends with them, so the record states the
        period evaluated. A failed evaluation saves nothing and is not counted.

        Args:
            factor: Scores, as for [`alphatonic.evaluate`][alphatonic.evaluate].
            prices: Prices, as for `alphatonic.evaluate`.
            config: The evaluation options.
            signal: Name of the signal, used in the identifier and the tearsheet's title.
            summary: One line saying what the signal bets on.
            family: Name to count the trial under; default: `signal`. Give variants of one idea
                under different names a common family so that they are counted together.
            parameters: The signal's parameters, recorded and shown under the title.
            holdout: Evaluate the holdout period. Each such evaluation is counted.
            context: Labelled facts to record and show, such as `{"Returns": "net of funding"}`.
                Keys must differ from the columns of [`board`][alphatonic.Study.board].
            versions: Versions to record next to alphatonic's, such as your code's commit.
            note: A note stored with the trial.
            report: Also write the tearsheet into the trial's directory. By default it is not
                stored, because it can be as large as the compressed tables; draw it from them with
                [`render_tearsheet`][alphatonic.Study.render_tearsheet] or the server.
            progress: A progress display; see `alphatonic.progress`.
            **options: Fields of `EvaluationConfig`, instead of `config`.

        Returns:
            The trial's record.

        Raises:
            HoldoutError: If the window crosses the holdout boundary.
            TypeError: If an input has the wrong type, or both `config` and options are given.
            ValueError: If an input, an option or a context key is invalid.
        """
        if config is not None and options:
            raise TypeError("pass either a config or keyword options, not both")
        config = config or EvaluationConfig(**options)
        clashes = sorted(set(context or {}) & {"id", *BOARD_COLUMNS})
        if clashes:
            raise ValueError(f"context keys {clashes} are board columns; rename them")
        start, end = self.window(config.start, config.end, holdout=holdout)
        data_end = _data_end(prices)
        if data_end is not None:
            if start is not None and start >= data_end:
                raise ValueError(
                    f"the prices end at {data_end:%Y-%m-%d %H:%M}, at or before the window "
                    f"starts at {start:%Y-%m-%d %H:%M}"
                )
            if end is not None and end > data_end:
                end = data_end
        config = config.model_copy(update={"start": start, "end": end})
        result = evaluate(factor, prices, config, progress=progress)

        created = datetime.now(UTC)
        trial = Trial(
            id=f"{created:%Y%m%d-%H%M%S}-{_slug(signal)}-{uuid4().hex[:6]}",
            created_at=created,
            signal=signal,
            family=family or signal,
            summary=summary,
            parameters=parameters or {},
            sample="holdout" if holdout else "in_sample",
            holdout_start=self.holdout_start,
            start=result.start.to_pydatetime(),
            end=result.end.to_pydatetime(),
            horizons=list(config.horizons),
            delay=config.delay,
            assets=_assets(result),
            bar_seconds=None if result.bar is None else result.bar.total_seconds(),
            data_fingerprint=_fingerprint(factor, prices),
            versions={"alphatonic": _version(), **(versions or {})},
            context=context or {},
            note=note,
            metrics=result.metrics(),
        )
        directory = self.directory / trial.id
        # Reserve the identifier before writing any tables. Even a forced UUID collision
        # must never replace a completed trial (or an abandoned attempt).
        directory.mkdir(parents=True, exist_ok=False)
        result.save(directory / TABLES)
        if report:
            count = 1 + sum(item.family == trial.family for item in self.trials())
            result.tearsheet(directory / TEARSHEET, **self._tearsheet(trial, count, None))
        partial = directory / f"{RECORD}.partial"
        partial.write_text(trial.model_dump_json(indent=2) + "\n", encoding="utf-8")
        partial.replace(directory / RECORD)
        return trial

    def trials(self) -> list[Trial]:
        """Return every finished trial, newest first; see `unreadable` for records that fail."""
        return self._scan()[0]

    def unreadable(self) -> list[Path]:
        """Return the records that exist but cannot be read, such as a truncated file."""
        return self._scan()[1]

    def trial(self, identifier: str) -> Trial:
        """Return the record of one finished trial.

        Raises:
            UnknownTrialError: If the identifier is malformed or no finished trial has it.
        """
        path = self.directory / identifier / RECORD
        if not IDENTIFIER.match(identifier) or not path.is_file():
            raise UnknownTrialError(
                f"no finished trial is called {identifier!r} in {self.directory}"
            )
        return Trial.model_validate_json(path.read_text(encoding="utf-8"))

    def evaluation(self, identifier: str) -> Evaluation:
        """Reload the tables of one finished trial.

        Raises:
            UnknownTrialError: If the identifier is malformed or no finished trial has it.
        """
        self.trial(identifier)
        return Evaluation.load(self.directory / identifier / TABLES)

    def render_tearsheet(self, identifier: str) -> str:
        """Return the tearsheet of one finished trial as a page of HTML, drawn from its tables.

        The page shows the study's name, the trial's context and note, and its family's count of
        trials now, the count [`board`][alphatonic.Study.board] multiplies the p-values by, with
        this trial's place in it ("5 of momentum; this one was number 2"). The page that
        `evaluate(report=True)` writes cannot know later trials, so it gives the count when the
        trial ran instead ("2 of momentum when it ran, this one included"). Nothing is
        recomputed.

        Raises:
            UnknownTrialError: If the identifier is malformed or no finished trial has it.
            FileNotFoundError: If the trial has no saved tables.
        """
        trial = self.trial(identifier)
        if not self._has_tables(identifier):
            raise FileNotFoundError(f"trial {identifier!r} has no saved tables to draw from")
        family = [item for item in self.trials() if item.family == trial.family]
        # Trials are never deleted, so those of the family created up to this one are the trials
        # that were counted when it ran.
        place = sum((item.created_at, item.id) <= (trial.created_at, trial.id) for item in family)
        options = self._tearsheet(trial, place, len(family))
        return self.evaluation(identifier).render_tearsheet(**options)

    def _has_tables(self, identifier: str) -> bool:
        return (self.directory / identifier / TABLES / METADATA).is_file()

    def board(
        self,
        horizon: int | None = None,
        *,
        sort: str | None = None,
        descending: bool | None = None,
    ) -> pd.DataFrame:
        """Return one row per trial with its headline statistics at one horizon, newest first.

        Trials are counted per family, across all parameters and both samples. `adjusted_p`,
        `ts_adjusted_p` and `ts_cosine_adjusted_p` are the p-values `cs_p`, `ts_p` and
        `ts_cosine_p` times that count, at most 1: Bonferroni's correction over the family, for
        each p-value on its own. The count is a lower bound on the alternatives tried, because
        variants run outside the study, or abandoned before evaluation, are not in it.

        Args:
            horizon: Horizon of the statistics, in bars; default: the smallest horizon of any
                trial.
            sort: A column to sort by instead, such as `adjusted_p`: any column but
                `parameters`, including the context keys. Rows without a value come last.
            descending: Largest first; default: largest first for the ICs, z- and t-statistics,
                counts and `created_at`, smallest first for everything else.

        Returns:
            A table indexed by trial identifier with the columns in `BOARD_COLUMNS`, then one
            column per context key. Statistics a trial lacks at the horizon are `NaN`.

        Raises:
            ValueError: If `sort` names no sortable column. The message lists them.
        """
        return self._board(self.trials(), horizon, sort, descending)

    def to_dict(
        self,
        horizon: int | None = None,
        *,
        sort: str | None = None,
        descending: bool | None = None,
    ) -> dict[str, Any]:
        """Return the study as plain JSON values: its trials with the board's statistics.

        The trials come in the order of [`board`][alphatonic.Study.board] with the same
        arguments, newest first by default, and carry the board's columns, so a page that lists
        them needs nothing else. Each trial also carries the 95% interval of its cross-sectional
        rank IC as `cs_ci_lower` and `cs_ci_upper`, and the 95% bootstrap intervals of its
        time-series rank IC as `ts_ci_lower` and `ts_ci_upper` and of its time-series cosine IC as
        `ts_cosine_ci_lower` and `ts_cosine_ci_upper`. Each is `None` when the trial has no
        inference at the horizon, and the time-series ones when the bootstrap was off. Missing
        statistics are `None`, timestamps are ISO 8601 strings in UTC, and
        `json.dumps(..., allow_nan=False)` succeeds. The results reference describes
        the layout.

        Args:
            horizon: Horizon of the statistics, in bars; default: the smallest of any trial.
            sort: A board column to sort by; default: `created_at`.
            descending: Largest first; default: the column's own direction, as for `board`.

        Returns:
            A dictionary with `format` (`"alphatonic.study"`), `format_version`, `name`,
            `holdout_start`, `horizon`, `horizons` (of all trials), `sort`, `descending`,
            `context_keys`, `families`, `trials` and `unreadable`.

        Raises:
            ValueError: If `sort` names no sortable column. The message lists them.
        """
        trials, unreadable = self._scan()
        horizons = sorted({h for trial in trials for h in trial.horizons})
        if horizon is None:
            horizon = horizons[0] if horizons else None
        sort = sort or "created_at"
        descending = sort in DESCENDING if descending is None else descending
        board = self._board(trials, horizon, sort, descending)
        records = {trial.id: trial for trial in trials}
        families: dict[str, dict[str, int]] = {}
        for trial in trials:
            counts = families.setdefault(trial.family, {"trials": 0, "holdout_uses": 0})
            counts["trials"] += 1
            counts["holdout_uses"] += trial.sample == "holdout"
        keys = list(dict.fromkeys(key for trial in trials for key in trial.context))
        rows = []
        for identifier, row in board.iterrows():
            trial = records[str(identifier)]
            # A tearsheet that was not stored is drawn from the tables when the server is asked.
            stored = (self.directory / trial.id / TEARSHEET).is_file()
            tearsheet = stored or self._has_tables(trial.id)
            interval = {
                f"{column}_{side}": trial.metrics.get(f"{name.format(horizon=horizon)}_{side}")
                for column, name in _INTERVALS.items()
                for side in ("lower", "upper")
            }
            rows.append(
                {
                    "id": trial.id,
                    "created_at": trial.created_at,
                    "signal": trial.signal,
                    "family": trial.family,
                    "summary": trial.summary,
                    "parameters": trial.parameters,
                    "note": trial.note,
                    "sample": trial.sample,
                    "start": trial.start,
                    "end": trial.end,
                    "horizons": trial.horizons,
                    "delay": trial.delay,
                    "assets": len(trial.assets) or None,
                    "bar_seconds": trial.bar_seconds,
                    **{column: row[column] for column in (*_STATISTICS, *_ADJUSTED)},
                    **interval,
                    "trials": row["trials"],
                    "holdout_uses": row["holdout_uses"],
                    "context": trial.context,
                    "files": {
                        "record": f"{trial.id}/{RECORD}",
                        "tearsheet": f"{trial.id}/{TEARSHEET}" if tearsheet else None,
                    },
                }
            )
        document = {
            "format": "alphatonic.study",
            "format_version": JSON_FORMAT_VERSION,
            "name": self.name,
            "holdout_start": self.holdout_start,
            "horizon": horizon,
            "horizons": horizons,
            "sort": sort,
            "descending": descending,
            "context_keys": keys,
            "families": families,
            "trials": rows,
            "unreadable": [path.relative_to(self.directory).as_posix() for path in unreadable],
        }
        return cast(dict[str, Any], jsonable(document))

    def ic_by_timestamp(
        self,
        horizon: int | None = None,
        *,
        family: str | None = None,
        sample: Sample = "in_sample",
    ) -> pd.DataFrame:
        """Return each trial's cross-sectional rank IC at each timestamp, read from its tables.

        The board's `cs_ic` is the mean of each column. These series are what the selection
        checks compare: [`ic_correlation`][alphatonic.Study.ic_correlation],
        [`effective_trials`][alphatonic.Study.effective_trials],
        [`backtest_overfitting`][alphatonic.Study.backtest_overfitting] and
        [`rank_stability`][alphatonic.Study.rank_stability]. To check some of a family's trials
        only, pass their columns to the functions of `alphatonic.selection`. Nothing is
        recomputed.

        Args:
            horizon: Horizon of the IC, in bars; default: the smallest horizon of the trials of
                `family` and `sample`.
            family: Only the trials of this family; default: every family.
            sample: Only the trials of this sample, `in_sample` or `holdout`.

        Returns:
            One row per timestamp (UTC) at which any of the trials has a row, in time order, and
                one column per trial, named by its identifier, newest first; `NaN` where a trial has
                no IC. A trial without saved tables, or not evaluated at the horizon, has no column.

        Raises:
            ValueError: If `sample` is neither `in_sample` nor `holdout`.
        """
        return self._ics(horizon, family, sample)[0]

    def ic_correlation(
        self,
        horizon: int | None = None,
        *,
        family: str | None = None,
        sample: Sample = "in_sample",
        method: str = "spearman",
        min_overlap: int = MIN_OVERLAP,
    ) -> pd.DataFrame:
        """Correlate the per-timestamp rank IC series of every pair of trials.

        Each pair is correlated over the timestamps at which both have an IC; see
        [`alphatonic.selection.ic_correlation`][alphatonic.selection.ic_correlation]. Trials whose
        IC series move together are close variants, whatever their parameters say.

        Args:
            horizon: Horizon of the IC, in bars; default: the smallest horizon of the trials of
                `family` and `sample`.
            family: Only the trials of this family; default: every family.
            sample: Only the trials of this sample, `in_sample` or `holdout`.
            method: `spearman` or `pearson`.
            min_overlap: Fewest shared timestamps a correlation needs; below it the pair is
                `NaN`.

        Returns:
            A square table indexed both ways by the trials' identifiers, newest first, as the
                columns of [`ic_by_timestamp`][alphatonic.Study.ic_by_timestamp].

        Raises:
            ValueError: If `sample`, `method` or `min_overlap` is invalid.
        """
        ics = self._ics(horizon, family, sample)[0]
        return ic_correlation(ics, method=method, min_overlap=min_overlap)

    def effective_trials(
        self,
        horizon: int | None = None,
        *,
        sample: Sample = "in_sample",
        method: str = "spearman",
        min_overlap: int = MIN_OVERLAP,
    ) -> pd.DataFrame:
        """Return each family's effective number of independent trials beside its trial count.

        The board multiplies a p-value by the family's count of trials, which treats every trial
        as a separate chance of a false discovery, even variants whose results are nearly the
        same. The effective number counts trials by how correlated their IC series are: `n`
        uncorrelated trials count as `n`, near-copies of one trial as about one. It is a
        diagnostic for reading the board, whose `adjusted_p` does not use it; the explanation of
        the selection checks says what it does and does not guarantee.

        For each family it takes the trials of `sample` with saved tables at the horizon,
        correlates their rank IC series over the timestamps at which all of them have an IC
        (which keeps the matrix positive semi-definite), and applies
        [`alphatonic.selection.effective_trials`][alphatonic.selection.effective_trials].

        Args:
            horizon: Horizon of the IC, in bars; default: the smallest horizon of the trials of
                `sample`.
            sample: The trials to count, `in_sample` or `holdout`.
            method: Correlation of the IC series, `spearman` or `pearson`.
            min_overlap: Fewest shared timestamps the correlations need.

        Returns:
            One row per family of the study, indexed by family, newest family first, with `horizon`;
                `trials`, the board's count across both samples; `n_trials`, the trials used;
                `excluded`, the trials of `sample` left out because they have no saved tables or no
                IC at the horizon; `n_timestamps`, the timestamps at which every trial used has an
                IC; `effective_trials`, between 1 and `n_trials` (1 for a single trial); and
                `status`: `valid`, `no_trials`, `too_few_timestamps` (fewer than `min_overlap`) or
                `constant_ic` (a trial's IC does not vary over those timestamps), with
                `effective_trials` `NaN` unless `valid`.

        Raises:
            ValueError: If `sample`, `method` or `min_overlap` is invalid.
        """
        ics, horizon, considered, used = self._ics(horizon, None, sample)
        everything = self.trials()
        counts = Counter(trial.family for trial in everything)
        groups = {
            family: [trial.id for trial in used if trial.family == family]
            for family in dict.fromkeys(trial.family for trial in everything)
        }
        rows = []
        for family, (value, timestamps, status) in _effective(
            ics, groups, method, min_overlap
        ).items():
            members = groups[family]
            rows.append(
                {
                    "family": family,
                    "horizon": horizon,
                    "trials": counts[family],
                    "n_trials": len(members),
                    "excluded": sum(trial.family == family for trial in considered) - len(members),
                    "n_timestamps": timestamps,
                    "effective_trials": value,
                    "status": status,
                }
            )
        columns = ["family", "horizon", "trials", "n_trials", "excluded", "n_timestamps"]
        table = pd.DataFrame(rows, columns=[*columns, "effective_trials", "status"])
        return table.astype({"effective_trials": float}).set_index("family")

    def backtest_overfitting(
        self,
        family: str,
        horizon: int | None = None,
        *,
        sample: Sample = "in_sample",
        blocks: int = 16,
        statistic: Statistic = "mean",
    ) -> BacktestOverfitting:
        """Estimate the probability that selecting the family's best trial overfits.

        Combinatorially symmetric cross-validation (Bailey, Borwein, López de Prado and Zhu,
        2017) on the rank IC series of the family's trials of `sample` with saved tables at the
        horizon; see
        [`alphatonic.selection.backtest_overfitting`][alphatonic.selection.backtest_overfitting].
        It uses the timestamps at which all of them have an IC, and leaves `horizon - 1` of them
        out between blocks, so that no in-sample label shares a price move with an out-of-sample
        one. The check needs many variants and many timestamps; the explanation of the selection
        checks says why.

        Args:
            family: The family to check.
            horizon: Horizon of the IC, in bars; default: the smallest horizon of the family's
                trials of `sample`.
            sample: The trials to compare, `in_sample` or `holdout`.
            blocks: Number of blocks, even, at most 24.
            statistic: Performance of a trial on a set of timestamps: `mean` IC or `ic_ir`.

        Returns:
            The probability and the splits behind it, `NaN` with a status when it cannot be
                computed, such as for fewer than two trials.

        Raises:
            ValueError: If no trial of the study is in `family`, or an option is invalid.
        """
        ics, horizon = self._family_ics(family, horizon, sample)
        return backtest_overfitting(
            ics, blocks=blocks, statistic=statistic, purge=max(horizon - 1, 0)
        )

    def rank_stability(
        self,
        family: str,
        horizon: int | None = None,
        *,
        sample: Sample = "in_sample",
        periods: int = 2,
        statistic: Statistic = "mean",
    ) -> RankStability:
        """Correlate the ranking of the family's trials between consecutive periods.

        The Spearman correlation of the trials' performance in one period with that in the next,
        over the timestamps at which all of the family's trials of `sample` with saved tables at
        the horizon have an IC, with `horizon - 1` timestamps left out between periods; see
        [`alphatonic.selection.rank_stability`][alphatonic.selection.rank_stability].

        Args:
            family: The family to check.
            horizon: Horizon of the IC, in bars; default: the smallest horizon of the family's
                trials of `sample`.
            sample: The trials to compare, `in_sample` or `holdout`.
            periods: Number of consecutive periods; 2 compares the two halves.
            statistic: Performance of a trial in a period: `mean` IC or `ic_ir`.

        Returns:
            The correlations and the performance behind them, `NaN` with a status when they
                cannot be computed, such as for fewer than three trials.

        Raises:
            ValueError: If no trial of the study is in `family`, or an option is invalid.
        """
        ics, horizon = self._family_ics(family, horizon, sample)
        return rank_stability(ics, periods=periods, statistic=statistic, purge=max(horizon - 1, 0))

    def _ics(
        self, horizon: int | None, family: str | None, sample: str
    ) -> tuple[pd.DataFrame, int, list[Trial], list[Trial]]:
        """The IC table of the trials of `family` and `sample` with tables at the horizon.

        Returns the table, the horizon, the trials considered and the trials with a column.
        """
        if sample not in ("in_sample", "holdout"):
            raise ValueError(f"sample must be 'in_sample' or 'holdout', not {sample!r}")
        considered = [
            trial
            for trial in self.trials()
            if trial.sample == sample and (family is None or trial.family == family)
        ]
        if horizon is None:
            horizon = min((h for trial in considered for h in trial.horizons), default=1)
        used = [
            trial
            for trial in considered
            if horizon in trial.horizons and self._has_tables(trial.id)
        ]
        tables = {trial.id: self.directory / trial.id / TABLES for trial in used}
        return read_ics(tables, horizon), horizon, considered, used

    def _family_ics(
        self, family: str, horizon: int | None, sample: str
    ) -> tuple[pd.DataFrame, int]:
        if not any(trial.family == family for trial in self.trials()):
            families = ", ".join(sorted({trial.family for trial in self.trials()})) or "none"
            raise ValueError(
                f"no trial of this study is in family {family!r}; its families: {families}"
            )
        ics, horizon, _, _ = self._ics(horizon, family, sample)
        return ics, horizon

    def _board(
        self,
        trials: list[Trial],
        horizon: int | None,
        sort: str | None,
        descending: bool | None,
    ) -> pd.DataFrame:
        if horizon is None:
            horizon = min((h for trial in trials for h in trial.horizons), default=1)
        counts = Counter(trial.family for trial in trials)
        holdout = Counter(trial.family for trial in trials if trial.sample == "holdout")
        rows = []
        for trial in trials:
            bar = None if trial.bar_seconds is None else pd.Timedelta(trial.bar_seconds, "s")
            statistics = {
                column: trial.metrics.get(name.format(horizon=horizon), np.nan)
                for column, name in _STATISTICS.items()
            }
            rows.append(
                {
                    "id": trial.id,
                    "created_at": trial.created_at,
                    "signal": trial.signal,
                    "family": trial.family,
                    "parameters": trial.parameters,
                    "sample": trial.sample,
                    "start": trial.start,
                    "end": trial.end,
                    "assets": len(trial.assets) or None,
                    "bar": bar,
                    "horizon": horizon,
                    **statistics,
                    **{
                        column: float(np.minimum(1.0, statistics[p] * counts[trial.family]))
                        for column, p in _ADJUSTED.items()
                    },
                    "trials": counts[trial.family],
                    "holdout_uses": holdout[trial.family],
                    "note": trial.note,
                    **trial.context,
                }
            )
        keys = list(dict.fromkeys(key for trial in trials for key in trial.context))
        board = pd.DataFrame(rows, columns=["id", *BOARD_COLUMNS, *keys]).set_index("id")
        numbers = [*_STATISTICS, *_ADJUSTED]
        board[numbers] = board[numbers].astype(float)
        board["assets"] = board["assets"].astype("Int64")
        if sort is None:
            return board
        if sort not in board.columns or sort == "parameters":
            names = ", ".join(column for column in board.columns if column != "parameters")
            raise ValueError(f"cannot sort by {sort!r}; sort by one of {names}")
        reverse = sort in DESCENDING if descending is None else descending
        return board.sort_values(sort, ascending=not reverse, na_position="last", kind="stable")

    def _scan(self) -> tuple[list[Trial], list[Path]]:
        trials, unreadable = [], []
        if not self.directory.is_dir():
            return [], []
        for path in sorted(self.directory.glob(f"*/{RECORD}")):
            try:
                trials.append(Trial.model_validate_json(path.read_text(encoding="utf-8")))
            except (ValidationError, OSError):
                unreadable.append(path)
        trials.sort(key=lambda trial: trial.created_at, reverse=True)
        return trials, unreadable

    def _tearsheet(self, trial: Trial, place: int, total: int | None) -> dict[str, Any]:
        """Options of a trial's tearsheet: `place` in its family, of `total` now (None: unknown)."""
        if total is None:
            trials = f"{place} of {trial.family} when it ran, this one included"
        elif total == place:
            trials = f"{total} of {trial.family}, this one included"
        else:
            trials = f"{total} of {trial.family}; this one was number {place}"
        parameters = ", ".join(f"{name}={value}" for name, value in trial.parameters.items())
        context = {
            "Signal": f"{trial.signal}: {trial.summary}" if trial.summary else trial.signal,
            "Assets": _assets_line(trial.assets),
            "Sample": "holdout" if trial.sample == "holdout" else "in sample",
            "Trials": trials,
            **trial.context,
        }
        if trial.note:
            context["Note"] = trial.note
        versions = ", ".join(f"{name} {value}" for name, value in trial.versions.items() if value)
        options: dict[str, Any] = {
            "title": trial.signal,
            "subtitle": parameters or None,
            "context": context,
            "footer": [
                f"Trial {trial.id}",
                f"Data fingerprint {(trial.data_fingerprint or '')[:16]}",
                versions,
            ],
        }
        if self.name:
            options["context"] = {"Study": self.name, **context}
        return options


def _slug(name: str) -> str:
    """Turn a signal's name into the part of an identifier that names it."""
    slug = re.sub(r"[^A-Za-z0-9_.-]+", "-", name).strip("-._")
    return slug or "signal"


def _assets_line(assets: list[str], shown: int = 20) -> str:
    """Count the assets and name the first `shown` of them."""
    names = ", ".join(assets[:shown])
    more = len(assets) - shown
    return f"{len(assets)}: {names}" + (f", and {more} more" if more > 0 else "")


def _data_end(prices: pd.DataFrame) -> datetime | None:
    """One median bar after the last price, which is where `evaluate` ends a window by default."""
    if not isinstance(prices, pd.DataFrame) or len(prices) < 2:
        return None
    index = utc_index(prices.index, "prices").sort_values()
    return (index[-1] + index.to_series().diff().median()).to_pydatetime()


def _assets(result: Evaluation) -> list[str]:
    """The assets of the evaluation's price table, which the time-series table lists in order."""
    if result.time_series is None:
        return []
    return [str(asset) for asset in dict.fromkeys(result.time_series.assets["asset"])]


def _fingerprint(factor: pd.DataFrame | pd.Series, prices: pd.DataFrame) -> str:
    """Return a SHA-256 over the tables' values, indexes and column labels."""
    digest = hashlib.sha256()
    for table in (factor, prices):
        digest.update(pd.util.hash_pandas_object(table, index=True).to_numpy().tobytes())
        if isinstance(table, pd.DataFrame):
            digest.update(np.asarray(table.columns, dtype=str).tobytes())
    return digest.hexdigest()


def _version() -> str:
    from alphatonic import __version__

    return __version__


__all__ = [
    "BOARD_COLUMNS",
    "DESCENDING",
    "RECORD",
    "TABLES",
    "TEARSHEET",
    "HoldoutError",
    "Study",
    "Trial",
    "UnknownTrialError",
]
