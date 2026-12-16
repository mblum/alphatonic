"""Keep every evaluation of a research question as a trial, and count the trials.

A p-value means what it says only for a test chosen in advance. Evaluate twenty variants of an
idea and the best one looks significant by chance; so does the best of several horizons and tests
of one variant. A [`Study`][alphatonic.Study] keeps each evaluation it runs as a trial in one
directory, counts the trials of each family of signals, and adjusts every p-value for the
comparisons that the family's trials offer. A family can declare its primary test, one horizon and
one test, before its first trial. It also keeps a holdout period away from in-sample evaluations
and counts each look at it.

Each trial is a directory `<study>/<id>/`:

    record.json      what was evaluated, on which window and sample, and the flat metrics
    tables/          the tables, reloadable with `Evaluation.load`
    tearsheet.html   the tearsheet, only if the evaluation was asked to write it

`record.json` is written last, so a directory without one is an evaluation that did not finish,
and the study ignores it. A tearsheet can be as large as the compressed tables, so by default none
is stored: [`Study.render_tearsheet`][alphatonic.Study.render_tearsheet] and the server draw it
from the tables when it is asked for.

Each declaration is a file `<study>/declarations/<family>-<hash>.json`, named after the family and
a hash of its name. It appears whole or not at all, and is never replaced.
"""

from __future__ import annotations

import hashlib
import os
import re
from collections import Counter
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final, Literal, cast
from uuid import uuid4

import numpy as np
import pandas as pd
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    PositiveInt,
    ValidationError,
    model_validator,
)

from alphatonic.config import EvaluationConfig, _utc
from alphatonic.evaluation import Evaluation, evaluate
from alphatonic.export import STUDY_FORMAT_VERSION, jsonable
from alphatonic.inputs import utc_index
from alphatonic.persistence import METADATA
from alphatonic.progress import ProgressFactory, silent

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

DECLARATIONS: Final = "declarations"
"""Name of the directory holding the study's declarations, one file per family."""

DECLARATION_FORMAT_VERSION: Final = 1
"""Version of the declaration layout this module writes and reads."""

TESTS: Final = {
    "cs": "cross-sectional rank IC",
    "ts": "time-series rank IC",
    "ts_cosine": "time-series cosine IC",
}
"""The tests whose p-values the board adjusts, by the prefix of their p-value column (`cs_p`,
`ts_p`, `ts_cosine_p`), with what each tests. A family's primary test is one of these names."""

Test = Literal["cs", "ts", "ts_cosine"]
"""Name of one of the board's tests; see `TESTS`."""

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
    "comparisons",
    "primary",
    "primary_adjusted_p",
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
        "comparisons",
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
    "adjusted_p": "cs",
    "ts_adjusted_p": "ts",
    "ts_cosine_adjusted_p": "ts_cosine",
}
"""Board columns that adjust a p-value for its family's comparisons, by the test whose p-value
(`<test>_p`) they adjust."""

_MULTIPLE_TESTING: Final = (
    "trials",
    "comparisons",
    "primary",
    "primary_adjusted_p",
    "holdout_uses",
)
"""Board columns that count a trial's family and say how its p-values were adjusted."""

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


class Declaration(BaseModel):
    """A family's primary test: one horizon and one test, chosen before the family's first trial.

    [`Study.board`][alphatonic.Study.board] multiplies the p-value of this test at this horizon
    by the family's trial count alone, and every other p-value of a trial by the family's
    comparisons, never below the trial's adjusted primary p-value. Fields this version does not
    know are ignored when a declaration is read; a declaration of another `format_version` is
    unreadable.
    """

    model_config = ConfigDict(extra="ignore", frozen=True)

    format_version: Literal[1] = DECLARATION_FORMAT_VERSION
    """Version of the declaration layout."""

    family: str = Field(min_length=1)
    """The family whose trials the declaration covers."""

    horizon: PositiveInt
    """Horizon of the primary test, in bars. Every trial of the family evaluates it."""

    test: Test
    """The primary test: `cs`, `ts` or `ts_cosine`, the board's p-value columns `cs_p`, `ts_p` and
    `ts_cosine_p`."""

    declared_at: datetime
    """When the declaration was made, in UTC."""

    def describe(self) -> str:
        """Say what was declared, such as `cross-sectional rank IC at 5 bars`."""
        bars = "bar" if self.horizon == 1 else "bars"
        return f"{TESTS[self.test]} at {self.horizon} {bars}"


class Study:
    """Keep every evaluation of a research question as a trial in one directory.

    Run evaluations through [`evaluate`][alphatonic.Study.evaluate] instead of
    [`alphatonic.evaluate`][alphatonic.evaluate]: the study saves each result, refuses windows
    that cross the holdout boundary, and counts trials per family. Read the trials back with
    [`trials`][alphatonic.Study.trials] and compare them with [`board`][alphatonic.Study.board].
    To test one horizon and one test as chosen in advance, [`declare`][alphatonic.Study.declare]
    it before the family's first trial. Delete nothing from the directory: the trial count is what
    keeps the p-values honest.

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

    def declare(self, family: str, *, horizon: int, test: Test) -> Declaration:
        """Declare a family's primary test, one horizon and one test, before its first trial.

        A trial offers one p-value per horizon and test, and a researcher who reads them all
        and reports the best has made that many comparisons. [`board`][alphatonic.Study.board]
        therefore multiplies each p-value by the family's comparisons, its trials times the
        trial's horizons times the three tests. A declared test is chosen before any result is
        seen, so its p-value is multiplied by the trials alone; each other p-value of a trial is
        multiplied by the comparisons and never adjusted below the trial's adjusted primary
        p-value. Every later trial of the family must evaluate `horizon`.

        The declaration is saved in the study's directory and is never replaced. Declaring the
        same test again returns the saved declaration; declaring another one raises.

        Args:
            family: The family, as [`evaluate`][alphatonic.Study.evaluate] names it: the signal's
                name unless the trials give a `family`.
            horizon: Horizon of the primary test, in bars.
            test: The primary test: `cs` (cross-sectional rank IC), `ts` (time-series rank IC)
                or `ts_cosine` (time-series cosine IC), the tests of the board's columns `cs_p`,
                `ts_p` and `ts_cosine_p`.

        Returns:
            The declaration, as saved.

        Raises:
            ValueError: If `family` is empty, `horizon` is not a positive integer, `test` names
                no test, the family already has trials, the family declared another test, or
                its saved declaration cannot be read.

        Examples:
            ```python
            from alphatonic import Study

            study = Study("declared-study")
            declaration = study.declare("momentum", horizon=5, test="cs")
            print(declaration.describe())  # cross-sectional rank IC at 5 bars
            ```
        """
        declaration = Declaration(
            family=family, horizon=horizon, test=test, declared_at=datetime.now(UTC)
        )
        path = self.directory / DECLARATIONS / _declaration_name(family)
        try:
            saved = self._declaration(path)
        except ValueError as error:
            raise ValueError(
                f"{error}; it is never replaced, so family {family!r} cannot be declared again"
            ) from error
        if saved is not None:
            return _same(saved, declaration)
        count = sum(trial.family == family for trial in self.trials())
        if count:
            raise ValueError(
                f"family {family!r} already has {count} trial{'' if count == 1 else 's'}, so a "
                f"primary test declared now would not be chosen in advance; declare it for a new "
                f"family before that family's first trial"
            )
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_name(f"{path.name}.{uuid4().hex}.partial")
        partial.write_text(declaration.model_dump_json(indent=2) + "\n", encoding="utf-8")
        try:
            _publish(partial, path)
        except FileExistsError:  # Declared by another process since the check above.
            return _same(cast(Declaration, self._declaration(path)), declaration)
        finally:
            partial.unlink(missing_ok=True)
        return declaration

    def declarations(self) -> dict[str, Declaration]:
        """Return the declared primary test of each family that has one, by family.

        See `unreadable` for declarations that cannot be read; their families count as
        undeclared.
        """
        return self._read_declarations()[0]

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
                under different names a common family so that they are counted together. If the
                family has [declared][alphatonic.Study.declare] a primary test, `horizons` must
                include its horizon.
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
            ValueError: If an input, an option or a context key is invalid, or the family has
                declared a primary test at a horizon that `horizons` lacks.
        """
        if config is not None and options:
            raise TypeError("pass either a config or keyword options, not both")
        config = config or EvaluationConfig(**options)
        clashes = sorted(set(context or {}) & {"id", *BOARD_COLUMNS})
        if clashes:
            raise ValueError(f"context keys {clashes} are board columns; rename them")
        declared = self.declarations().get(family or signal)
        if declared is not None and declared.horizon not in config.horizons:
            raise ValueError(
                f"family {declared.family!r} declared its primary test as the "
                f"{declared.describe()}, so every trial of it evaluates a horizon of "
                f"{declared.horizon}; add {declared.horizon} to horizons "
                f"{list(config.horizons)}, or evaluate the signal under another family"
            )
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
            options = self._tearsheet(trial, count, None, declared)
            result.tearsheet(directory / TEARSHEET, **options)
        partial = directory / f"{RECORD}.partial"
        partial.write_text(trial.model_dump_json(indent=2) + "\n", encoding="utf-8")
        partial.replace(directory / RECORD)
        return trial

    def trials(self) -> list[Trial]:
        """Return every finished trial, newest first; see `unreadable` for records that fail."""
        return self._scan()[0]

    def unreadable(self) -> list[Path]:
        """Return the records and declarations that exist but cannot be read.

        A record can be truncated, or a file can be of a format this version does not read. A
        declaration that cannot be read, or whose file is not named after its family, leaves its
        family undeclared.
        """
        return self._scan()[1] + self._read_declarations()[1]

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
        trials now, the count [`board`][alphatonic.Study.board] adjusts the p-values for, with
        this trial's place in it ("5 of momentum; this one was number 2"), and the family's
        declared primary test, if it has one. The page that `evaluate(report=True)` writes cannot
        know later trials, so it gives the count when the trial ran instead ("2 of momentum when
        it ran, this one included"). Nothing is recomputed.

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
        declared = self.declarations().get(trial.family)
        options = self._tearsheet(trial, place, len(family), declared)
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

        Trials are counted per family, across all parameters and both samples (`trials`). Each
        trial offers a p-value for each of its horizons and each of the three tests (`cs_p`,
        `ts_p` and `ts_cosine_p`), so a family offers `comparisons`: its trials times the trial's
        horizons times 3. `adjusted_p`, `ts_adjusted_p` and `ts_cosine_adjusted_p` adjust the
        three p-values for them, at most 1:

        - In a family without a [declared][alphatonic.Study.declare] primary test, each p-value
          is multiplied by `comparisons`.
        - In a declared family, the primary test at the primary horizon is multiplied by
          `trials` alone; `primary` names it on the rows at that horizon, and
          `primary_adjusted_p` gives it at every horizon. Each other p-value of the trial is
          multiplied by `comparisons` and is never below `primary_adjusted_p`, so it can be
          small only when the primary test's is.

        A researcher who reads every adjusted p-value of a family and keeps those at or below a
        level α then wrongly keeps at least one with probability at most α, whatever the
        dependence between the p-values (Bonferroni's inequality). The count is a lower bound on
        the alternatives tried, because variants run outside the study, or abandoned before
        evaluation, are not in it.

        Args:
            horizon: Horizon of the statistics, in bars; default: the smallest horizon of any
                trial.
            sort: A column to sort by instead, such as `adjusted_p`: any column but
                `parameters`, including the context keys. Rows without a value come last.
            descending: Largest first; default: largest first for the ICs, z- and t-statistics,
                counts and `created_at`, smallest first for everything else.

        Returns:
            A table indexed by trial identifier with the columns in `BOARD_COLUMNS`, then one
            column per context key. Statistics a trial lacks at the horizon are `NaN`, and so
            are the adjusted p-values of a declared family's trial that lacks its primary
            p-value.

        Raises:
            ValueError: If `sort` names no sortable column. The message lists them.
        """
        return self._board(self.trials(), horizon, sort, descending, self.declarations())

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
        `json.dumps(..., allow_nan=False)` succeeds. `families` gives each family's count of
        trials and of holdout evaluations, and its declared primary test or `None`; a family that
        has declared one has an entry before its first trial. The results reference describes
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
        declarations, undeclared = self._read_declarations()
        horizons = sorted({h for trial in trials for h in trial.horizons})
        if horizon is None:
            horizon = horizons[0] if horizons else None
        sort = sort or "created_at"
        descending = sort in DESCENDING if descending is None else descending
        board = self._board(trials, horizon, sort, descending, declarations)
        records = {trial.id: trial for trial in trials}
        families: dict[str, dict[str, Any]] = {}
        # A declared family is listed before its first trial, after the families with trials.
        for name in [*(trial.family for trial in trials), *sorted(declarations)]:
            declared = declarations.get(name)
            families.setdefault(
                name,
                {
                    "trials": 0,
                    "holdout_uses": 0,
                    "primary": None
                    if declared is None
                    else declared.model_dump(include={"horizon", "test", "declared_at"}),
                },
            )
        for trial in trials:
            families[trial.family]["trials"] += 1
            families[trial.family]["holdout_uses"] += trial.sample == "holdout"
        keys = _context_keys(trials)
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
                    **{column: row[column] for column in _MULTIPLE_TESTING},
                    "context": trial.context,
                    "files": {
                        "record": f"{trial.id}/{RECORD}",
                        "tearsheet": f"{trial.id}/{TEARSHEET}" if tearsheet else None,
                    },
                }
            )
        document = {
            "format": "alphatonic.study",
            "format_version": STUDY_FORMAT_VERSION,
            "name": self.name,
            "holdout_start": self.holdout_start,
            "horizon": horizon,
            "horizons": horizons,
            "sort": sort,
            "descending": descending,
            "context_keys": keys,
            "families": families,
            "trials": rows,
            "unreadable": [
                path.relative_to(self.directory).as_posix() for path in unreadable + undeclared
            ],
        }
        return cast(dict[str, Any], jsonable(document))

    @staticmethod
    def _board(
        trials: list[Trial],
        horizon: int | None,
        sort: str | None,
        descending: bool | None,
        declarations: Mapping[str, Declaration],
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
                    # The caller's context comes first, so that a key named like a board column,
                    # which only records older than the column can have, never replaces it.
                    **trial.context,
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
                    **_adjusted(
                        trial,
                        statistics,
                        horizon,
                        counts[trial.family],
                        declarations.get(trial.family),
                    ),
                    "holdout_uses": holdout[trial.family],
                    "note": trial.note,
                }
            )
        keys = _context_keys(trials)
        board = pd.DataFrame(rows, columns=["id", *BOARD_COLUMNS, *keys]).set_index("id")
        numbers = [*_STATISTICS, *_ADJUSTED, "primary_adjusted_p"]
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

    def _read_declarations(self) -> tuple[dict[str, Declaration], list[Path]]:
        """The declarations by family, and the files in their directory that cannot be read."""
        found: dict[str, Declaration] = {}
        unreadable: list[Path] = []
        for path in sorted((self.directory / DECLARATIONS).glob("*.json")):
            try:
                declaration = self._declaration(path)
            except ValueError:
                unreadable.append(path)
            else:
                if declaration is not None:
                    found[declaration.family] = declaration
        return found, unreadable

    @staticmethod
    def _declaration(path: Path) -> Declaration | None:
        """Read the declaration in `path`, or `None` if there is no file.

        Raises:
            ValueError: If the file cannot be read, or is not named after the family it
                declares, which a file copied or written by hand can be.
        """
        try:
            declaration = Declaration.model_validate_json(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return None
        # Invalid text, JSON or fields, or another format_version.
        except (OSError, ValueError) as error:
            raise ValueError(f"the declaration {path} cannot be read: {error}") from error
        if path.name != _declaration_name(declaration.family):
            raise ValueError(
                f"the declaration {path} declares family {declaration.family!r}, whose "
                f"declaration would be named {_declaration_name(declaration.family)}"
            )
        return declaration

    def _tearsheet(
        self, trial: Trial, place: int, total: int | None, declared: Declaration | None
    ) -> dict[str, Any]:
        """Options of a trial's tearsheet.

        `place` is the trial's place in its family, of `total` trials now (`None`: unknown), and
        `declared` the family's declaration.
        """
        if total is None:
            trials = f"{place} of {trial.family} when it ran, this one included"
        elif total == place:
            trials = f"{total} of {trial.family}, this one included"
        else:
            trials = f"{total} of {trial.family}; this one was number {place}"
        if declared is not None:
            trials += f"; primary test declared in advance: {declared.describe()}"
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


def _adjusted(
    trial: Trial,
    statistics: dict[str, float],
    horizon: int,
    trials: int,
    declared: Declaration | None,
) -> dict[str, Any]:
    """The board's multiple-testing columns of one trial at `horizon`.

    `trials` is the count of the trial's family and `declared` its declaration. Each p-value is
    multiplied by the family's comparisons, except the declared primary test at its horizon,
    which is multiplied by `trials`; the others of a declared family's trial are never below the
    adjusted primary p-value. Every result is at most 1, and `NaN` where a p-value it needs is.
    """
    comparisons = trials * len(trial.horizons) * len(TESTS)
    primary = None
    gate = np.nan
    if declared is not None:
        name = _STATISTICS[f"{declared.test}_p"].format(horizon=declared.horizon)
        gate = float(np.minimum(1.0, trial.metrics.get(name, np.nan) * trials))
        primary = declared.test if declared.horizon == horizon else None
    columns: dict[str, Any] = {}
    for column, test in _ADJUSTED.items():
        p = statistics[f"{test}_p"]
        if test == primary:
            columns[column] = float(np.minimum(1.0, p * trials))
        elif declared is not None:
            # The trial's budget goes to its primary test first, and to the others only once
            # that test is rejected: the gate keeps the family's error rate at the level.
            columns[column] = float(np.maximum(gate, np.minimum(1.0, p * comparisons)))
        else:
            columns[column] = float(np.minimum(1.0, p * comparisons))
    return {
        **columns,
        "trials": trials,
        "comparisons": comparisons,
        "primary": primary,
        "primary_adjusted_p": gate,
    }


def _context_keys(trials: list[Trial]) -> list[str]:
    """The context keys of the trials in order of appearance, but for those named like a column.

    A record written before a board column was added can have a context key of its name.
    """
    keys = dict.fromkeys(key for trial in trials for key in trial.context)
    return [key for key in keys if key not in {"id", *BOARD_COLUMNS}]


def _declaration_name(family: str) -> str:
    """The name of a family's declaration file: its name made safe, and a hash of the name.

    The hash tells apart names that differ only in characters a file name cannot hold, or in
    case, which some file systems ignore.
    """
    slug = re.sub(r"[^A-Za-z0-9_.-]+", "-", family)[:48].strip("-._") or "family"
    return f"{slug}-{hashlib.sha256(family.encode('utf-8')).hexdigest()[:16]}.json"


def _same(saved: Declaration, asked: Declaration) -> Declaration:
    """Return the saved declaration if it declares what was asked; otherwise raise."""
    if (saved.horizon, saved.test) == (asked.horizon, asked.test):
        return saved
    raise ValueError(
        f"family {saved.family!r} already declared its primary test as the "
        f"{saved.describe()} on {saved.declared_at:%Y-%m-%d %H:%M} UTC; a declaration is never "
        f"replaced, so declare the {asked.describe()} for a new family"
    )


def _publish(partial: Path, path: Path) -> None:
    """Give the file `partial` the name `path`, unless a file has that name.

    A hard link makes the file appear whole, and fails if the name is taken, on every platform.
    On a file system without hard links, the name is checked first, which a declaration made at
    the same moment by another process could slip past.

    Raises:
        FileExistsError: If a file is called `path`.
    """
    try:
        os.link(partial, path)
    except FileExistsError:
        raise
    except OSError:  # The file system has no hard links.
        if path.exists():
            raise FileExistsError(path) from None
        partial.replace(path)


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
    "DECLARATIONS",
    "DESCENDING",
    "RECORD",
    "TABLES",
    "TEARSHEET",
    "TESTS",
    "Declaration",
    "HoldoutError",
    "Study",
    "Test",
    "Trial",
    "UnknownTrialError",
]
