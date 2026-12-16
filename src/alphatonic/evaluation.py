"""The evaluation entry point and its result object."""

from __future__ import annotations

from collections.abc import Hashable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd

from alphatonic.config import EvaluationConfig, ReportOptions
from alphatonic.cross_section import cross_sectional_ic
from alphatonic.diagnostics import (
    bar_contributions,
    calendar,
    concentration,
    data_quality,
    group_table,
    regime_table,
)
from alphatonic.export import FORMAT_VERSION, columns, jsonable
from alphatonic.inputs import Panel, clean_groups, clean_regimes, prepare
from alphatonic.progress import ProgressFactory, silent
from alphatonic.returns import bar_volatility, forward_returns, scale_by_volatility
from alphatonic.signal_persistence import PersistenceEvaluation, evaluate_persistence
from alphatonic.time_series import TimeSeriesEvaluation, evaluate_time_series

DIAGNOSTICS = ("concentration", "calendar", "groups", "regimes", "data_quality")
"""Names of the diagnostic tables of an [`Evaluation`][alphatonic.Evaluation]."""


@dataclass
class Evaluation:
    """The result of [`evaluate`][alphatonic.evaluate]: tables, not conclusions.

    Statistics that cannot be computed are `NaN`, never zero, and every row records why in its
    `status`. The results reference documents each column.
    """

    config: EvaluationConfig
    """The options the evaluation ran with."""

    start: pd.Timestamp
    """Inclusive start of the evaluation window (UTC)."""

    end: pd.Timestamp
    """Exclusive end of the evaluation window (UTC)."""

    bar: pd.Timedelta | None
    """Spacing of the bar grid if perfectly regular, otherwise `None`."""

    periods: pd.DataFrame
    """Cross-sectional IC per timestamp and horizon, with counts, coverage and a status."""

    summary: pd.DataFrame
    """Cross-sectional summary per horizon and method: mean, HAC inference, ICIR, counts."""

    quantiles: pd.DataFrame
    """Cross-sectional mean forward return per score bucket, timestamp and horizon."""

    time_series: TimeSeriesEvaluation | None = None
    """Time-series results. `None` only for older saved or manually constructed evaluations."""

    forward_returns: dict[int, pd.DataFrame] = field(default_factory=dict, repr=False)
    """The labels by horizon, as returns. Empty after [`load`][alphatonic.Evaluation.load]."""

    volatility: pd.DataFrame | None = field(default=None, repr=False)
    """The ex-ante volatility of a one-bar return on the evaluation grid, when a target is
    `vol_scaled`: that target is `forward_returns[h] / (volatility * sqrt(h))`. `None` otherwise
    and after [`load`][alphatonic.Evaluation.load]."""

    persistence: PersistenceEvaluation | None = None
    """Signal persistence tables; absent in evaluations saved before format 3."""

    concentration: pd.DataFrame | None = None
    """How much of each horizon's mean rank IC comes from the top 1% of bars and from the best
    UTC month, cross-sectional and time-series. `None` in evaluations saved before format 6."""

    calendar: pd.DataFrame | None = None
    """Mean cross-sectional rank IC by UTC hour of day (for bars shorter than a day) and by UTC
    weekday, with counts and a standard error. `None` in evaluations saved before format 6."""

    groups: pd.DataFrame | None = None
    """Cross-sectional IC within each group of assets, summarised per horizon and method. `None`
    unless `evaluate` was given `groups`."""

    regimes: pd.DataFrame | None = None
    """Mean cross-sectional rank IC within each regime, with counts and a standard error. `None`
    unless `evaluate` was given `regimes`."""

    data_quality: pd.DataFrame | None = None
    """Per asset: priced, missing and stale bars, the longest unchanged run and the longest gap.
    `None` in evaluations saved before format 6."""

    def __repr__(self) -> str:
        """Describe the evaluation without printing its tables."""
        horizons = ", ".join(map(str, self.config.horizons))
        return (
            f"Evaluation(horizons=[{horizons}], "
            f"window=[{self.start:%Y-%m-%d %H:%M}, {self.end:%Y-%m-%d %H:%M}), "
            f"time_series={'yes' if self.time_series is not None else 'no'})"
        )

    def ic(self, method: str = "spearman") -> pd.DataFrame:
        """Return the cross-sectional IC as a table of timestamps by horizon.

        Args:
            method: `spearman` (rank IC) or `pearson`.

        Returns:
            One column per horizon (in bars) and one row per timestamp; `NaN` where the IC is
            undefined.
        """
        if method not in ("spearman", "pearson"):
            raise ValueError(f"method must be 'spearman' or 'pearson', not {method!r}")
        table = self.periods.pivot(index="timestamp", columns="horizon", values=method)
        return table.reindex(columns=list(self.config.horizons))

    def monthly_ic(self) -> pd.DataFrame:
        """Return the mean and count of cross-sectional IC in each UTC calendar month."""
        return (
            self.periods.set_index("timestamp")
            .groupby(["horizon", pd.Grouper(freq="MS")])[["spearman", "pearson"]]
            .agg(["mean", "count"])
        )

    def metrics(self) -> dict[str, float]:
        """Flatten the summaries into finite scalars, named `<cs|ts>.h<horizon>.<method>.<stat>`.

        Persistence summaries use `persistence.<scope>.lag<lag>[.q<quantile>].<metric>.<stat>`.
        Undefined statistics are omitted. The flat form suits parameter sweeps and experiment
        trackers. Both analyses contribute their available statistics.
        """
        values: dict[str, float] = {}
        for row in self.summary.to_dict(orient="records"):
            prefix = f"cs.h{row['horizon']}.{row['method']}"
            for name, value in row.items():
                if name not in {"horizon", "method"} and np.isfinite(value):
                    values[f"{prefix}.{name}"] = float(value)
        if self.time_series is not None:
            for row in self.time_series.summary.to_dict("records"):
                prefix = f"ts.h{row['horizon']}.{row['method']}"
                for name, value in row.items():
                    if (
                        name != "horizon"
                        and isinstance(value, int | float | np.integer | np.floating)
                        and not isinstance(value, bool)
                        and np.isfinite(value)
                    ):
                        values[f"{prefix}.{name}"] = float(value)
        if self.persistence is not None:
            for row in self.persistence.summary.to_dict("records"):
                prefix = f"persistence.{row['scope']}.lag{row['lag']}"
                if row["quantile"]:
                    prefix += f".q{row['quantile']}"
                for stat in ("mean", "n_valid", "n_total"):
                    value = row[stat]
                    if np.isfinite(value):
                        values[f"{prefix}.{row['metric']}.{stat}"] = float(value)
        return values

    def to_dict(self) -> dict[str, Any]:
        """Return the result as plain JSON values: the configuration, the window and every table.

        `json.dumps(result.to_dict(), allow_nan=False)` succeeds: missing values are `None`.
        Timestamps are ISO 8601 strings in UTC, durations are seconds, and each table is an
        object of equally long columns, named and ordered as in the table. Nothing is
        recomputed, so the document holds what the tearsheet draws. Forward returns and
        volatilities are left out, as by [`save`][alphatonic.Evaluation.save]. The results
        reference describes the layout.

        Returns:
            A dictionary with `format` (`"alphatonic.evaluation"`), `format_version`,
            `alphatonic_version`, `config`, `start`, `end`, `bar_seconds`, `metrics`, and the
            tables under `cross_section`, `time_series` and `persistence` (the last two `None`
            when the evaluation lacks them), and `diagnostics`, which holds the tables
            `concentration`, `calendar`, `groups`, `regimes` and `data_quality`, each `None`
            when the evaluation lacks it.
        """
        from alphatonic import __version__

        def tables(names: dict[str, pd.DataFrame] | None) -> dict[str, Any] | None:
            return None if names is None else {name: columns(t) for name, t in names.items()}

        return {
            "format": "alphatonic.evaluation",
            "format_version": FORMAT_VERSION,
            "alphatonic_version": __version__,
            "config": self.config.model_dump(mode="json"),
            "start": jsonable(self.start),
            "end": jsonable(self.end),
            "bar_seconds": jsonable(self.bar),
            "metrics": self.metrics(),
            "cross_section": tables(
                {"summary": self.summary, "periods": self.periods, "quantiles": self.quantiles}
            ),
            "time_series": tables(None if self.time_series is None else self.time_series.tables()),
            "persistence": tables(None if self.persistence is None else self.persistence.tables()),
            "diagnostics": {
                name: None if table is None else columns(table)
                for name, table in self.diagnostics().items()
            },
        }

    def diagnostics(self) -> dict[str, pd.DataFrame | None]:
        """Return the diagnostic tables by name, `None` for those the evaluation lacks.

        The names are `concentration`, `calendar`, `groups`, `regimes` and `data_quality`.
        """
        return {name: getattr(self, name) for name in DIAGNOSTICS}

    def save(self, directory: str | Path) -> Path:
        """Write the tables as gzip-compressed CSV files and the configuration as JSON.

        Each table is a `.csv.gz` file that `pandas.read_csv` reads as it is. Forward returns are
        not saved; they follow from the prices and the configuration. Existing files of the same
        tables are replaced, including the plain `.csv` files that earlier versions wrote.

        Returns:
            The directory.
        """
        from alphatonic.persistence import save

        return save(self, Path(directory))

    @classmethod
    def load(cls, directory: str | Path, config: EvaluationConfig | None = None) -> Evaluation:
        """Read an evaluation written by [`save`][alphatonic.Evaluation.save].

        Args:
            directory: The directory `save` wrote.
            config: The configuration to attach if the directory has no `evaluation.json`, for
                example one written by another tool.

        Raises:
            FileNotFoundError: If the tables are missing.
            ValueError: If there is no configuration to attach.
        """
        from alphatonic.persistence import load

        return load(Path(directory), config)

    def render_tearsheet(
        self,
        *,
        options: ReportOptions | None = None,
        title: str = "Factor tearsheet",
        eyebrow: str | None = None,
        subtitle: str | None = None,
        context: dict[str, str] | None = None,
        footer: list[str] | None = None,
    ) -> str:
        """Render the tearsheet as a standalone HTML document.

        Args:
            options: Display options of the cross-sectional charts.
            title: Page heading.
            eyebrow: Small label above the heading, such as a project's name; default: none.
            subtitle: A line under the heading, such as the factor's name.
            context: Extra labelled facts shown under the heading, such as the universe.
            footer: Extra lines in the page footer.

        Returns:
            The HTML. The JavaScript that draws the charts is embedded, so the page works offline.
        """
        from alphatonic.report import render_tearsheet

        return render_tearsheet(
            self,
            options=options,
            title=title,
            eyebrow=eyebrow,
            subtitle=subtitle,
            context=context,
            footer=footer,
        )

    def tearsheet(self, path: str | Path, **options: Any) -> Path:
        """Write the tearsheet to `path` and return it.

        Accepts the keyword arguments of `render_tearsheet`. A directory writes
        `tearsheet.html` inside it.
        """
        target = Path(path)
        if target.is_dir():
            target = target / "tearsheet.html"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(self.render_tearsheet(**options), encoding="utf-8")
        return target


def evaluate(
    factor: pd.DataFrame | pd.Series,
    prices: pd.DataFrame,
    config: EvaluationConfig | None = None,
    *,
    groups: Mapping[Hashable, Any] | pd.Series | pd.DataFrame | None = None,
    regimes: pd.Series | None = None,
    progress: ProgressFactory = silent,
    **options: Any,
) -> Evaluation:
    """Evaluate cross-sectional and time-series prediction of forward returns.

    Rows of `prices` are the bars of the evaluation: horizons and delays count rows, so a daily
    table of trading days, an hourly 24/7 grid and a table of rebalance dates all work, and a
    missing price is `NaN`. A score at a timestamp must be computable from information available
    at that timestamp's price; the label is the return from `delay` bars later over `horizon`
    bars. By default the cross-sectional IC correlates scores with that return, and the
    time-series IC with the return divided by the asset's ex-ante volatility over the horizon;
    `target` and `time_series.target` choose. Timestamps are read as UTC when they are naive.

    Options come either as an [`EvaluationConfig`][alphatonic.EvaluationConfig] or as keyword
    arguments with the names of its fields, not both.

    Besides the cross-sectional, time-series and persistence tables, the result has descriptive
    diagnostics: how concentrated the mean IC is in a few bars and in one month, the rank IC by
    UTC hour and weekday, and the quality of each asset's prices. `groups` and `regimes` add the
    IC within groups of assets and within periods you label. None of them changes the other
    tables.

    Args:
        factor: Scores, larger meaning a higher expected return. A DataFrame with one row per
            timestamp and one column per asset, or a Series indexed by `(timestamp, asset)`.
            `NaN` (and infinity) mean no score.
        prices: Prices with one row per bar and one column per asset.
        config: The evaluation options.
        groups: Groups of assets, such as sectors or liquidity buckets, for the IC within each
            group ([`Evaluation.groups`][alphatonic.Evaluation.groups]). A mapping or Series from
            asset to label gives each asset one group; a DataFrame of labels with one row per bar
            and one column per asset gives the group known at each bar, and needs a row for
            every bar of the window. A missing label (`None` or `NaN`), or an asset the labels
            leave out, puts the asset in no group at that bar; it still counts in the main IC.
            Labels are compared as text.
        regimes: A label per timestamp, such as a volatility regime you computed from data
            available at that timestamp, for the mean IC within each regime
            ([`Evaluation.regimes`][alphatonic.Evaluation.regimes]). A Series indexed by
            timestamp with a row for every bar of the window; a missing label leaves the
            timestamp out of every regime. Labels are compared as text.
        progress: A progress display; see `alphatonic.progress`. Silent by default.
        **options: Fields of `EvaluationConfig`, such as `horizons=[1, 5, 21]`.

    Returns:
        The [`Evaluation`][alphatonic.Evaluation] tables.

    Raises:
        TypeError: If an input has the wrong type or index.
        ValueError: If an input is malformed, `groups` or `regimes` leave out a bar of the window
            or name no priced asset, or the options are invalid.

    Examples:
        ```python
        from alphatonic import evaluate
        from alphatonic.demo import synthetic_market

        factor, prices = synthetic_market(n_assets=20, n_bars=300, seed=1)
        result = evaluate(factor, prices, horizons=[1, 5], time_series={"bootstrap_samples": 0})
        horizons = result.summary.loc[result.summary.method == "spearman", "horizon"].tolist()
        print(horizons)  # [1, 5]
        ```

        Groups of assets and regimes of time add the IC within each:

        ```python
        sectors = {asset: "even" if i % 2 == 0 else "odd" for i, asset in enumerate(prices)}
        moves = (prices / prices.shift() - 1).abs().mean(axis=1)  # known at each bar
        regime = (moves > moves.expanding().median()).map({True: "volatile", False: "calm"})
        result = evaluate(factor, prices, horizons=[5], groups=sectors, regimes=regime)
        print(result.groups.group.unique().tolist())  # ['even', 'odd']
        print(result.regimes.regime.tolist())  # ['calm', 'volatile']
        ```
    """
    if config is not None and options:
        raise TypeError("pass either a config or keyword options, not both")
    config = config or EvaluationConfig(**options)
    panel = prepare(factor, prices, config)
    grid = cast(pd.DatetimeIndex, panel.factor.index)  # prepare validates the timestamp index.
    group_labels = None if groups is None else clean_groups(groups, grid, panel.prices.columns)
    regime_labels = None if regimes is None else clean_regimes(regimes, grid)
    labels = {
        horizon: forward_returns(panel.prices, horizon, config.delay) for horizon in config.horizons
    }
    volatility, targets = _targets(labels, panel, config)
    periods, summary, quantiles = cross_sectional_ic(
        panel.factor, targets["cross_sectional"], panel.prices, config, progress
    )
    time_series = evaluate_time_series(
        panel.factor,
        targets["time_series"],
        config,
        grid,
        panel.start,
        panel.end,
        progress,
    )
    steps = grid.to_series().diff().dropna()
    intraday = bool(len(steps)) and steps.median() < pd.Timedelta(1, "D")
    return Evaluation(
        config=config,
        start=panel.start,
        end=panel.end,
        bar=panel.bar,
        periods=periods,
        summary=summary,
        quantiles=quantiles,
        time_series=time_series,
        forward_returns=labels,
        volatility=volatility,
        persistence=evaluate_persistence(panel.factor, panel.prices, config),
        concentration=concentration(
            periods,
            config.horizons,
            bar_contributions(time_series, panel.factor, targets["time_series"], config, panel.end),
        ),
        calendar=calendar(periods, summary, config.horizons, hours=intraday),
        groups=None
        if group_labels is None
        else group_table(
            panel.factor, targets["cross_sectional"], panel.prices, group_labels, config
        ),
        regimes=None
        if regime_labels is None
        else regime_table(periods, summary, config.horizons, regime_labels),
        data_quality=data_quality(panel.prices),
    )


def _targets(
    labels: dict[int, pd.DataFrame], panel: Panel, config: EvaluationConfig
) -> tuple[pd.DataFrame | None, dict[str, dict[int, pd.DataFrame]]]:
    """Return the volatility estimate, if needed, and the targets of both analyses."""
    kinds = {
        "cross_sectional": config.target,
        "time_series": config.time_series.target,
    }
    if "vol_scaled" not in kinds.values():
        return None, dict.fromkeys(kinds, labels)
    volatility = bar_volatility(panel.history, config.vol_span, config.vol_min_bars).reindex(
        panel.prices.index
    )
    scaled = {h: scale_by_volatility(label, volatility, h) for h, label in labels.items()}
    return volatility, {
        analysis: scaled if kind == "vol_scaled" else labels for analysis, kind in kinds.items()
    }
