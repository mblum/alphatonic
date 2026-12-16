# Changelog

All notable changes are listed here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project aims to follow
[Semantic Versioning](https://semver.org/) once it reaches 1.0.

## [Unreleased]

### Changed

- **Adjusted p-values are larger unless a primary test was declared.** `adjusted_p`,
  `ts_adjusted_p` and `ts_cosine_adjusted_p` (on the board, in `Study.to_dict()` and
  `/study.json`, in the list of trials and in `alphatonic list`) now count every horizon and test a
  trial offers, not only the family's trials: each p-value is multiplied by `comparisons`, the
  family's trials times the trial's horizons times 3, at most 1. A family of 10 trials evaluated at
  three horizons multiplies by 90 where it multiplied by 10. The old count was right only for a
  researcher who had fixed one horizon and one test in advance; reading every cell and keeping the
  best makes more comparisons than it counted. To keep the smaller multiplier for the horizon and
  test you choose before a family's first trial, declare them with `Study.declare`. The study
  document of `Study.to_dict()` and `/study.json` is now format version 2.
- The list of trials heads the adjusted p-values "Adjusted p" instead of "p × trials", its first
  tile is the lowest adjusted p-value, and the overview shows the comparisons beside the trials.
- `Study.unreadable` also lists declarations that cannot be read; their families count as
  undeclared.

### Added

- `Study.declare(family, horizon=..., test=...)` declares a family's primary test, one horizon and
  one of `cs`, `ts` or `ts_cosine`, before the family's first trial. Its p-value is multiplied by
  the family's trials alone. Every other p-value of a trial is multiplied by the comparisons and is
  never below the trial's adjusted primary p-value, so the best of the other horizons and tests
  cannot stand in for a primary test that failed. A declaration is saved in the study's
  `declarations/` directory and never replaced, and `Study.evaluate` refuses a trial of a declared
  family that lacks its horizon. `Study.declarations()` returns them as `Declaration` records.
- The board's columns `comparisons`, `primary` (the declared test, on rows at its horizon) and
  `primary_adjusted_p`, also in `Study.to_dict()`, whose `families` give each family's declared
  primary test. The list of trials tags a row at its family's declared horizon with its primary
  test and shows the comparisons and the primary p-value; each row's details, the "Trials" line of
  tearsheets and `alphatonic list` name the primary test.

## [0.4.0] - 2026-11-30

### Changed

- The volatility estimate behind `vol_scaled` targets (the default time-series target) is now
  missing when recent prices do not support it, so those targets are missing instead of inflated.
  It used to need 20 one-bar returns at any time in the past. Now the returns that moved must carry
  the weight of the latest `vol_min_bars` bars: the estimate pauses about 21 bars into a gap or a
  run of unchanged prices, and comes back after up to 20 new returns. Before, the first bars after
  a long gap could be divided by a volatility near zero, and a stale price made the divisor shrink
  without limit. Results change only for assets with gaps or unchanged prices. An asset priced on
  fewer than about half of the rows, or unchanged in more than about half of its bars, now needs a
  longer `vol_span` or a lower `vol_min_bars` to have vol-scaled targets.
- An extreme one-bar return no longer inflates the volatility estimate of `vol_scaled` targets for
  a hundred bars and more. Each return enters the estimate limited to five times the estimate of
  the bar before, so a jump or a bad tick of 30 standard deviations raises it by about a third
  instead of fivefold, and the targets after it are no longer shrunk. Vol-scaled results change
  slightly for any asset with a return beyond five standard deviations; with heavy-tailed returns
  the estimate is a few per cent lower on average.
- The list of trials gives each IC's 95% interval as text in a column of its own beside the
  estimate, for example `[0.011, 0.052]`, in the cross-sectional, time-series and cosine views,
  instead of a dot-and-bar chart; an undefined interval is a dash.
- The list of trials that `alphatonic serve` shows stays readable with a hundred trials and more.
  A row takes one line: the signal with its note, cut to the column. The arrow beside the signal
  opens the row with every parameter (those that differ between the signal's trials in bold), the
  note, the data and the links to the tearsheet and the record, which replaces the `Files` column.
  The headings stay in view while the rows scroll, as long as the table fits the window.
- The list opens on an overview instead of every column: each analysis's estimate with its
  `p × trials`, and the family's trial count. Buttons switch to the cross-sectional, time-series or
  cosine columns, or to all of them, and replace the checkboxes. A link without `show` now gives the
  overview, and `?show=cs,ts,cosine,testing` every column.
- Trials that were not evaluated at the chosen horizon are counted above the list and left out,
  instead of each taking a row of dashes; `?rows=all` lists them. With more than six horizons the
  horizon is chosen from a menu that gives the number of trials at each.
- The summary tiles name the signal behind a figure and keep its parameters in the tooltip, so a
  trial with many parameters no longer stretches the tiles.
- The quantile returns charts of the tearsheet draw one panel per horizon, each with its own y
  scale, instead of every horizon on one scale. With horizons far apart (1 bar and 480 bars, say)
  the longest one flattened the others into a line along zero.

### Fixed

- A tearsheet drawn by `Study.render_tearsheet` or the server shows its family's count of trials
  now, the count the list of trials multiplies p-values by, and the trial's place in it ("5 of
  momentum; this one was number 2"). It used to show the count when the trial ran, which
  disagreed with the list once later trials existed. A tearsheet written by
  `evaluate(report=True)` still gives the count when the trial ran, and now says so.

### Removed

- The data columns of the list of trials (window, bar length, assets, `context` and creation time)
  and the `data` value of `show`, which is now ignored. A row's details give the same data.

### Added

- A search field on the list of trials (`?q=`) keeps the trials whose signal, parameters, note,
  context or identifier contain every word.
- A menu on the list of trials (`?bar=`, such as `?bar=1h`) keeps the trials whose bars have one
  length, when the study holds more than one. A horizon counts bars, so 24 of them are a day of
  hourly bars and a month of daily ones.
- A trial's row says its bar length when the trials listed have different ones, and marks a
  holdout trial with a badge beside its name.
- `bar_volatility` takes `clip`, the limit of a return in multiples of the estimate before it;
  `clip=None` uses every return as it is.

## [0.3.1] - 2026-11-02

### Changed

- Clarify the signal scores and prices accepted by alphatonic, explain the scope of signal
  evaluation and compare alternative libraries on the documentation homepage. The package
  description also describes the purpose of the library more plainly.
- Expand and reorganise the explanations around distinct topics, including targets, uncertainty,
  research validity and software architecture, with linked research and explicit limits of the
  current calibration evidence. The former explanation overview and scope pages are removed;
  signal evaluation's scope and library comparisons are now on the homepage.
- Combine signal persistence guidance with evaluation configuration, reducing the how-to guides
  from eight to seven while keeping the former persistence URL working. The documentation site and
  two navigation labels have also been shortened.

## [0.3.0] - 2026-11-01

### Fixed

- Preserve nanosecond timestamps in JSON tables so distinct fine-grained bars remain distinct,
  and export NumPy durations in seconds, including missing durations.
- Refuse a colliding study trial identifier before writing any files, preserving earlier trials.
- Remove stale time-series tables when replacing a saved evaluation without that analysis.
- Stop raising NumPy's "generic unit for NumPy timedelta" `DeprecationWarning` with pandas 2 and
  NumPy 2.5 when reading durations such as `rolling_window`, `rolling_step` and a saved bar length.
  Under `-W error` this made option validation and loading a saved evaluation fail.

### Added

- The study board identifies business-day bars from saved trial timestamps when the weekday grid is complete.

- The Data column group on the study board includes the trial creation date, and the
  multiple-testing columns and control appear last.

- Report pages link to the project on GitHub, its documentation and its licence in the footer.

- The list of trials that `alphatonic serve` shows is easier to read at a glance. Four tiles lead
  it: the lowest `p × trials`, the highest rank IC with its `p × trials`, the family with the most
  trials, and the looks at the holdout. Each row draws the cross-sectional rank IC as a dot with its
  95% interval on one axis shared by every row. Sorted by a statistic, the rows are numbered from
  its best value, and equal values share a rank.
- `Study.to_dict()` and `/study.json` give each trial the 95% interval of its cross-sectional rank
  IC as `cs_ci_lower` and `cs_ci_upper`, null where the trial has no inference at the horizon.

- The list of trials draws the time-series rank IC and the time-series cosine IC as a dot with its
  95% bootstrap interval, each on an axis of its own, as it does for the cross-sectional rank IC.
  The time-series columns are no longer set in a lighter colour.
- Checkboxes above the list of trials show or hide the column groups, and the `show` query parameter
  does the same in a link (`/?show=ts`, `/?show=cs,testing`). The sorted column stays visible, and
  hiding the multiple-testing columns is noted on the page.
- `Study.to_dict()` and `/study.json` give each trial the 95% bootstrap intervals of its
  time-series rank IC and cosine IC as `ts_ci_lower`, `ts_ci_upper`, `ts_cosine_ci_lower` and
  `ts_cosine_ci_upper`, null where the bootstrap was off.

- The time-series rank, linear and cosine ICs have a t-statistic and a p-value, for each asset and
  for the mean over assets: the time-series `assets` and `summary` tables gain `hac_t` and
  `hac_p_value`, with the standard error `hac_se` and its degrees of freedom `hac_dof`. The standard
  error allows for overlapping labels, persistent scores and assets that move together, and the
  tests run when the bootstrap is off. For the cosine, the test asks whether the score, held as a
  position, earns anything. The methodology page explains the test and the simulations that check
  it.
- The list of trials shows a t-statistic and a p-value beside the time-series rank IC and beside the
  cosine IC. `Study.board()`, `Study.to_dict()` and `/study.json` carry them as `ts_t`, `ts_p`,
  `ts_cosine_t` and `ts_cosine_p`, and `alphatonic list` prints `ts_t`. A column headed by a single
  letter names its statistic in full in a tooltip, and in the line that explains a ranking by it.
- The list of trials shows `p × trials` beside the p-values of the time-series rank IC and the
  cosine IC, as it does for the cross-sectional rank IC. `Study.board()`, `Study.to_dict()` and
  `/study.json` carry them as `ts_adjusted_p` and `ts_cosine_adjusted_p`: `ts_p` and `ts_cosine_p`
  times the family's trial count, at most 1.

### Changed

- The selected section in the tearsheet header now matches the height and rounded corners of the download button.
- The tearsheet no longer ends with a "Methods and interpretation" section, and the list of trials
  no longer has an "About these columns" panel. Their links now lead to the matching pages of the
  documentation.
- On the list of trials the horizon is chosen with buttons instead of a menu, and the time-series
  and data columns are set in a lighter colour so that the rank IC and `p × trials` stand out.
- The name in the header bar is larger and leads back to the list of trials on the pages that
  `alphatonic serve` shows.
- The header bar, the page header, the main part and the footer of the tearsheet and the list of
  trials now share one width, one side margin and one set of vertical spacings, so their edges
  line up at every window width and the bar keeps the same height on every page.
- On the list of trials the cosine IC, its tests and its timing part have a column group of their
  own, chosen with `show=cosine`, and the cross-sectional `p × trials` sits in the cross-sectional
  group beside its p-value. The multiple-testing group keeps the trial count and the sample.
- `Evaluation.save` writes format 5 of the saved evaluation, which holds the time-series t-tests.
  Directories of formats 1 to 4 still load, without those columns, but an older alphatonic cannot
  load a format 5 directory.

## [0.2.0] - 2026-10-31

### Added

- `Study.render_tearsheet(id)` returns the tearsheet of a finished trial as HTML, drawn from its
  saved tables: the same page `Study.evaluate(report=True)` writes, with the study's name, the
  trial's context and its place in its family's count.
- The tearsheet served by `alphatonic serve` has a Download button that saves the page to disk,
  and a tearsheet that was not stored opens at once with a spinner and a message while the server
  draws it, then replaces itself with the tearsheet.

### Changed

- Jinja2 is now a core dependency, so `pip install alphatonic` is enough to write a tearsheet or
  run `alphatonic serve`. The `report` extra still exists and is empty, so
  `pip install "alphatonic[report]"` keeps working. The upper bound `<4` on Jinja2 is gone.
- `Evaluation.save` writes each table as gzip-compressed CSV (`ic_summary.csv.gz`, and so on), as
  format 4 of the saved evaluation. A saved evaluation is about seven times smaller: 22 MB instead
  of 158 MB for 20 assets of hourly bars over five years. Directories of formats 1 to 3, which hold
  plain `.csv` files, still load, and saving over one replaces its plain files. `pandas.read_csv`
  reads the new files as they are, but an older alphatonic cannot load a format 4 directory.
- `Study.evaluate` no longer stores a tearsheet unless you pass `report=True`, which was the
  default. A tearsheet can be as large as the trial's compressed tables. `alphatonic serve` and
  `Study.render_tearsheet` draw it from the tables when it is asked for, which takes a few seconds;
  the server keeps the last few pages. Stored tearsheets are still served as they are, and
  `Study.evaluate` no longer needs `alphatonic[report]` unless you ask for a report. A tearsheet the
  server draws shows the study's name only if you pass `--name`. In
  `Study.to_dict` and `/study.json`, `files.tearsheet` is now set for a trial that has tables, not
  only for one with a stored page.
- The tearsheet follows the system's light or dark setting, as the list of trials already did;
  before, it was always light. Both pages print in light colours whatever the screen uses.
- The tearsheet's charts are drawn by Observable Plot and d3, which the package carries, instead of
  Plotly. A tearsheet is about a quarter of the size (1.5 MB instead of 6.3 MB for the demo
  evaluation). Charts show exact values in tooltips; they have no zoom, pan or image-export toolbar.
  Their colours come from the page's stylesheet, so they follow its light and dark theme, and a
  fourth sample status no longer repeats the colour of the first. The tearsheet needs a browser from
  2023 or later (Chrome 111, Firefox 113, Safari 16.2).
- The rolling IC chart of the time-series analysis picks its asset from a menu above the chart,
  styled like the menus of the list of trials, instead of one inside the chart.
- A printed tearsheet uses the type size its print stylesheet asks for. Before, the page was printed
  at about two thirds of it, so it now takes more pages.
- Improve the documentation. Formulas are typeset as math instead of code blocks. The documentation
  compares alphatonic's signal evaluation with Alphalens, Alphalens Reloaded, Qlib and Spectre. The
  README, which is also the documentation home page, is a shorter introduction with one "Main
  concepts" section and prominent links to the tutorials, task guides, reference and explanations;
  its links are web URLs that also work on PyPI. The example under `evaluate` in the API reference
  is a code block you can paste; before, it ran together as nested quotations.

### Removed

- `alphatonic[report]` no longer installs plotly; it installs jinja2 alone.

## [0.1.1] - 2026-10-29

### Added

- alphatonic is on [PyPI](https://pypi.org/project/alphatonic/): install it with
  `python -m pip install "alphatonic[report]"`.

## [0.1.0] - 2026-10-29

First public version.
