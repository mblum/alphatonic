# AGENTS.md

Guidance for coding agents working in this repository. People should start with
[CONTRIBUTING.md](CONTRIBUTING.md). If this file and that guide disagree, the guide is right;
fix this file. Everything about tests (layout, oracles, fixtures, statistical validation,
quality gates and commands) is in [TESTING.md](TESTING.md), which is authoritative for testing.

alphatonic is a Python library (with an `alphatonic` command) that evaluates predictive signals
(alpha factors). From scores and prices it computes cross-sectional and time-series information
coefficients (IC), with uncertainty that accounts for dependence (Newey–West, block bootstrap).
It can render an offline HTML tearsheet and keep the trials of a research question in a `Study`.
Users rely on its numbers, so getting the statistics right matters more than anything else.

## Commands

Use [uv](https://docs.astral.sh/uv/) and run from the repository root. Local development uses
Python 3.13 (`.python-version`), but the code must run on 3.11 to 3.14.

```sh
uv sync --all-extras --locked                  # set up .venv with the dev tools
uv run ruff check .                            # lint (add --fix for safe fixes)
uv run ruff format .                           # format; CI runs `ruff format --check .`
uv run pyright                                 # type-check src/ as Python 3.11
uv run --group docs zensical build --clean --strict  # build the docs site as CI does
uv build && uvx twine check dist/*             # package and check the distributions
```

The commands that run the tests and check the oldest and newest supported dependencies are in
"Local test execution" in [TESTING.md](TESTING.md).

Before you call a change done, run `uv run pytest`, `ruff check .`, `ruff format --check .` and
`pyright`. Also build the docs when you touch `docs/` or a public docstring. CI
(`.github/workflows/ci.yml`) runs these.

## Layout

- `src/alphatonic/`: the package. `evaluate()` in `evaluation.py` is the entry point. It
  validates and aligns the inputs (`inputs.py`), computes forward-return labels (`returns.py`),
  then runs the cross-sectional (`cross_section.py`) and time-series (`time_series.py`)
  analyses, both built on `stats.py`. Options are pydantic models in `config.py`. Results are
  saved and loaded by `persistence.py`. `study.py` keeps trials, `report/` renders the
  tearsheet and the list of trials (Jinja2 templates; the charts are Observable Plot and d3,
  vendored in `report/static/`: `figures.py` and `ts_figures.py` compute what a chart shows and
  `alphatonic.js` only draws it), `server.py` serves that list, and `cli.py` is the `alphatonic`
  command.
- `tests/`: the test suite, organised as [TESTING.md](TESTING.md) describes.
- `docs/`: the Zensical site, arranged by [Diátaxis](https://diataxis.fr/): `tutorials/`,
  `how-to/`, `reference/` and `explanation/`.
- The table "Where changes belong" in `CONTRIBUTING.md` maps each kind of change to its
  module; TESTING.md assigns each module its tests.

## Rules that protect the results

- **No silent zeros.** A statistic that cannot be computed is `NaN` with a `status` (such as
  `constant_signal`, `insufficient_assets` or `low_coverage`), never `0`. Keep the explicit
  handling of gaps, ties, constant scores and missing data.
- **Bars, not clock time.** Horizons count rows of the price table. A forward return needs an
  unbroken run of prices, so never fill or skip gaps to get more labels.
- **Expected numbers come from outside the code under test.** Never regenerate expected
  values from the implementation. When you change statistical behaviour on purpose, update
  the independent expectations in the same commit and say so in the pull request.
- **Statistical changes need evidence.** Cite a source or add the calibration evidence that
  "Statistical validation" in TESTING.md asks for, and update
  `docs/explanation/methodology.md`.
- **Deterministic.** Draw random numbers only from a `np.random.default_rng` seeded from the
  options (see the bootstrap in `time_series.py`). Never use the global NumPy random state.
- **Saved formats stay readable.** Evaluation directories (`persistence.FORMAT_VERSION`) and
  study records (`study.FORMAT_VERSION`) are files users keep. If you change what is written,
  bump the version and keep reading the older formats.
- **Studies never overwrite or delete a trial.** Every evaluation is counted.

## Code conventions

- Ruff enforces formatting (100-character lines) and lint rules, including Google-style
  docstrings for everything public in `src/`. mkdocstrings renders those docstrings as the API
  reference, so write them for users: what the function returns, units, and when a value is
  `NaN`.
- Modules start with a docstring and `from __future__ import annotations`. Type every
  function in `src/`; pyright runs in standard mode.
- Write for Python 3.11: no `type` statements or PEP 695 generics. Supported dependencies go
  back to pandas 2.2.2, NumPy 1.26 and pydantic 2.6, and both pandas 2 and 3 are supported. Where
  they differ, branch on the version as `persistence.py` does.
- Options are pydantic models with `ConfigDict(extra="forbid", frozen=True)`. Validate in the
  model and give errors that say what is wrong and what is accepted.
- Keep `src/` vectorised. Loops over timestamps belong in test oracles, not in the library.
- Keep the dependencies small: NumPy, pandas, pydantic and Jinja2 (for the report). Import
  `alphatonic.report` lazily, inside the function that needs it (as
  `Evaluation.render_tearsheet` does), so that `alphatonic`, `alphatonic.server` and
  `alphatonic.cli` import without loading Jinja2. Ask before you add a runtime dependency or raise a lower bound, and give the reason in the
  pull request.
- The public API is `alphatonic.__all__`. A new public name needs a docstring, an entry in
  `__all__`, a place in `docs/reference/api.md`, and a changelog line.
- Change `uv.lock` only through uv (`uv lock`, `uv add`), never by hand. CI installs with
  `--locked`.

## Tests

Follow [TESTING.md](TESTING.md). Add a test with every fix and every feature.

## Documentation

- Python examples in the root Markdown files, `docs/` and docstrings must actually run; the
  documentation tests in TESTING.md execute them.
- Docstrings are Markdown that mkdocstrings renders; write them so they render as well as read.
  Put an example in an `Examples:` section (plural; Griffe reads `Example:`, `Note:` and any other
  `Word:` heading as an admonition and renders its body as plain Markdown). Write it as a
  fenced `python` block a reader can paste, never as `>>>` lines, which render as nested
  quotations and cannot be pasted. Show a result as a comment (`print(x)  # [1, 5]`).
  After you edit a
  public docstring, build with `zensical build --clean --strict` (the cache can hide the change)
  and look at the rendered section in `site/reference/api/index.html`.
- Follow Diátaxis: reference pages state facts, explanation pages give reasons, how-to guides
  solve one task. Update the page that matches what you changed.
- Write plain, concrete sentences. The prose uses British spelling (centre, neutralise,
  optimise).

## Changes, commits and pull requests

- Add a line to `CHANGELOG.md` under `[Unreleased]` (Keep a Changelog: Added, Changed, Fixed,
  Removed) for anything a user would notice. Say what changed for the user, not how the code
  changed.
- Commit messages are in the imperative and sentence case, without a type prefix, and say what
  the change does for users (for example "Add TimeSeriesOptions.for_bars for windows that fit
  the bar length").
- The default branch is `master`. Work on a branch and open a pull request.
- A release is a tag `X.Y.Z` (no `v`) on the last commit of a release branch that is merged into
  `master`; pushing it publishes the documentation and uploads the package to PyPI (see
  "Releasing" in `CONTRIBUTING.md`). Don't create or push a tag unless asked.
- Keep each change to what the task needs. Don't reformat or refactor unrelated code in the
  same change.

## Preparing a release

"Releasing" in `CONTRIBUTING.md` is the procedure. When asked to prepare a release, do its step 1
and stop at the pull request. This section only adds what an agent does on top of it.

- Take the version from the request. If there is none, read `[Unreleased]` in `CHANGELOG.md`,
  suggest one (new features or changed behaviour are a minor bump, fixes alone a patch) and ask.
  If `[Unreleased]` is empty, there is nothing to release: say so and stop.
- The branch name must start with `release-`, because CI runs on pushes and the expanded checks
  only on `release-*` branches, and the tag needs that run. Use a branch name the task assigns
  only if it starts with `release-`; otherwise use `release-X.Y.Z`. If you can't push a branch
  with such a name, say so and stop.
- Before you push, run the checks a change needs before it is done (end of "Commands" above),
  the docs build, and `uv build && uvx twine check dist/*`.
- In the pull request description, list the changelog entries, the checks you ran and any fixes
  you committed, and add a section "To finish the release" with steps 2 to 5 of "Releasing" as
  commands the human can copy, with `X.Y.Z` filled in.
- Don't merge the pull request, create a tag or push a tag unless asked. If asked to finish the
  release, follow steps 2 to 5 of "Releasing" in order. Never squash or rebase the merge, which
  would leave the tag outside `master`, and never merge `master` into a release branch, which
  would put unreleased work into the release.
