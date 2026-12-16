# Keep every trial in a study

Use a `Study` to keep related experiments in one directory. It saves each completed trial, counts
variants of the same idea and reports p-values adjusted for every variant, horizon and test you
could have picked from. You can declare the horizon and test that will decide before the first
trial, reserve a holdout period and track how often you evaluate it.

Evaluating needs no extra. Browsing the trials and drawing their tearsheets needs the `report`
extra. A study stores tables and records; it draws a tearsheet from the tables when you ask for one,
and stores it only if you pass `report=True` to `study.evaluate`.

## Run evaluations through a study

Create the study with the first timestamp of the holdout, then call `study.evaluate` where you would
call `evaluate`. It takes the same options, plus a name for the signal and what you want recorded
with it:

```python
from alphatonic import Study
from alphatonic.demo import synthetic_market

factor, prices = synthetic_market(n_assets=30, n_bars=600, ic=0.03, seed=4)
study = Study("smoothing-study", holdout_start=prices.index[450])

for window in (1, 5, 20):
    study.evaluate(
        factor.rolling(window).mean(),
        prices,
        signal="smoothed",
        parameters={"window": window},
        context={"Returns": "close to close"},
        note="how much smoothing helps",
        horizons=[5],
        time_series={"bootstrap_samples": 0},
    )
```

Each successful call saves a trial: its tables and a `record.json` written last. Failed or
interrupted calls without a record are not counted. An in-sample evaluation ends at
`holdout_start`, so no label reads a price from the holdout. When the prices end earlier, the window
ends with them and the record says so.

`context` holds facts the study cannot know, such as how returns were adjusted or which checks the
signal passed. They appear in the tearsheet and as columns of the board. `versions` records your own
code's version next to alphatonic's.

## Compare the trials

`board` returns one row per trial with its headline statistics at one horizon:

```python
board = study.board()
print(board[["parameters", "cs_ic", "cs_z", "cs_p", "adjusted_p", "comparisons"]].round(4))
```

`trials` counts the trials of the same family, across all parameters and both samples. Each trial
also offers a p-value at each of its horizons for each of three tests (`cs_p`, `ts_p` and
`ts_cosine_p`), and reading them all to keep the best is a comparison each. `comparisons` counts
them: the family's trials times the trial's horizons times 3, here 3 × 1 × 3 = 9. `adjusted_p` is
`cs_p` times `comparisons`, at most 1, and `ts_adjusted_p` and `ts_cosine_adjusted_p` do the same
for `ts_p` and `ts_cosine_p`: Bonferroni's correction over every cell you could have picked. Use the
adjusted values when comparing trials within a family. The correction covers the recorded trials,
horizons and tests, not asset subsets, date ranges or other choices you made outside the study. A
trial's family is its signal's name unless you name one; give variants of one idea a common family
so that they are counted together:

```python
study.evaluate(
    factor.ewm(span=10).mean(),
    prices,
    signal="smoothed_ewm",
    family="smoothed",
    parameters={"span": 10},
    horizons=[5],
    time_series={"bootstrap_samples": 0},
)
print(study.board()["trials"].tolist())
```

The count is a lower bound on what you tried: variants you ran outside the study, or dropped before
evaluating them, are not in it. Never delete a trial's directory to tidy up; removing the failures
makes the survivors look better than they are.

## Declare the primary test before the first trial

If you know before the first trial which horizon and which test will decide whether an idea works,
declare them. The board then multiplies that one p-value by the family's trials, instead of by its
comparisons:

```python
study.declare("breakout", horizon=5, test="cs")
for lookback in (10, 20):
    study.evaluate(
        prices / prices.rolling(lookback).max() - 1,
        prices,
        signal="breakout",
        parameters={"lookback": lookback},
        horizons=[1, 5],
        time_series={"bootstrap_samples": 0},
    )
board = study.board(5)
columns = ["cs_p", "adjusted_p", "ts_p", "ts_adjusted_p", "primary"]
print(board.loc[board["family"] == "breakout", columns].round(4).to_string())
```

`test` is `cs`, `ts` or `ts_cosine`, the tests of `cs_p`, `ts_p` and `ts_cosine_p`. On the rows at
the declared horizon, `primary` names the test, and its adjusted p-value is the p-value times
`trials`, here 2. Every other p-value of a trial is still multiplied by `comparisons`, here
2 × 2 × 3 = 12, and is never smaller than the trial's adjusted primary p-value, which
`primary_adjusted_p` gives at every horizon: the other horizons and tests can add to a primary
result, but cannot stand in for one that failed. [Trials, selection and the
holdout](../explanation/research-validity.md#a-primary-test-chosen-in-advance) explains why.

Declare before the family's first trial. Once it has trials, the choice would no longer be made in
advance, and `declare` refuses:

```python
try:
    study.declare("smoothed", horizon=5, test="cs")
except ValueError as error:
    print(error)
```

The declaration is saved in the study's directory and never replaced: declaring the same test
again returns it, and declaring another one raises. Every trial of the family must evaluate the
declared horizon, so `study.evaluate` refuses a trial whose `horizons` lack it. To choose again,
start a new family. `study.declarations()` returns the declarations by family.

## Compute the signal from data before the window

`window` returns the window an evaluation will use before you run it. Compute the signal from data
before its end to keep holdout prices out of in-sample factor construction:

```python
start, end = study.window()  # UTC; the demo's prices have a naive index, which means UTC
history = prices[prices.index < end.replace(tzinfo=None)]
in_sample_factor = history / history.shift(20) - 1
assert in_sample_factor.index.max() < prices.index[450]
```

This restricts access to the holdout, but does not prevent look-ahead within the training sample.
Each score must still use only data available at its timestamp. See the [truncation
check](prepare-inputs.md#check-a-factor-for-look-ahead).

## Evaluate the holdout once

Fix the model and parameter choices before inspecting the holdout. Then evaluate with
`holdout=True`. Holdout scores may use earlier holdout observations once those observations would
have been available:

```python
choice = study.evaluate(
    factor.rolling(5).mean(),
    prices,
    signal="smoothed",
    parameters={"window": 5},
    holdout=True,
    horizons=[5],
    time_series={"bootstrap_samples": 0},
)
print(choice.sample, choice.start)
```

The board's `holdout_uses` counts these per family. A second look at the holdout means it no longer
tests a choice made without it. An in-sample window that reaches into the holdout is refused before
anything is evaluated:

```python
from alphatonic import HoldoutError

try:
    study.evaluate(factor, prices, signal="raw", end=prices.index[500], horizons=[5])
except HoldoutError as error:
    print(error)
```

## Browse the trials

`alphatonic serve` shows the board as a web page. Four tiles lead it: the lowest cross-sectional
adjusted p-value, the highest cross-sectional rank IC with its adjusted p-value beside it, the
family with the most trials, and the number of looks at the holdout. Each tile names the signal
behind its figure and links to that trial's tearsheet.

A row takes one line. It names the signal, which links to its tearsheet, followed by the trial's
note, cut to the column. Click the arrow beside the signal to open the row: it then shows what the
signal bets on, the whole note, every parameter (those that differ between the trials of the signal
in bold), the data (sample, window, bar length, assets, horizons, your `context` and the identifier)
and links to the tearsheet and the record. When the trials listed have bars of different lengths,
each row says its own beside the name, because a horizon of 24 bars is a day of hourly bars and a
month of daily ones. A holdout trial carries a badge, with the number of looks when its family has
had more than one. A row at its family's declared horizon carries a tag that names the primary
test, such as `primary: cross-sectional`, and that test's adjusted p-value says, when you point at
it, that it was multiplied by the trials alone. The details of every row give its family's primary
test, or say that none was declared.

The page opens on the overview: the cross-sectional rank IC, its z-statistic and its adjusted
p-value (`Adjusted p`); the time-series rank IC and the cosine IC, each with its adjusted p-value;
and the family's trials and comparisons. An adjusted p-value at or below 0.05 is bold, to be found,
not to be believed. The buttons above the table switch to the columns of one analysis, which add
each estimate's 95% interval, or to all of them:

| View | Columns | `show` |
|---|---|---|
| Overview | each estimate with its adjusted p-value, the trials and the comparisons | (absent) |
| Cross-sectional | rank IC, 95% interval, z, p, adjusted p, trials, comparisons, primary p, sample | `cs,testing` |
| Time-series | rank IC, 95% interval, t, p, adjusted p, trials, comparisons, primary p, sample | `ts,testing` |
| Cosine | cosine IC, 95% interval, t, p, adjusted p, timing part, trials, comparisons, primary p, sample | `cosine,testing` |
| All | every column; the table then scrolls sideways | `cs,ts,cosine,testing` |

`Primary p` is `primary_adjusted_p`: the adjusted p-value of the family's declared primary test, at
its horizon, whatever horizon the page shows, or a dash for a family without one.

The data of a trial (window, bar length, assets, your `context`, creation time) are in the details
of its row, not in a column. The cross-sectional interval is the Newey–West normal interval; the
time-series ones are block-bootstrap intervals of the mean over assets, and are a dash when the
bootstrap was off. `show` in the address takes any combination of the group names `cs`, `ts`,
`cosine` and `testing`: `?show=ts` lists the signal and the time-series group, and `?show=` the
signal alone. Hide the multiple-testing columns with care: the intervals do not account for the
alternatives tried, and the page says so while the trial count is hidden. A column that the list is
sorted by (other than `created_at`) stays visible in every view.

Sort by any column but an interval from its heading; when the column is a statistic the rows are numbered from its
best value, with equal values sharing a rank. While the table fits the window, its headings stay in
view as the rows scroll. Choose the horizon above the table: up to six horizons are buttons, and
more are a menu that gives the number of trials evaluated at each. A trial that was not evaluated
at the chosen horizon has no statistic there, so the page counts such trials above the table and
leaves them out; the link beside the count (`rows=all` in the address) lists them too. Filter by
signal with the menu, or type in the search field and press Enter (`q` in the address) to keep the
trials whose signal, parameters, note, context or identifier contain every word. When the study
holds trials with bars of different lengths, a second menu keeps those of one length (`bar` in the
address, such as `?bar=1h`), and the horizon menu then offers only the horizons those trials have.
A horizon counts bars, so filter by bar length before comparing trials at one horizon. The address
of a view holds all of these choices, so it can be bookmarked or shared.

It reads the records on every request, so a trial saved while it runs
appears on the next reload. A tearsheet that was not stored is drawn from the trial's tables when
you open it, which takes a few seconds; the page opens at once with a spinner and shows the
tearsheet when it is ready, and the server keeps the last few pages it drew. Pass `--name`
to show the study's name in those tearsheets, because the server knows only what you give it:

```bash
alphatonic serve smoothing-study    # http://127.0.0.1:8000
```

`alphatonic list` prints the board in a terminal, and `study.board(sort="adjusted_p")` sorts it the
same way in Python:

```bash
alphatonic list smoothing-study --sort adjusted_p
```

The same list is served as JSON at `/study.json`, with the page's `horizon`, `sort` and `order`
parameters, and `study.to_dict()` returns it in Python; the [results
reference](../reference/results.md#json-documents) describes it. The server listens on this machine only unless you pass `--host`, and it
serves nothing but the list and the trials' tearsheets and records.

## Read the trials back

```python
latest = study.trials()[0]
tables = study.evaluation(latest.id)
page = study.render_tearsheet(latest.id)
print(latest.signal, latest.sample, round(tables.metrics()["cs.h5.spearman.mean"], 4))
```

`study.render_tearsheet(latest.id)` returns the trial's tearsheet as HTML, drawn from its tables
with the study's name, the trial's context, and its family's count of trials now with its place
in it and its declared primary test. That count is the one the list adjusts p-values for. A
tearsheet written by `evaluate(report=True)` gives the count when the trial ran instead, because
it cannot know later trials.

`study.trials()` returns completed trials newest first. It skips directories without a
`record.json`: evaluations that did not finish. Records that exist but cannot be read are listed by
`unreadable`. The files and fields are described in [results and
metrics](../reference/results.md#files-written-by-a-study).
