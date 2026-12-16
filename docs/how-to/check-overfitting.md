# Check a family for overfitting

When a family of a study holds many variants of one idea, such as one signal with different
smoothing windows, the board multiplies each p-value by the number of variants. Three checks read
the IC series the trials saved and say more about the choice among them: how many independent
trials the variants are worth, how often the variant that looks best in one part of the sample
falls to the bottom half in the rest, and whether the ranking of the variants holds over time.
They recompute nothing and need no extra. The [explanation](../explanation/selection-checks.md)
says what each check measures and assumes.

## Run the variants through a study

Evaluate every variant as a trial of the same family, in sample:

```python
from alphatonic import Study
from alphatonic.demo import synthetic_market

factor, prices = synthetic_market(n_assets=20, n_bars=500, ic=0.03, seed=4)
study = Study("smoothing-variants", holdout_start=prices.index[400])

for window in (1, 2, 3, 5, 8, 13, 21, 34):
    study.evaluate(
        factor.rolling(window).mean(),
        prices,
        signal="smoothed",
        parameters={"window": window},
        horizons=[5],
        time_series={"bootstrap_samples": 0},
    )

window = {trial.id: trial.parameters["window"] for trial in study.trials()}
```

The checks compare trials by their identifiers; `window` maps each one to its parameter for
printing. Each check takes the horizon as its first option and defaults to the smallest one
evaluated. They use the in-sample trials with saved tables; pass `sample="holdout"` to compare
holdout evaluations among themselves instead.

## Count the effective number of trials

`effective_trials` gives one row per family:

```python
counts = study.effective_trials()
print(counts[["trials", "n_trials", "n_timestamps", "effective_trials", "status"]].round(2))
#           trials  n_trials  n_timestamps  effective_trials status
# family
# smoothed       8         8           362              3.68  valid
```

`trials` is the board's count. `n_trials` counts the trials compared, and `excluded` those left out
because they have no saved tables or were not evaluated at the horizon. The checks use the
`n_timestamps` timestamps at which every compared trial has an IC; the longest window starts last
and sets the first of them. The eight windows count as about 3.7 independent trials, because
neighbouring windows have similar IC series. `ic_correlation` shows how similar:

```python
correlation = study.ic_correlation(family="smoothed")
print(correlation.rename(index=window, columns=window).round(2))
```

To see how much of the board's penalty is due to near-copies, set `p × M_eff` beside the board's
`adjusted_p`:

```python
board = study.board().rename(index=window)
m_eff = counts.loc["smoothed", "effective_trials"]
board["p_times_m_eff"] = (board["cs_p"] * m_eff).clip(upper=1)
board["sidak"] = 1 - (1 - board["cs_p"]) ** m_eff
print(board[["cs_ic", "cs_p", "adjusted_p", "p_times_m_eff", "sidak"]])
```

These two columns are a heuristic, not a correction with a guarantee: the effective number is a
summary of estimated correlations, and it is too small when a family holds many repeats of one
variant. Report the board's `adjusted_p`; use the effective number to judge how conservative it is.

## Estimate the probability of backtest overfitting

`backtest_overfitting` cuts the shared timestamps into 16 blocks and, for each of the 12,870 ways of
taking half of them, selects the trial with the highest mean IC on that half and ranks it on the
other half:

```python
result = study.backtest_overfitting("smoothed")
print(result)
# BacktestOverfitting(pbo=0.7349, status='valid', n_trials=8, n_timestamps=362, blocks=16,
#                     purge=4, statistic='mean', n_combinations=12870)
print(round(result.slope, 2), round(result.probability_of_loss, 3))  # -0.97 0.01
print(result.combinations["selected"].map(window).value_counts())
```

The purge of 4 timestamps between blocks is the horizon less one: it keeps a label of 5 bars from
sharing price moves with a label in the other half. Read the result as follows:

- `pbo` is the share of the splits in which the selected trial ranks at or below the median of
  the trials on the other half. About 1/2 means the selection is no better than picking at random;
  near 0 means the trial that wins on one half stays in the top half on the other.
- `probability_of_loss` is the share of the splits in which the selected trial's mean IC on the
  other half is negative.
- `slope` is the slope of the selected trial's performance on the other half against its
  performance on the half it was selected on. A negative slope means the better a trial looked,
  the worse it then did.
- `combinations` lists every split: the trial selected, its performance on both halves, its rank
  and its logit.

Here the PBO of 0.73 and the negative slope say that choosing the window with the highest IC is
worse than choosing at random. The windows from 1 to 8 bars have almost the same IC, and the data
cannot tell them apart. The one that looks best on one half tends to fall to the bottom of them on
the other, which is below the median of all eight.
The probability of loss of 0.01 says that whichever window is selected, its IC on the other half is
positive in almost every split: the factor works, but the data does not support choosing its window
by IC. Choose among the close windows on other grounds, such as turnover.

Pass `statistic="ic_ir"` to rank trials by mean over standard deviation instead of mean IC, and
`blocks` (even, at most 24) to change the number of blocks. Each block needs at least four
timestamps after the purge; with fewer, `pbo` is `NaN` and `status` is `too_few_timestamps`.

## Check whether the ranking holds

`rank_stability` correlates the trials' performance in consecutive periods of the shared
timestamps, by Spearman's rank correlation:

```python
stability = study.rank_stability("smoothed", periods=4)
print(round(stability.rank_correlation, 2))  # -0.01
print(stability.rank_correlations.round(2).tolist())  # [0.88, -0.17, -0.74]
print(stability.performance.rename(columns=window).round(3))
```

`rank_correlations` holds one correlation per pair of consecutive periods, indexed by the later
period's first timestamp, and `rank_correlation` is their mean. `performance` holds each trial's
mean IC in each period. Values near 1 say that the variants that do well in one period also do
well in the next, which is what makes choosing the best one meaningful; values near 0 say the
ranking does not persist. Here the ranking holds from the first period to the second but not
later, and the mean is about 0: the order among the close windows changes from period to period.
With two periods (the default) the check compares the two halves.

## Check some of the trials only

The functions in `alphatonic.selection` take any table of ICs with one column per trial, such as
the columns of `ic_by_timestamp` you choose. Use them to check distinct variants only, or trials
from several families. Pass the purge yourself, the horizon less one:

```python
from alphatonic.selection import backtest_overfitting, effective_trials, ic_correlation

ics = study.ic_by_timestamp(family="smoothed").rename(columns=window)
short = ics[[1, 2, 3, 5, 8]].dropna()
print(round(effective_trials(ic_correlation(short)), 2))
print(backtest_overfitting(short, purge=4))
```

`dropna()` keeps the timestamps at which every chosen trial has an IC, as the study's methods do;
`ic_correlation` would otherwise correlate each pair over its own shared timestamps, and the
effective number of such a matrix is only an approximation.

## When a check has no result

A check that cannot be computed returns `NaN` with a status, never 0:

| Status | Cause | What to do |
| --- | --- | --- |
| `no_trials` | No trial of the family has saved tables at the horizon. | Choose a horizon its trials were evaluated at. |
| `too_few_trials` | Fewer than two trials (PBO) or three (rank stability). | Evaluate more variants. |
| `too_few_timestamps` | Too few shared timestamps: fewer than `min_overlap` (30 by default) for the effective number, or too few to fill every block or period. | Use fewer blocks or periods, or a longer sample; look for a trial whose window is short. |
| `constant_ic` | A trial's IC does not vary over the shared timestamps. | Look at that trial's tearsheet. |
| `undefined_statistic` | With `statistic="ic_ir"`, a trial's IC does not vary on some half or period. | Use the mean IC. |
| `constant_performance` | Every trial performs the same in some period. | The trials are copies; there is no ranking to check. |

The [results reference](../reference/results.md#selection-checks) lists every field.
