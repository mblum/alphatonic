# Selection and overfitting checks

A [study](research-validity.md#what-the-study-adjustment-means) counts the trials of a family and
multiplies each p-value by that count. The count answers one question: how many chances of a
false discovery the family had, at most. It leaves two others open. Ten variants that are nearly
the same signal give far fewer than ten chances, so the count can be much stricter than it needs to
be. And a small adjusted p-value for the best variant does not say whether the variant that looks
best would keep its place on other data.

Every trial saves its cross-sectional rank IC at each timestamp, the series whose mean is the
board's `cs_ic`. Three checks compare those series across the trials of a family, without running
anything again: the effective number of trials, the probability of backtest overfitting, and the
stability of the ranking. The [how-to guide](../how-to/check-overfitting.md) shows how to run them;
the [results reference](../reference/results.md#selection-checks) lists what they return. This page
explains what each one measures and what it assumes.

## Which trials and timestamps the checks use

The checks compare the in-sample trials of one family that have saved tables at the horizon. A
holdout evaluation is left out by default for two reasons. It covers other timestamps, so it has no
timestamps in common with the in-sample trials. And it is a confirmatory look at a choice already
made, not one of the candidates the choice was made among. `sample="holdout"` checks the holdout
evaluations among themselves.

All three checks use only the timestamps at which every trial compared has an IC. The effective
number needs this to be well defined (see below), cross-validation needs a complete table, and
one sample keeps the three checks comparable. The cost is that a trial with a short window, such
as a long smoothing window that starts late, shortens the sample of every other trial. The table
from `Study.ic_by_timestamp` shows where each trial's series starts, and the functions in
`alphatonic.selection` accept any subset of its columns.

ICs, and performances computed from them, that agree to 12 decimal places count as equal when they
are ranked or compared. With a few dozen assets a rank IC takes few distinct values, and the same
value computed along two paths can differ in its last bit; without the rule, rounding would decide
which of two tied trials ranks first.

## Why the trial count over-penalises close variants

The board's adjustment rests on the union bound. With $m$ tests and a level $\alpha$,

$$
\Pr\Big(\bigcup_j \{p_j\le\alpha/m\}\Big)\le\sum_j\Pr(p_j\le\alpha/m)\le\alpha .
$$

The bound holds whatever the dependence between the tests, which is why the board can apply it
without knowing anything about the trials. It is close to equality only when the rejection events
rarely overlap, as for independent tests at a small level. When two variants have nearly the same
IC series, their p-values are nearly the same, the events coincide, and the second variant adds
almost nothing to the chance of a false discovery. The bound still counts it in full. Ten
neighbouring smoothing windows can then be penalised as ten independent ideas when they behave
like three or four.

## The effective number of trials

The test statistic of a trial is its mean IC. When ICs are not serially correlated, the correlation
between two trials' means equals the correlation between their per-timestamp IC series. The
correlation of the series is therefore a measure of how much two trials are the same test.
`Study.ic_correlation` returns it for every pair, each over the timestamps both have; the effective
number uses the timestamps all trials share.

From the eigenvalues $\lambda_1,\dots,\lambda_n$ of that $n\times n$ correlation matrix,
[Galwey (2009)][galwey] defines the effective number of tests as

$$
M_{\mathrm{eff}}=\frac{\left(\sum_i\sqrt{\lambda_i}\right)^2}{\sum_i\lambda_i}.
$$

It lies between 1 and $n$. It is $n$ for uncorrelated trials and 1 for identical ones. Two trials
with correlation $r$ count as $1+\sqrt{1-r^2}$: 1.6 at $r=0.8$, 1.14 at $r=0.99$. Near-copies of
one signal therefore count for a little more than one each, because their small differences are
also chances of a false discovery. $k$ groups of the same size, identical within a group and
uncorrelated between groups, count as $k$. Negatively correlated trials count as alike, as they
should for two-sided p-values.

### Why this estimator

Two older estimators from the same literature behave worse on the case that matters here, groups
of near-copies:

- [Nyholt (2004)][nyholt] uses $1+(n-1)\left(1-\operatorname{var}(\lambda)/n\right)$. For two
  groups of ten identical trials it gives 11, not 2.
- [Li and Ji (2005)][liji] count each eigenvalue as 1 if it is at least 1, plus its fractional
  part. Eigenvalues below 2 never reduce the count, so a pair of trials with correlation 0.99
  counts as 2, and any group of near-copies counts as 2 whatever its size. The count also jumps
  when an eigenvalue crosses a whole number.

Galwey's count changes smoothly with the correlations. It has a weakness of its own: groups of
different sizes count for less than their number. A variant run five times beside one other
variant counts as $(\sqrt5+1)^2/6\approx1.75$, not 2. A study keeps repeated runs as separate
trials, so a family with many repeats of one variant is under-counted; compute the count on
distinct variants (`effective_trials(ic_correlation(ics.dropna()))` on the columns you choose) when
that matters.

### Positive semi-definiteness

The formula needs the square roots of the eigenvalues, so it assumes a positive semi-definite
matrix. A correlation matrix whose entries come from different sets of timestamps need not be
one. `Study.effective_trials` therefore correlates all trials over the timestamps they share,
which gives a positive semi-definite matrix by construction. Eigenvalues within rounding error of
zero count as zero. On a pairwise matrix that is not positive semi-definite, the function sets the
negative eigenvalues to zero, as Galwey proposes; the result is then only an approximation.

### Assumptions and sampling error

- **Contemporaneous against long-run correlation.** With overlapping labels or persistent scores,
  ICs are serially correlated, and the correlation of two trials' means is a ratio of long-run
  covariances, not the correlation of the series. The two agree when the trials share the same
  dependence over time, as variants of one idea usually do, but not in general.
- **Estimated correlations.** Sampling noise spreads the eigenvalues, and the square root then
  lowers the count. For $n$ uncorrelated trials and $T$ timestamps the shortfall is about
  $n^2/(4T)$: in the calibration experiments, ten trials over 500 timestamps averaged 9.95, and
  fifty over 1,000 timestamps averaged about 49.4. Keep $T$ well above $n$.
- **Only what the study recorded.** The count covers the in-sample trials of one family at one
  horizon, with saved tables. Trials left out (the `excluded` column), horizons, metrics and
  variants run outside the study are not in it, as they are not in the board's count.

### How to read it beside the board

$M_{\mathrm{eff}}$ says how much of the board's penalty is due to near-copies. A heuristic adjusted
p-value replaces the count by it, with Bonferroni's rule, $\min(1, p\,M_{\mathrm{eff}})$, or
Šidák's, $1-(1-p)^{M_{\mathrm{eff}}}$. This does not guarantee control of the family-wise error
rate. The count is a summary of the eigenvalues, not a bound: for groups of unequal size it is too
small, and it is computed from estimated contemporaneous correlations. The board's
`p × trials` remains the adjustment with a guarantee, and the board does not use the effective
number. Methods that control the error rate under dependence resample the maximum statistic over
all variants, such as [White's reality check (2000)][white] and the stepwise procedure of
[Romano and Wolf (2005)][romanowolf]; they need the data, not only the saved ICs, and alphatonic
does not implement them.

## The probability of backtest overfitting

The trial count says nothing about whether choosing the best variant is a sound procedure on this
data. [Bailey, Borwein, López de Prado and Zhu (2017)][pbo] measure that directly, by
combinatorially symmetric cross-validation (CSCV). Take the $T\times n$ table of ICs, cut its rows
into $S$ consecutive blocks ($S$ even, 16 by default), and for each of the
$\binom{S}{S/2}$ ways of taking half of the blocks:

1. Measure each trial's performance on the chosen half (in sample) and on the other half (out of
   sample): its mean IC, or its ICIR (mean over standard deviation, the paper's Sharpe ratio).
2. Select the trial with the best in-sample performance.
3. Find its rank $r$ among the $n$ trials out of sample, from 1 for the worst, and its logit
   $\lambda=\log\big(r/(n+1-r)\big)$.

The probability of backtest overfitting (PBO) is the share of splits with $\lambda\le0$: how often
the trial selected in sample does no better than the median trial out of sample. Every split is
evaluated (12,870 for 16 blocks), so the result is deterministic.

### Reading it

- **About 1/2:** selecting the best variant is no better than picking one at random. Either no
  variant is better than the others, or the data cannot tell them apart. With an odd number of
  trials the median rank also counts, which makes the value without skill $(n+1)/(2n)$: 0.6 for
  five trials.
- **Near 0:** the variant that wins in sample stays in the top half out of sample. In the
  calibration experiments, one variant with a t-statistic of about 3 on each half, among nine
  without skill, gave a PBO of 0.04.
- **Above 1/2:** the winners in sample tend to be in the bottom half out of sample. Performance
  that reverts does this, and so does a group of equally good variants above a few poor ones. The
  two halves of a split make up the whole sample, so with the mean IC as the measure and halves
  of equal length, a trial's out-of-sample mean is twice its mean over the timestamps used less its
  in-sample mean. Among variants equally good over the whole sample, the one that looks best in
  one half therefore looks worst in the other. It falls to the bottom of the group, and when the
  group holds more than half of the trials, the bottom of the group is below the median. The
  data then cannot choose among the good variants, though the selected one may still do well:
  check the probability of loss.

PBO is a property of the selection, not a test of the selected signal. A family whose variants all
have negative ICs, one consistently less negative than the others, has a low PBO and no skill.
Read it with the IC, its p-value, and the other summaries of the splits: the probability of loss
(how often the selected trial's out-of-sample mean IC is negative), the mean in-sample and
out-of-sample performance of the selected trial, and the slope of out-of-sample on in-sample
performance across the splits. The paper calls a negative slope performance degradation: the
better a trial looked in sample, the worse it did out of sample.

### Why it needs many variants and many timestamps

PBO describes a search. With two variants the out-of-sample rank is 1 or 2 and the check reduces
to how often the in-sample winner also wins the other half. The method becomes informative with
many variants that are genuine alternatives the choice was made among, which is what a family of
parameter variants is.

Each half of the timestamps must also estimate every trial's performance well enough to rank it.
With few timestamps, noise dominates both halves and PBO is near 1/2 even for a variant with real
skill: the check then says, correctly, that the data cannot support the selection. alphatonic
requires at least four timestamps per block (64 for 16 blocks), plus the purge below, and returns
`NaN` with the status `too_few_timestamps` otherwise. Fewer blocks need fewer timestamps but give
fewer, more alike splits.

### Overlapping labels and the purge

CSCV assumes that the halves of a split are independent given the trials. ICs of $h$-bar labels at
nearby timestamps share price moves, so the last timestamps of one block know part of the returns
of the next. When the blocks on either side of a boundary fall in different halves, the
selected trial's out-of-sample performance partly repeats its in-sample performance, and selection
looks more reliable than it is. `Study.backtest_overfitting` therefore leaves $h-1$ timestamps out
between consecutive blocks, so that no in-sample label overlaps an out-of-sample one. This follows
the purging of [López de Prado (2018, chapter 7)][afml]; the original paper does not purge. In the
calibration experiments, ten trials without skill with labels overlapping for ten bars and blocks
of 20 timestamps gave a mean PBO of 0.44 without the purge and 0.50 with it, against the correct
0.5.

The purge removes the overlap of labels, not every serial dependence. A persistent signal can make
its ICs correlated over much longer spans; fewer, longer blocks reduce the dependence between
halves.

Other choices differ from the paper in small ways. When $T$ is not a multiple of $S$, the first
blocks hold one timestamp more. A trial that ties with another in sample loses to the one that
comes first among the columns, and ties out of sample share their average rank.

### Common shocks

A shock that moves the ICs of every trial alike, such as a market-wide reversal, changes every
trial's mean IC by the same amount and leaves the ranking by mean IC unchanged. It does change the
ICIR, whose standard deviation it inflates. In the calibration experiments, trials without skill
correlated 0.64 by a common shock gave the same PBO of about 1/2 as independent ones.

## Rank stability

The rank stability is the Spearman correlation between the trials' performance in the first and
second halves of the shared timestamps (or between consecutive periods, averaged), with the same
purge between periods. It asks a simpler question than PBO, with no selection: do the variants
that do well in one period also do well in the next? Without differences in skill it is about 0,
with a standard error of about $1/\sqrt{n-1}$ for $n$ uncorrelated trials; groups of near-copies
move together and make it vary more, as if there were fewer trials. A value near 1 says the
ranking of the variants holds, which is what makes choosing the best one meaningful. It needs at
least three trials.

## What the checks do not do

The checks do not change the board: `adjusted_p` and the trial count are as before. They use only
the cross-sectional rank IC of trials recorded in the study, at one horizon. They do not see the
time-series ICs, variants run elsewhere, or choices made before any evaluation, and they cannot
detect look-ahead in how a signal was computed. A low PBO and a stable ranking show that the
selection among the recorded variants is consistent over time within the sample; the
[holdout](research-validity.md#why-repeated-holdout-use-matters) is still the test of the choice.

## References

- Bailey, D. H., Borwein, J. M., López de Prado, M. and Zhu, Q. J. (2017). [The probability of
  backtest overfitting][pbo]. *Journal of Computational Finance*, 20(4), 39–69. Combinatorially
  symmetric cross-validation, PBO, performance degradation and the probability of loss.
- Galwey, N. W. (2009). [A new measure of the effective number of tests, a practical tool for
  comparing families of non-independent significance tests][galwey]. *Genetic Epidemiology*,
  33(7), 559–568. The effective number used here, with negative eigenvalues set to zero.
- Li, J. and Ji, L. (2005). [Adjusting multiple testing in multilocus analyses using the
  eigenvalues of a correlation matrix][liji]. *Heredity*, 95(3), 221–227.
- Nyholt, D. R. (2004). [A simple correction for multiple testing for single-nucleotide
  polymorphisms in linkage disequilibrium with each other][nyholt]. *The American Journal of
  Human Genetics*, 74(4), 765–769.
- López de Prado, M. (2018). [*Advances in Financial Machine Learning*][afml]. Wiley. Chapter 7
  purges training observations whose labels overlap the test set.
- White, H. (2000). [A reality check for data snooping][white]. *Econometrica*, 68(5),
  1097–1126.
- Romano, J. P. and Wolf, M. (2005). [Stepwise multiple testing as formalized data
  snooping][romanowolf]. *Econometrica*, 73(4), 1237–1282.

[pbo]: https://doi.org/10.21314/JCF.2016.322
[galwey]: https://doi.org/10.1002/gepi.20408
[liji]: https://doi.org/10.1038/sj.hdy.6800717
[nyholt]: https://doi.org/10.1086/383251
[afml]: https://www.wiley.com/en-us/Advances+in+Financial+Machine+Learning-p-9781119482086
[white]: https://doi.org/10.1111/1468-0262.00152
[romanowolf]: https://doi.org/10.1111/j.1468-0262.2005.00615.x
