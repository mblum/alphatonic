# Diagnostics of an IC

A mean IC summarises thousands of timestamps and many assets in one number. The diagnostics ask
whether that number rests on a broad base: does it hinge on a few bars, on certain hours or
weekdays, on one group of assets or one regime, and are the prices behind it sound? This page
explains what each diagnostic is for, how its numbers are formed and how to read them without
turning them into a search for a subset that works. [Results and
metrics](../reference/results.md#diagnostics) lists the columns, and the
[how-to guide](../how-to/check-ic-robustness.md) shows the calls.

Every evaluation computes the concentration, calendar and price-data tables from tables it already
has. The group and regime tables need labels you pass to `evaluate`. None of them changes the
other tables, the metrics or the board of a study.

## Descriptive, not a search { #how-not-to-fish }

The diagnostics carry no p-value, z-statistic or confidence interval. Where a mean is shown it has
a standard error, so that a reader can tell a difference of one standard error from one of five,
but no table flags "significant" cells.

The reason is the number of cells. An hourly evaluation has 24 hour cells and 7 weekday cells per
horizon. If the signal works equally at every hour, each cell still lies more than two standard
errors from its true mean about one time in twenty, and with 24 independent cells at least one
does so about two times in three ($1-0.954^{24}\approx0.67$). The cell that stands out is the one
most likely to be noise. Groups and regimes add cells in the same way, and so does every horizon.

Use the diagnostics to find out whether the mean IC means what you thought it meant: an IC carried
by a few days of liquidations, by one hour or by thin assets with stale prices is a different
finding from one spread evenly. Do not use them to pick the subset to trade. If a cell suggests a
new hypothesis, such as "the signal works in the hour after funding", write it down, evaluate it
as a new trial in a [study](research-validity.md), which counts it, and confirm it once on a
holdout that played no part in finding it.

## Concentration

The concentration table asks how much of the mean rank IC comes from its best 1% of observations
and from its best UTC calendar month. Crypto factors, for example, can owe most of their IC to a
handful of liquidation cascades: the mean is then a statement about those events, and the next
year may hold none.

**Cross-section.** The observations are the valid Spearman ICs of the timestamps; their mean is
the reported mean IC. The top 1% are the `n // 100` largest of the `n` valid ICs. Their sum is the
same whichever of several tied ICs are taken, so ties need no rule. Below 100 valid ICs there is
no top 1%, and `top_status` is `too_few_periods`. `mean_without_top` averages the remaining
`n − n // 100` ICs.

**Time series.** The mean time-series rank IC over eligible assets is a sum of contributions from
bars: each eligible asset's bar contributes its standardised score times its standardised target,
divided by the asset's number of pairs, and a bar's contribution averages those over the eligible
assets (an asset without a pair at the bar adds zero). These are the contributions behind the
[time-series test](inference.md#contributions-from-bars-and-assets), and they add up exactly to
the mean IC. The top 1% are the `n // 100` largest contributions of the `n` bars where an eligible
asset has a pair. `mean_without_top` subtracts their sum from the mean IC: it is what the mean
would be if those bars contributed nothing, not a correlation recomputed without them.

**Shares.** `top_share` divides the sum of the top 1% by the sum of all observations;
`best_month_share` divides the sum of the best month by the same total. Months are UTC calendar
months of the timestamp at which the score is observed. When the total is zero or negative the
shares are `NaN` with the status `nonpositive_total`: divided by a negative total, the largest
observations would show as a negative share, and the ratio no longer measures a part of the
whole. The means and the best month are still reported. A small positive total can give a share
above 100%, which is reported: the other observations then sum to less than zero.

**Reading the share.** Even without fat tails the top 1% hold more than 1% of the sum, because a
positive mean IC is small beside its spread. If the timestamp ICs were normal with mean $\mu$ and
standard deviation $\sigma$, the top 1% would average $\mu+2.67\sigma$ (the mean of a normal
above its 99th percentile, $\mu+\sigma\varphi(2.326)/0.01$), so

$$
\text{top share}\approx0.01+\frac{0.0267}{\text{ICIR}},
$$

with ICIR the per-timestamp `ic_ir` of the summary. An ICIR of 0.1 gives about 28%, and 0.05 about
54%. A share well above that benchmark points to tails heavier than normal; one near it says the
mean is as concentrated as its noise implies. `mean_without_top` answers the practical question
more directly: if the mean without the best 1% is close to zero, the IC depends on them. For the
best month, compare the share with `1 / n_months`; noise raises it above that, and more so with
fewer months.

## Hours and weekdays

The calendar table averages the cross-sectional rank IC by UTC hour of the timestamp, for bars
shorter than a day (by their median spacing), and by UTC weekday, Monday 0 to Sunday 6. Funding
payments at fixed hours, the opening of a market, or thin weekend trading in a 24/7 market can
make a signal work at some times and not others. A dimension is listed only when the timestamps
fall in at least two of its cells, so daily bars have weekdays and no hours, and weekly bars have
neither. `total_periods` counts the timestamps in a cell and `n_periods` those with a valid IC.

**Standard error.** Each cell's mean has the Newey–West standard error of the
[main summary](inference.md#cross-sectional-mean-neweywest), with the same lag count, computed on
the whole IC series with the timestamps outside the cell left out but their positions kept. Lag
`k` still means `k` bars. In an hour cell of hourly bars the timestamps are 24 bars apart: with
a horizon of at most 24 bars their labels do not overlap, and with fewer than 24 lags no cross term
enters; with a longer horizon, the lag count of at least `horizon − 1` reaches the overlapping
neighbours. In a weekday
cell, the 24 consecutive hours of each day share labels, and the lags count them. The standard
error assumes what the main summary's does, and has its weakness: the Bartlett weights with
`horizon − 1` lags undercount dependence that persists, so it is somewhat too small when scores
change slowly.

Two alternatives were rejected. Treating a cell's ICs as a consecutive series would make lag 1 the
next day in an hour cell and mostly the next hour in a weekday cell, so the same lag count would
span different times in different cells. The equal-weighted cosine standard error of the
time-series test estimates the long-run variance from a few cosines that vary slowly over the
whole sample; a regime confined to one or two short runs barely projects on them, and its
standard error collapses.

**Calibration.** A simulation of 20 assets on an hourly grid of eight weeks, with independent
normal one-bar returns, scores following an AR(1) with coefficient 0.7 independent of the returns,
and an 8-bar horizon, so that neighbouring labels share up to 7 returns, checks the standard
error under a null. In 2000 replications, a true zero lay outside the mean ± 1.96 standard errors
in 5.5% of them for the 00:00 cell and 8.4% for the Wednesday cell. The main summary's standard
error rejected 8.0% in the same design. The independent-observation standard error, the standard
deviation over the square root of the count, rejected 26% for Wednesday. The test bounds the
rejection rate at 8% plus Monte Carlo error; it does not establish nominal coverage for other
designs.

Cells of the calendar are not independent of each other: neighbouring hours share labels. A
standard error of the difference between two cells computed as $\sqrt{se_1^2+se_2^2}$ therefore
misstates it, and the question "does the hour matter" is better read from the spread of all cells
around the overall mean than from the two most extreme ones.

## Groups of assets

Pass `groups` to `evaluate` to compute the cross-sectional IC within each group, such as sectors,
exchanges or liquidity buckets. At each timestamp a group's IC correlates the scores and targets
of the assets labelled with it at that timestamp, under the rules of the main IC: at least
`min_assets` pairs, and variation in both. Each group's series is summarised like the main summary,
with counts, mean, standard deviation, positive fraction, ICIR and the Newey–West standard error
at that series' own lag count, but without z-statistic, p-value or interval.

A cross-sectional IC can come from ranking groups rather than assets within them. If every group's
IC is near zero while the main IC is positive, the signal tells sectors apart, not the assets
inside a sector. An IC that lives only among small, illiquid assets may not be tradeable at the
size you need. With few assets per group, many timestamps fall below `min_assets`; lowering it
admits rank correlations of three or four assets, which take few, extreme values.

The labels come in two forms:

- A mapping or Series from asset to label gives each asset one group for the whole window.
- A DataFrame of labels with one row per bar and one column per asset gives the group known at
  each bar. It must have a row for every bar of the window, so that a missing row is never read as
  "no group"; forward-fill a coarser table onto the bars first. Point-in-time labels matter when
  membership changes: liquidity buckets formed from full-sample volume sort assets by how they
  turned out.

A missing label (`None` or `NaN`), or an asset the labels leave out, puts the asset in no group at
that bar. It still counts in the main IC: the main table does not depend on the labels. Labels are
compared as text, so `1` and `"1"` name the same group. Labels for assets without prices are
ignored, and labels that name no priced asset are an error.

A group's `status` is `valid` when it has a standard error, `too_few_periods` when its valid ICs
are too few for the lag count, `constant_ic` or `zero_se` when its ICs do not vary, and, when it
has no valid IC at all, the commonest reason among its timestamps, such as `insufficient_assets`.

## Regimes

Pass `regimes`, a Series with a label for each timestamp, to average the cross-sectional rank IC
within each label: high and low volatility, trending and ranging markets, before and after a rule
change. The cells and their standard errors are those of the calendar, one cell per label, and a
timestamp without a label is in no cell.

For a description of the sample, any labelling will do, including one drawn with hindsight. To
act on a regime, the label must be known at the timestamp, computed from data up to it. A regime
defined by what happened next, such as the months that later turned out volatile, describes the
outcome and cannot tell you when to use the signal.

A regime that occurs in a few long runs carries little information about how the IC behaves in
that regime in general. Its standard error measures the noise of the IC around its mean within
the observed runs, not how much a new run of the same regime might differ; three volatile episodes
are three observations of "volatile", however many bars they span.

## Price data

The price-data table describes each asset's prices over the evaluation window in bars: how many
bars have a price, the share without one, the share of priced bars whose price equals the previous
priced bar's, the longest run of such unchanged prices and the longest gap between the first and
last price. It has no inference.

Thinly traded assets keep their last price when nothing trades. Their returns are then zero for a
while and jump when trading resumes, and a score built from past prices can appear to predict
that catch-up: the non-synchronous trading effect of [Lo and MacKinlay (1990)][lo-mackinlay].
Gaps remove labels instead, because a return needs an unbroken run of prices (see
[bars and the evaluation window](methodology.md#bars-and-the-evaluation-window)). Assets with
many stale or missing prices deserve a look before the IC is trusted; to see their part in it, put
them in a group of their own.

A priced bar is stale when its price equals the previous priced bar's, even across a gap. A gap
neither ends nor extends a run of unchanged prices: the run counts priced bars only. Bars before
the first price or after the last are missing but form no gap; `first_priced` and `last_priced`
show them. An asset needs two priced bars for `stale_fraction` and one for the run lengths, and
its `status` says which: `valid`, `single_price` or `no_prices`.

## References

- Newey, W. K. and West, K. D. (1987). [A Simple, Positive Semi-Definite, Heteroskedasticity and
  Autocorrelation Consistent Covariance Matrix][nw]. *Econometrica*, 55(3), 703–708. The standard
  error of the calendar, group and regime means.
- Lo, A. W. and MacKinlay, A. C. (1990). [An Econometric Analysis of Nonsynchronous
  Trading][lo-mackinlay]. *Journal of Econometrics*, 45(1–2), 181–211. How stale prices create
  spurious predictability.

[nw]: https://doi.org/10.2307/1913610
[lo-mackinlay]: https://doi.org/10.1016/0304-4076(90)90098-E
