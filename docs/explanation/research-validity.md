# Trials, selection and the holdout

A confidence interval describes uncertainty for a specified analysis. Choosing that analysis
because it performed best introduces another source of error. Alphatonic's `Study` records trials
and enforces a chronological boundary, but the researcher still determines which hypotheses,
data and comparisons belong to the investigation.

## Selection changes the question

Suppose many signals have no predictive association. Their estimated ICs will nevertheless differ
because the sample is finite. Choosing the largest observed IC favours both skill, if present,
and favourable estimation error. Optimising an evaluation criterion can therefore overfit it, as
[Cawley and Talbot (2010)][cawley] demonstrate for model selection. Their experiments concern
machine learning rather than financial IC, but the distinction between model fitting and
selection on a noisy criterion applies here too.

In factor research, [Harvey, Liu and Zhu (2016)][hlz] study how extensive testing changes
significance thresholds. Their findings motivate recording the search that produced a signal.
Their numerical thresholds are specific to their analysis; alphatonic does not impose a universal
t-statistic cutoff of 3.

## What the study adjustment means

A study counts every saved evaluation with the same family name, across parameter variants and
both in-sample and holdout evaluations. Repeating a variant creates another trial. The board
adjusts each displayed p-value $p$ using

$$
p_{\mathrm{adjusted}}=\min(1,mp),
$$

where $m$ is the recorded family trial count. This is the single-step Bonferroni rule described
by [Harvey, Liu and Zhu (2016, §3.4.1)][hlz]. For a fixed family of $m$ hypotheses with valid
individual p-values, the union bound gives

$$
\Pr(\text{at least one false rejection})
\leq \sum_{j\in\mathcal H_0}\Pr(p_j\leq\alpha/m)
\leq |\mathcal H_0|\,\alpha/m\leq\alpha,
$$

where $\mathcal H_0$ is the set of true nulls and $\alpha$ is the chosen family-wise error level.
No independence between tests is required. For example, a p-value of 0.003 becomes 0.06 after
20 trials. Correlated variants can make the rule conservative, but do not justify ignoring trials.

The adjustment does not estimate the probability that a signal is false. It also does not repair
miscalibrated input p-values, optimistic effect estimates or selection of the family after seeing
the results. Confidence intervals and ICs remain the individual trial's estimates; the study does
not construct simultaneous or selection-adjusted intervals.

### What the count leaves out

The board applies the trial count separately to the cross-sectional rank, time-series rank and
time-series cosine p-values. It does not expand the count for choosing among these metrics,
horizons, asset subsets or date ranges. If a fixed search compares all three metrics over $H$
horizons in $m$ trials, there are up to $3Hm$ tests to include in a corresponding Bonferroni
family. The board's `p × trials` covers only the $m$ multiplier.

Variants run outside the study are invisible. So are abandoned ideas that influenced the final
design without becoming saved evaluations. A family name groups records; it does not discover
which signals test the same research question. Grouping only unsuccessful trials separately would
understate the search behind the selected result.

An adaptive search creates a further problem: each new hypothesis can depend on earlier results
from the same data. Multiplying by the number of recorded trials does not, by itself, establish
the individual p-values' validity under that selection process. A complete trial log makes the
process inspectable; it is not an adaptive-inference procedure.

## What the chronological boundary protects

For a holdout boundary $b$, an in-sample evaluation uses scores before $b$ and only labels whose
endpoints are also before $b$. A score just before the boundary cannot borrow a future holdout
price for its return. Holdout scores start at or after $b$. Past prices may warm up the holdout's
volatility estimate because those prices were already available at the score timestamp.

These rules constrain evaluation inputs, not their provenance. A model trained on the full
history, a full-sample scaling transform or revised data unavailable at the original timestamp
can already contain future information when passed to `evaluate()`. For fitted signals, training
labels must also finish before the relevant validation boundary. A chronological split of score
timestamps alone is insufficient when those training labels extend beyond the split.

The caller controls the training procedure and data snapshots. Alphatonic neither retrains models
inside each window nor implements cross-validation, purging or embargo schedules. Its
[input guide](../how-to/prepare-inputs.md) covers data preparation; the
[study guide](../how-to/run-a-study.md) covers the enforced boundary.

### What the causality check can and cannot see

`check_causal` ([how to use it](../how-to/prepare-inputs.md#check-a-factor-for-look-ahead))
treats a factor as a function of the history it is given. If the score at each bar depends only
on that bar and earlier ones, removing the bars from a cut $c$ on cannot change any score before
$c$. The check computes the factor from all the bars and from the first $c$, and compares every
score before $c$, not only the last, so it finds reading ahead over any distance across the cut
at no extra cost. A score that reads $k$ bars ahead changes at the $k$ bars before each cut. A
statistic of the whole sample, such as a full-sample mean, a z-score or a fitted scaling,
changes every score from the first bar on. Backward filling and interpolation read later values
too, and so does a factor that picks its assets by whether they still have a price on the last
row.

The comparison covers only its cuts. A factor that reads ahead at a few bars only, such as one that
uses each earnings figure a few bars before its announcement, fails only when a cut falls between
such a bar and the announcement, so add cuts where such a dependence could sit. A factor that
draws random numbers must seed them, or its scores differ from call to call and the check fails
for that reason.

The check removes rows of the data it is given; it cannot remove what those rows already hold.
These pass it: fundamentals stored with restated values at their original dates; a universe chosen
from today's constituents (survivorship); prices back-adjusted for corporate actions that had not
yet happened (harmless for returns, not for a filter on the price level); and a model or
parameters fitted on the whole history and then applied inside the factor. So does information
the factor loads from elsewhere, such as a file or a database queried by date, because cutting
the data does not cut that source. Point-in-time data, which hold each value as it was known at
the time, remove the first three. Fitting the model inside the factor, from the rows it is given,
brings the fourth within reach of the check: a fit on all of those rows then fails it, while a
model refitted at each bar from the rows up to that bar passes.

#### Lookback

Given a lookback $L$, the check also computes the factor from the $L$ bars before each cut alone
and compares the score at the last of them, the only one that has all $L$ bars. A rolling window
of $L$ bars passes, and so does a 20-bar momentum with $L = 21$, because it reads the price 20
bars back as well as the current one. An expanding mean fails: it averages every bar since the
start.

An exponentially weighted mean has no finite lookback. With smoothing $\alpha$ (pandas' `span`
$s$ gives $\alpha = 2/(s+1)$), a value $k$ bars back has weight $(1-\alpha)^k$. Let $m$ be the
mean over the whole history, $m_L$ the mean over the last $L$ bars, $W$ the total weight, and
$W_{\geq L}$ and $\bar x_{\geq L}$ the weight and weighted mean of the bars at least $L$ back.
Then

$$
m-m_L=\frac{W_{\geq L}}{W}\left(\bar x_{\geq L}-m_L\right),
\qquad
\frac{W_{\geq L}}{W}\leq(1-\alpha)^L,
$$

so the difference is at most $(1-\alpha)^L$ times the range of the values. It is not rounding
error: the score does depend on older bars, and the lookback check passes once that dependence is
below the tolerance. With the default `rtol` of $10^{-9}$, and values whose range is comparable
to the score, that takes $(1-\alpha)^L\lesssim 10^{-9}$, or $L\gtrsim\ln(10^9)/(-\ln(1-\alpha))$,
which is at most $20.7/\alpha\approx 10.4\,(s+1)$: 104 bars for a span of 10 and 622 for a span
of 60. With pandas' `adjust=False` the bound is $(1-\alpha)^{L-1}$ times the range. A larger
`rtol` states how much influence of older bars you accept.

## Why repeated holdout use matters

A holdout evaluates a choice made without its outcomes. Once a holdout result changes the signal,
target, horizon or eligibility rules, that sample has informed the next choice. Recording the
next evaluation as another holdout use makes this visible, but does not restore independence
from the selection process.

[Dwork et al. (2015)][dwork] study this failure under adaptive data reuse and develop procedures
that restrict how information is released from a holdout. Alphatonic does not implement those
procedures. An ordinary study exposes results directly; it is not a reusable-holdout algorithm.
For a final confirmatory assessment, reserve data that have not guided the specification and
record the decision rule before inspecting them.

## Missingness and the research population

The complete pairs in an evaluation need not represent the intended universe. If missing returns
concentrate around suspensions or distress, the measured association describes a selected sample.
A universe that excludes delisted assets can similarly favour survivors. Pair coverage measures
availability against the supplied price grid, not against a historical universe.

Keeping gaps on the grid preserves lag meaning; it does not correct selection caused by those
gaps. Neither a dependence-aware standard error nor a trial-count adjustment repairs this
population mismatch. Record the universe and data availability rules alongside the evaluation.

## Interpret evidence in context

The [ASA statement (2016)][asa] distinguishes a p-value from both an effect size and the
probability that a hypothesis is true. In alphatonic, a small p-value can accompany an IC too
small to matter economically. A large p-value can accompany a wide interval that leaves useful
effects unresolved. Neither threshold crossing establishes a profitable strategy.

Read the IC, its interval, sample coverage and temporal diagnostics together. Record the target,
universe, horizon, selection history and holdout uses alongside them. An association that survives
those checks still needs portfolio construction and execution assumptions to assess economic
value; [the documentation home page](../index.md#what-alphatonic-does) explains that boundary.

## References

- Cawley, G. C. and Talbot, N. L. C. (2010). [On Over-fitting in Model Selection and Subsequent
  Selection Bias in Performance Evaluation][cawley]. *Journal of Machine Learning Research*,
  11, 2079–2107. Selection can overfit a noisy performance criterion.
- Harvey, C. R., Liu, Y. and Zhu, H. (2016). [… and the Cross-Section of Expected Returns][hlz].
  *The Review of Financial Studies*, 29(1), 5–68. Multiple-testing families, Bonferroni and the
  consequences of unobserved tests in factor research.
- Dwork, C., Feldman, V., Hardt, M., Pitassi, T., Reingold, O. and Roth, A. (2015).
  [Generalization in Adaptive Data Analysis and Holdout Reuse][dwork]. arXiv:1506.02629.
  Adaptive reuse and protected holdout mechanisms; these are not implemented by `Study`.
- American Statistical Association (2016). [Statement on Statistical Significance and
  P-Values: six principles][asa]. Interpretation of p-values, effect size and full reporting.

[cawley]: https://jmlr.org/papers/v11/cawley10a.html
[hlz]: https://people.duke.edu/~charvey/Research/Published_Papers/P118_and_the_cross.PDF
[dwork]: https://arxiv.org/abs/1506.02629
[asa]: https://www.amstat.org/asa/files/pdfs/p-valuestatement.pdf
