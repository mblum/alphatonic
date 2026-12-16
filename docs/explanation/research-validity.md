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
both in-sample and holdout evaluations. Repeating a variant creates another trial. A trial offers
more than one p-value, though: one for each of its horizons and each of the three tests (the
cross-sectional rank IC, the time-series rank IC and the time-series cosine IC). A researcher who
reads them all and reports the best has made all of those comparisons, and in practice trials are
ranked at whichever horizon looks best. So the board counts them. For a trial with $H$ horizons
in a family of $m$ trials, it adjusts each displayed p-value $p$ using

$$
p_{\mathrm{adjusted}}=\min(1,c\,p),\qquad c=3Hm,
$$

where $c$ is the board's `comparisons` column. This is the single-step Bonferroni rule described
by [Harvey, Liu and Zhu (2016, §3.4.1)][hlz], and earlier by [Dunn (1961)][dunn], applied to the
family's cells, each a trial, a horizon and a test. A cell $j$ is claimed when
$p_j\leq\alpha/c_j$, and the union bound gives

$$
\Pr(\text{at least one false claim})
\leq \sum_{j\in\mathcal H_0}\Pr(p_j\leq\alpha/c_j)
\leq \alpha\sum_{j}\frac{1}{c_j}=\alpha\sum_{i=1}^{m}\frac{3H_i}{3H_im}=\alpha,
$$

where $\mathcal H_0$ is the set of true nulls, $\alpha$ is the chosen family-wise error level and
trial $i$ has $H_i$ horizons. No independence between tests is required, and trials with
different numbers of horizons each get an equal share of $\alpha$. For example, in a family of 20
trials that each evaluate one horizon, a p-value of 0.003 becomes 0.18. Correlated variants,
neighbouring horizons and related tests make the rule conservative, but do not justify ignoring
them.

### A primary test chosen in advance

The count is large because nothing was chosen before the results were seen. A researcher who
commits to one horizon and one test before a family's first trial, its primary test
(`Study.declare`), does not choose that cell by looking: each trial offers one primary p-value, and
the family $m$. The board multiplies the primary p-value by $m$ alone, so in the example above
0.003 becomes 0.06.

The other cells stay open, but they cannot also have a share of $\alpha$ of their own. If each
primary cell were tested at $\alpha/m$ and each other cell at $\alpha/(3H_im)$ besides, the bound
would add up to as much as $(2-1/(3H))\alpha$ for trials of $H$ horizons: a researcher whose
primary test failed could still claim the best of the rest. Instead, each trial's share
$\alpha/m$ goes to its primary test first, and the trial's other cells use it only once the
primary test is rejected. This is a fixed-sequence, or gatekeeping, rule, a simple case of the
graphical procedures of [Bretz et al. (2009)][bretz]. For the other cells of a trial whose primary
p-value is $p_0$, the board shows

$$
p_{\mathrm{adjusted}}=\max\bigl(\min(1,m\,p_0),\,\min(1,c\,p)\bigr).
$$

A false claim on another cell of trial $i$ needs its primary test rejected too. If that primary
null is true, a false claim was made on it already; if it is false, the trial's other cells are
tested at $\alpha/(3H_im)$ each. Either way the union bound gives

$$
\Pr(\text{at least one false claim})
\leq \sum_{i:\,\text{primary null}}\frac{\alpha}{m}
+\sum_{i:\,\text{primary not null}}\frac{(3H_i-1)\,\alpha}{3H_im}
\leq\alpha.
$$

Declaring has a price: another cell of a trial whose primary test failed cannot be claimed,
however small its p-value, and a trial whose primary p-value is missing has no adjusted p-value at
all. A researcher who wants to keep every cell open on equal terms should not declare. The
declaration must come before the family's first trial, and every trial of the family must
evaluate its horizon, so that the choice is made without results and every trial has a primary
p-value. A declaration is never replaced; a new choice needs a new family.

The test suite checks the claim by simulation: families of four trials and 24 cells, whose
p-values are independent or correlated, are read at every horizon, and the share of families with
at least one false claim stays below the binomial bound for a rate of 0.05, with or without a
declaration. The same experiment finds the ungated rule's error rate near 0.09.

The adjustment does not estimate the probability that a signal is false. It also does not repair
miscalibrated input p-values, optimistic effect estimates or selection of the family after seeing
the results. Confidence intervals and ICs remain the individual trial's estimates; the study does
not construct simultaneous or selection-adjusted intervals.

### What the count leaves out

The comparisons cover the horizons and the three tests that each saved trial evaluated. A choice
among asset subsets, date ranges, targets or other options counts only as far as each option was
evaluated as a trial of the family; options compared outside the study are not counted. The count
includes all three tests even where a trial could not compute one, which errs on the safe side.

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
- Dunn, O. J. (1961). [Multiple Comparisons Among Means][dunn]. *Journal of the American
  Statistical Association*, 56(293), 52–64. The Bonferroni inequality as a multiple-comparison
  method.
- Bretz, F., Maurer, W., Brannath, W. and Posch, M. (2009). [A graphical approach to sequentially
  rejective multiple test procedures][bretz]. *Statistics in Medicine*, 28(4), 586–604. Passing a
  hypothesis's share of the error level on once it is rejected, which includes fixed-sequence and
  gatekeeping rules.
- Dwork, C., Feldman, V., Hardt, M., Pitassi, T., Reingold, O. and Roth, A. (2015).
  [Generalization in Adaptive Data Analysis and Holdout Reuse][dwork]. arXiv:1506.02629.
  Adaptive reuse and protected holdout mechanisms; these are not implemented by `Study`.
- American Statistical Association (2016). [Statement on Statistical Significance and
  P-Values: six principles][asa]. Interpretation of p-values, effect size and full reporting.

[cawley]: https://jmlr.org/papers/v11/cawley10a.html
[hlz]: https://people.duke.edu/~charvey/Research/Published_Papers/P118_and_the_cross.PDF
[dunn]: https://doi.org/10.1080/01621459.1961.10482090
[bretz]: https://doi.org/10.1002/sim.3495
[dwork]: https://arxiv.org/abs/1506.02629
[asa]: https://www.amstat.org/asa/files/pdfs/p-valuestatement.pdf
