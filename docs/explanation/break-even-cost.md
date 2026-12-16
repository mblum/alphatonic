# Break-even cost

An IC says whether scores and later returns move together. It does not say whether that edge is
large enough to pay for trading on it. The break-even cost answers a narrower question: if the
scores are turned into positions by a stated rule, how much could each unit of notional traded
cost before the book's gross return is used up?

`result.break_even` reports it for two rules, one for each analysis. It is a diagnostic under
those rules, not a profit and loss. alphatonic does not model costs, market impact, financing or
funding, and does not simulate a strategy. For the columns, see [results and
metrics](../reference/results.md#break-even-cost); to use the numbers, see [read the break-even
cost](../how-to/read-break-even-cost.md).

## The two sizing conventions

A **cohort** is the set of positions formed from the scores of one bar. Its members are the
entries the IC pairs at that horizon: a finite score and a finite label.

**Cross-section: rank weights.** Within a bar, the members are ranked by score, giving ranks
$q_{t,i}$ (tied scores share their average rank), and weighted by their distance from the mean
rank:

$$
w_{t,i} = \frac{q_{t,i} - \bar q_t}{\sum_j \lvert q_{t,j} - \bar q_t \rvert}.
$$

The weights sum to zero, so the cohort is long as much as it is short, and their absolute values
sum to one, so its gross exposure is one unit of capital. Only the order of the scores matters.
A bar with fewer than `min_assets` members, or whose members all have the same score, forms no
cohort.

**Time series: volatility-targeted positions.** Each asset holds its score divided by the ex-ante
volatility of a one-bar return,

$$
p_{t,i} = \frac{s_{t,i}}{\hat\sigma_{t,i}},
$$

the estimate that [volatility-scaled targets](targets-and-scaling.md#volatility-scaled-targets)
use (`vol_span`, `vol_min_bars`). An entry without an estimate is not a member. Scaling positions
by volatility follows [Moskowitz, Ooi and Pedersen (2012)][tsmom] and
[Lim, Zohren and Roberts (2019, §III)][lim]. Positions are in units of the score per unit of
return volatility; no target volatility or leverage is applied, because the break-even cost does
not depend on either (see [scale](#scale)).

## Overlapping cohorts

A label at horizon $h$ is a return over $h$ bars, so a book that holds each cohort for $h$ bars
earns, bar by bar, the returns that make up the cohort's labels. Following [Jegadeesh and Titman
(1993)][jt], the book at bar $t$ holds $1/h$ of each of the last $h$ cohorts:

$$
W_{t,i} = \frac{1}{h} \sum_{k=0}^{h-1} w_{t-k,i},
$$

with $p$ in place of $w$ for the time series. A bar without a cohort contributes zero; its share
is not given to the others. With $h = 1$ the book is the latest cohort.

The book earns the one-bar return $r_{t,i}$ that starts `delay` bars after $t$, the first bar of
the bar-$t$ label, and trades whatever takes it from $W_{t-1}$ to $W_t$:

$$
g_t = \sum_i W_{t,i}\, r_{t,i}, \qquad
\tau_t = \sum_i \lvert W_{t,i} - W_{t-1,i} \rvert = \frac{1}{h} \sum_i \lvert w_{t,i} - w_{t-h,i} \rvert .
$$

The second form of $\tau_t$ holds because consecutive books share $h - 1$ cohorts: each bar adds
the newest and drops the oldest. Longer horizons therefore trade less per bar, but hold older
scores.

The **break-even cost** is the gross return per unit of notional traded,

$$
c^* = \frac{\sum_t g_t}{\sum_t \tau_t},
$$

stored in basis points (`break_even_bps`). Charging a cost of $c$ per unit traded leaves
$\sum_t (g_t - c\,\tau_t)$, which is zero at $c = c^*$, positive below it and negative above it.

## Comparing it with your costs

$\tau_t$ counts every unit bought and every unit sold, so $c^*$ is a cost per unit traded on one
side of a trade. Compare it with what one side costs you: about half the bid–ask spread, plus
commissions and fees. That is the linear term of the transaction-cost model of
[Boyd et al. (2017, §2.3)][boyd]. Their model adds a market-impact term that grows faster than
linearly with the size of the trade, which a single break-even number cannot capture.

A break-even cost above your cost per unit says that, under these conventions and before
everything listed below, the gross return would pay for the trading. Ask for a wide margin: the
same book traded at twice the size costs more than twice as much once impact is counted, and each
item below adds cost or risk that the number leaves out.

## What it leaves out

- **Market impact.** The cost per unit grows with the size of a trade relative to the volume
  traded; $c^*$ is a cost per unit at any size.
- **Variation in spreads.** One number is compared with one cost, but spreads differ between assets
  and widen in volatile periods. If the book trades most where trading is expensive, its cost per
  unit is higher than the average.
- **Financing and funding.** Borrowing to sell short, interest on cash and margin, and the funding
  of the long side are not charged. A book that is long as much as it is short still needs
  capital.
- **Drift between rebalances.** Positions return to their targets every bar. A real book's
  holdings drift with prices between trades, and reversing that drift trades up to
  $\sum_i \lvert W_{t-1,i}\, r_{t-1,i} \rvert$ more per bar. This matters most for slow books,
  whose turnover is small.
- **Assets that stop trading.** Membership follows the IC's pairs, which need a label: an entry
  whose prices end within the horizon is not a member of that cohort. The break-even cost and the
  IC describe the same pairs, but a book formed at $t$ could not know which assets will stop
  trading, and the loss on a position in an asset that is delisted is not counted.
- **Risk, capacity and constraints.** Leverage, position limits, borrow availability and capacity
  are not considered.

## Which bars count

A bar counts when its book and the book before it consist of cohorts formed inside the window
whose labels end inside it: bars $h$ through $T - 1 - \text{delay} - h$ of a grid of $T$ bars, so
`n_bars` is at most $T - \text{delay} - 2h$. Starting earlier would count building the first book
as turnover; ending later would hold cohorts whose labels, and so whose members, are not known.

`n_held` counts the bars on which the book holds anything. A bar on which it holds nothing still
counts: it earns nothing, and the trades that empty the book and fill it again are turnover. A bar
on which a held asset has no finite one-bar return is left out of its row, and out of the pooled
time-series row; if that leaves no bar with a holding the status is `missing_returns`.

## Negative and undefined values

A negative break-even cost means the gross return is negative: under this convention and horizon
the book loses money before costs, and would lose more at any positive cost. It is reported as it
is rather than as `NaN` or zero, because the sign is information. A score whose sign is the wrong
way round gives the same break-even cost with the opposite sign, since negating the scores negates
the gross return and leaves the turnover unchanged.

The break-even cost is `NaN`, with a `status` that says why, when no bar counts (`no_bars`), the
cross-section never forms a cohort (`insufficient_assets` or `constant_signal`), an asset never
holds a position (`no_signal`, `no_volatility` or `zero_signal`; `no_position` for the pooled time
series), a held asset never has a one-bar return (`missing_returns`), or the book never trades
(`zero_turnover`, which keeps the means and the test). It is never zero in place of a missing
value.

## Scale

The cross-sectional weights depend only on the order of the scores, so any strictly increasing
transformation of the scores leaves that row unchanged.

The time-series row is free of the scale of the scores. Multiplying every score by $a > 0$
multiplies every position, every $g_t$ and every $\tau_t$ by $a$, so $c^*$ is unchanged. The means
`mean_gross_return`, `mean_turnover` and `mean_exposure` are in position units and scale with
$a$; divide the first two by `mean_exposure` to compare them between signals, as the tearsheet
does. Multiplying each asset's scores by a positive factor of its own leaves each asset's
break-even cost unchanged.

The pooled time-series row adds the gross returns and the turnover of all assets:

$$
c^*_{\text{pooled}} = \frac{\sum_i \sum_t g_{t,i}}{\sum_i \sum_t \tau_{t,i}}
= \sum_i \frac{T_i}{\sum_j T_j}\, c^*_i, \qquad T_i = \sum_t \tau_{t,i},
$$

an average of the assets' break-even costs weighted by the notional each one trades. It is the
break-even cost of trading all assets together with these positions. Assets with low volatility
or large scores hold more notional and weigh more; rescaling one asset's scores changes its
weight, though not its own break-even cost.

## Uncertainty

`hac_z` tests whether the mean gross return per bar is zero, with a Newey–West standard error
(see [dependence and uncertainty](inference.md#cross-sectional-mean-neweywest)) and the same lag
rule as the cross-sectional summary: $\max(h - 1, L)$ lags. Consecutive books share $h - 1$
cohorts, so their returns are dependent at least that far. The p-value is two-sided, from the
normal distribution. The test is about the gross return, not about whether $c^*$ exceeds your
cost. Turnover usually varies much less from bar to bar than the gross return, so the
uncertainty of $c^*$ comes mostly from the numerator: a break-even cost whose gross return has a
small $z$ is not distinguishable from zero.

The test is checked by simulation: with persistent scores that do not predict returns, and returns
with a common shock and clustered volatility, it rejects at close to the nominal 5% rate at
horizons of 1 to 20 bars (see [what the repository
validates](inference.md#what-the-repository-validates)). That design does not cover heavy tails,
gaps or fitted signals.

## Relation to signal persistence

[Normalised change](signal-persistence.md#time-series-signal-changes) describes how scores move;
the time-series turnover describes how volatility-targeted positions move. At $h = 1$ with
constant volatility, an asset's turnover per unit of exposure,

$$
\frac{\sum_t \lvert p_t - p_{t-1} \rvert}{\sum_t \lvert p_t \rvert},
$$

and its lag-1 normalised change are nearly the same ratio; they differ only in the bars each one
uses. For scores that follow a Gaussian first-order autoregression with coefficient $\phi$,
both are close to $\sqrt{2(1 - \phi)}$. With an estimated volatility, positions also move when
the estimate does, which the normalised change does not see; this is why [score changes are not
turnover](signal-persistence.md#why-score-changes-are-not-turnover).

## References

- Jegadeesh, N. and Titman, S. (1993). [Returns to Buying Winners and Selling Losers: Implications
  for Stock Market Efficiency][jt]. *The Journal of Finance*, 48(1), 65–91. Overlapping holding
  periods.
- Moskowitz, T. J., Ooi, Y. H. and Pedersen, L. H. (2012). [Time Series Momentum][tsmom].
  *Journal of Financial Economics*, 104(2), 228–250. Positions scaled by ex-ante volatility.
- Lim, B., Zohren, S. and Roberts, S. (2019). [Enhancing Time Series Momentum Strategies Using
  Deep Neural Networks][lim]. arXiv:1904.04912, revision 3 (2020). §III defines volatility-scaled
  positions; §VI charges a cost per unit of change in them.
- Boyd, S., Busseti, E., Diamond, S., Kahn, R. N., Koh, K., Nystrup, P. and Speth, J. (2017).
  [Multi-Period Trading via Convex Optimization][boyd]. *Foundations and Trends in Optimization*,
  3(1), 1–76, §2.3.

[jt]: https://doi.org/10.1111/j.1540-6261.1993.tb04702.x
[tsmom]: https://doi.org/10.1016/j.jfineco.2011.11.003
[lim]: https://arxiv.org/html/1904.04912v3
[boyd]: https://web.stanford.edu/~boyd/papers/pdf/cvx_portfolio.pdf
