# Targets, scaling and the cosine IC

A score can answer two different questions: do higher scores accompany higher subsequent targets,
and would its average direction have benefited from the asset's return? Spearman and Pearson
address the first question. Cosine also includes the second.

alphatonic reports all three for time series. It uses raw returns by default in the cross-section
and volatility-scaled returns in time series, and can remove a benchmark's part of each return
first. This page explains how the target and score scale determine what an association means. See
[configure an evaluation](../how-to/configure-evaluation.md#choose-the-target) to change them.

## Timing and average exposure

[Spearman (1904)][spearman] measures association through ranks. Pearson measures linear association
after subtracting the means. Adding a constant to every score changes neither correlation.
A signal that is always long therefore receives
no extra credit just because the asset rose over the sample.

Cosine keeps the means. For scores `s` and targets `r`, it is:

$$
\text{cosine} = \frac{\operatorname{mean}(s r)}{\operatorname{rms}(s)\,\operatorname{rms}(r)}
$$

Here `rms` means root mean square. Adding a constant to the scores can change cosine because it
changes the signal's average position. Multiplying every score by the same positive constant leaves
it unchanged.

The numerator splits into covariance and the product of the means:

$$
\text{cosine} = \underbrace{\frac{\operatorname{cov}(s, r)}{\operatorname{rms}(s)\,\operatorname{rms}(r)}}_{\text{timing}}
+ \underbrace{\frac{\bar s\,\bar r}{\operatorname{rms}(s)\,\operatorname{rms}(r)}}_{\text{static}}
$$

These use population moments over valid pairs. The timing part reflects how scores and targets vary
together. The static part reflects the average score and average target. Both are signed, and they
sum to cosine. They are not percentages of portfolio profit. This decomposition follows directly
from the identity $E[sr]=\operatorname{cov}(s,r)+E[s]E[r]$, where $E$ here denotes the average over
valid sample pairs; it does not require a model of returns.
For varying scores and targets, the timing component is Pearson IC multiplied by `sd/rms`
for scores and targets. Alphatonic
reports the components as `ic_timing` and `ic_static`; `long_fraction` is the share of valid pairs
with a positive score.

The means describe realised sample exposure and targets, not a separately estimated risk premium.

For example, a constant positive score on an asset with a positive average target has a positive
cosine, all of it static. Spearman and Pearson report `constant_signal` because the score never
varies. Cosine is undefined if all paired scores (`zero_signal`) or all paired targets
(`zero_returns`) are zero. The [sample-size and coverage requirements](methodology.md#time-series-evaluation)
still apply.

### Cosine is not a Sharpe ratio

If `x = s · r` is a hypothetical excess payoff, its per-bar Sharpe ratio is `mean(x) / sd(x)`.
Cosine has the same numerator but divides by `rms(s) · rms(r)`. Those denominators need not be
equal. They can
be close when the mean payoff is small and squared scores and squared targets have little
dependence. Using population moments, the exact relationship behind that comparison is

$$
\operatorname{var}(sr)=E[s^2]E[r^2]+\operatorname{cov}(s^2,r^2)-E[sr]^2.
$$

The last two terms explain why the denominators can differ, even when the cosine is defined.
[Lo (2002)][lo] studies Sharpe-ratio inference and shows why serial dependence matters for time
aggregation. Alphatonic's ICIR and cosine are not the Sharpe estimator studied there.

That approximation is not a trading result. Overlapping multi-bar labels, changing exposure,
execution and costs require separate accounting. Do not annualise cosine or read it as a strategy
Sharpe ratio. The [simulation script](targets_and_scaling.py) explores examples where the measures
are close; it does not establish a general identity.

### Why cosine is absent from the cross-section

Cross-sectional IC compares assets at one timestamp. Shifting every score by the same amount should
not change that comparison. Cosine would change, and it would also respond to the market's common
direction. Spearman and Pearson avoid those effects by centring their inputs. If both scores and
targets are centred, cosine equals Pearson.

## Volatility-scaled targets

Each analysis builds its target from the [forward-return label](methodology.md#forward-return-labels):

| `target` | Value | Default for |
| --- | --- | --- |
| `return` | The forward-return label | Cross-section (`target`) |
| `vol_scaled` | The label divided by estimated horizon volatility | Time series (`time_series.target`) |
| `residual` | The label minus the ex-ante beta times the benchmark's return over the same bars | |
| `residual_vol_scaled` | The residual divided by the residual's estimated horizon volatility | |

The last two are explained under [residual targets](#residual-targets).

A raw return of 2% means something different for a quiet asset than for a volatile one. A
volatility-scaled target measures the return relative to estimated risk:

$$
\text{target}_t = \frac{\text{forward return}_t}{\text{volatility}_t \sqrt{\text{horizon}}}
$$

Volatility scaling also appears in trading research. [Lim, Zohren and Roberts (2019, §III)][lim]
use signals multiplied by inverse ex-ante volatility and estimate volatility with a 60-day
exponentially weighted standard deviation. This motivates expressing a target in risk units;
it does not transfer their strategy results to an IC evaluation. Alphatonic's span is in bars,
so 60 hourly bars and 60 daily bars encode different histories.

The volatility estimate is the exponentially weighted standard deviation of one-bar returns, with
a `vol_span` of 60 bars by default. It includes the return ending at the score's timestamp and can
use prices before the evaluation window. It never uses future prices. A missing or zero estimate
produces a missing target; [the next section](#when-there-is-no-estimate) says when the estimate is
missing. `Evaluation.volatility` holds the estimate on the evaluation grid. Scaling can reduce the
influence of volatile periods, but does not eliminate outliers or errors in the volatility estimate.
[Extreme returns](#extreme-returns) enter the estimate limited.

The square-root adjustment makes horizons more comparable when variance grows roughly in proportion
to the horizon. It does not guarantee unit variance. Volatility clustering, serial correlation and
estimation error can all affect the scale. For a stationary one-bar return $R_t$ with variance
$\gamma_0$ and lag-$k$ autocovariance $\gamma_k$,

$$
\operatorname{var}\left(\sum_{j=1}^{h}R_{t+j}\right)
=h\gamma_0+2\sum_{k=1}^{h-1}(h-k)\gamma_k.
$$

The square-root rule drops the autocovariance terms. This identity is exact for a sum, as in
[Lo (2002, equations 16–19)][lo]; alphatonic's price-ratio simple return compounds one-bar returns,
so using the sum adds an approximation. Neither volatility normalisation nor the horizon factor
makes the resulting target independent over time.

Time-series IC uses this target by default so large raw returns in volatile periods have less
influence. The cross-sectional default uses raw returns: it asks whether scores rank the returns
themselves. Choose the target that matches what your score predicts. Neither choice is universally
better.

### Extreme returns

A single extreme return, such as a jump on news, a bad tick or an unadjusted split, would
dominate the estimate: a move of 30 standard deviations multiplies it by more than five, and it
is still twice too high 60 bars later. Every target in that stretch would be divided by a
volatility the asset does not have.

Each return therefore enters the estimate limited to five times the estimate of the bar before,
which is computed from the returns as they are. The limit is known before the return happens, so
it uses no future information. A return of 30 standard deviations then raises the estimate by
about a third, and 60 bars later about 6% of that is left. Because the limit follows the unlimited
estimate, it rises as fast as volatility does when a calmer period ends, and cannot hold the
estimate down.

The limit has a cost. Returns with heavy tails exceed five standard deviations now and then
without being errors, and limiting them lowers the estimate slightly. In the calibration
experiment of `tests/statistical/test_calibration.py` the median estimate is 0.96 of the true
volatility for Student t returns with 5 degrees of freedom and 0.87 with 3 degrees, against 0.97
and 0.89 without the limit. With one return in a thousand replaced by a move of 30 standard
deviations, 0.3% to 0.4% of the estimates exceed twice the truth, against about 7% without the
limit. Normal returns are never limited in practice.

Only the estimate is limited. The forward return in the numerator is not, so the target of the
extreme bar itself stays extreme; Spearman is the measure that is robust to it. The limit is not
an option of `evaluate`; `bar_volatility(prices, clip=None)` gives the estimate without it.

### When there is no estimate

A divisor that is far too small does more harm than a missing target: one inflated target can
decide a Pearson or cosine IC. The weights of the estimate fall with every row, priced or not: a
return `k` rows back has weight `(1 - 2 / (vol_span + 1)) ** k`. Two situations would therefore
produce such a divisor:

- After a long gap, the first new returns hold nearly all the weight, and the standard deviation
  of two or three returns can be close to zero.
- While a price stays unchanged, every zero return pulls the estimate towards zero. An unchanged
  price (a halt, a stale quote, a forward-filled value) says nothing about the size of the next
  move.

The estimate is used only while the returns that moved, those that are finite and not exactly
zero, carry at least the weight of `vol_min_bars` consecutive latest bars. With the defaults (20
and 60) that is 48% of the weight of a complete history. It follows that:

- Without gaps or unchanged prices, the estimate starts after the first `vol_min_bars` returns.
  Supply earlier prices if you want estimates ready at `start`; otherwise the first 20 bars have
  no scaled target under the defaults.
- Across a gap or a run of unchanged prices, the last estimate carries forward for at most 21 bars
  under the defaults, and for fewer if it had just started. A return label still needs an unbroken
  price path, so within a gap this matters only for the first bar after it.
- After a longer gap or run, the estimate returns once enough new returns have moved: 20 of them
  after a long one, fewer after a short one, because the older returns still count for something.
- Zero returns stay in the standard deviation, because an asset that often does not move is less
  volatile. The rule limits their share, so they can lower the estimate to about 0.7 of the
  volatility of the bars that moved (the square root of 48%), and no further.
- Under the defaults there is no estimate for an asset whose price is unchanged in more than
  about half of its recent bars, or that has returns on fewer than about half of the recent rows.

The rule trades targets for reliable ones. The calibration experiment in
`tests/statistical/test_calibration.py` simulates heavy-tailed returns with outages and runs of
unchanged prices. In its hourly-like case (outages of up to 48 bars, unchanged prices for up to
240) about 8% of the labelled bars have no estimate, and fewer than 0.1% of the estimates are below
a third of the true volatility; an estimate that only waits for 20 returns puts about 1% there.

### Bar size

`vol_span` and `vol_min_bars` count bars, so the same values cover different stretches of time.
Sixty daily bars are about three months. Sixty hourly bars are two and a half days of a 24/7
market, or about nine sessions of seven bars. Shorter bars change three things:

- Their returns have heavier tails, so the same span gives a noisier estimate.
- Volatility follows the time of day, and one estimate per asset does not model that. A scaled
  one-bar target varies more in the active hours, and on a session grid the bar that holds the
  overnight move varies most. A horizon of a whole day averages this out. A span of two or three
  days also makes the estimate itself rise and fall with the hour.
- Unchanged prices, and assets that trade on only some rows of a shared grid, are more common, so
  more estimates are missing. The rule compares weights, so a longer span relaxes it: with
  `vol_span=240` and the default `vol_min_bars`, the returns that moved need 15% of the weight of
  a complete history instead of 48%.

A longer span reacts more slowly when volatility changes, which is the price of each of these
remedies. The defaults are a reasonable start for daily and hourly bars alike. Consider a span of
several days of bars for hourly data when prices are often unchanged or assets trade part-time.

## Residual targets

The first question about a crypto signal is whether it is more than bitcoin beta, and about an
equity signal whether it is more than the market. Most crypto assets rise and fall with bitcoin,
and most stocks with their index. A score that only forecasts the benchmark therefore correlates
with every asset's own return over time, more strongly the higher the asset's beta, and its
time-series IC against raw or volatility-scaled returns looks like skill in each asset. In the
calibration experiment below, such a score is significant at 5% in 80% of the samples under the
`return` target. The residual targets take the benchmark's part out of each return first.

### Definition

For a score at row `t`, delay `d` and horizon `h`, with $R_i$ the asset's simple return and $R_b$
the benchmark's over the label's bars,

$$
\text{residual}_t = R_i(t+d \to t+d+h) - \hat\beta_{i,t}\, R_b(t+d \to t+d+h)
$$

The benchmark's return needs the same unbroken path of prices as the asset's: a benchmark price
missing anywhere from `t` through `t + d + h` makes the target missing, as a missing beta does.
Nothing is filled. Pass the benchmark's prices to `evaluate` as `benchmark`, a Series on the rows of
the price table; `Evaluation.beta` holds the estimate on the evaluation grid.

The residual keeps the asset's average return apart from the benchmark (the intercept of the
regression below is not subtracted), so a score that is long assets which outperform their beta
keeps its static [cosine](#timing-and-average-exposure) component.

### The ex-ante beta

$\hat\beta_{i,t}$ is the slope of a weighted least-squares regression, with intercept, of the
asset's one-bar returns on the benchmark's, over the bars up to and including `t`: the
exponentially weighted covariance of the two divided by the exponentially weighted variance of the
benchmark. Only bars on which both returns exist enter, and a bar `k` rows back has weight
$w_k = (1 - 2/(\text{beta\_span} + 1))^k$, as in the volatility estimate. This is the market-model
regression of event studies ([MacKinlay 1997][mackinlay]) with the estimation window replaced by
exponential weights. The estimate uses no price after `t`: a beta fitted over the whole sample would
use returns the researcher could not have known at the score's timestamp.

The weights decide how noisy the estimate is. Exponential weights are worth
$(\sum w_k)^2 / \sum w_k^2 = (1 + \lambda)/(1 - \lambda) = \text{beta\_span}$ independent
observations, where $\lambda = 1 - 2/(\text{beta\_span} + 1)$, so the standard error of the
slope is about $(\sigma_\varepsilon / \sigma_b) / \sqrt{\text{beta\_span}}$, where
$\sigma_\varepsilon$ is the asset's own volatility and $\sigma_b$ the benchmark's. The default span
of 120 bars, twice the volatility's, gives a standard error of about 0.09 when the two volatilities
are equal: an altcoin whose own moves are as large as bitcoin's has its beta known to about ±0.18
at 95%. About half of the weight lies in the latest 42 bars: two months of daily bars, or under two days
of hourly ones. A longer span is more precise and slower to follow a beta that changes.

`beta_min_bars` (40 by default) plays the role of `vol_min_bars`. The estimate is used only while
the bars on which both the asset and the benchmark moved (finite and non-zero returns) carry at
least the weight of `beta_min_bars` consecutive latest bars: 48% of a complete history under the
defaults, the same share as the volatility's rule. Without gaps or unchanged prices the beta starts
after 40 paired returns. Across a gap, or a run of unchanged prices, the last estimate carries
forward for at most 42 bars under the defaults; after a longer one it returns once enough new pairs
have moved. A pair in which either price was unchanged stays in the
estimate but does not count towards the rule. Supply prices from before `start` to have betas at the
first bars of the window.

### Why the residual's own volatility

`residual_vol_scaled` divides the residual by the ex-ante volatility of the asset's one-bar
residual, times $\sqrt{h}$. The one-bar residual of bar `k` is
$e_k = r_{i,k} - \hat\beta_{i,k-1}\, r_{b,k}$, with the beta known before the bar, and its
volatility is estimated exactly as `bar_volatility` estimates a return's: the same span, limit on
extreme values and rule for missing estimates (`vol_span` and `vol_min_bars`).
`Evaluation.residual_volatility` holds it.

The numerator has had the benchmark taken out, so the denominator must measure the same thing. The
asset's total volatility, $\sqrt{\beta^2\sigma_b^2 + \sigma_\varepsilon^2}$, is mostly the
benchmark's for a high-beta asset. It would shrink that asset's residuals, and it would rise and
fall with the benchmark's volatility while the residual does not, so calm markets would weigh more
than turbulent ones for no reason in the residual itself. Divided by its own volatility, the
residual has roughly unit variance at every horizon, asset and period, which is what `vol_scaled`
achieves for raw returns. Its warm-up is the beta's plus the volatility's: about 60 bars under the
defaults.

### The benchmark among the assets

When the benchmark is also one of the assets, its beta is exactly 1 and its residual exactly zero.
Its time-series ICs under `residual` are then undefined, with status `constant_returns` for
Spearman and Pearson and `zero_returns` for the cosine, rather than a correlation with rounding
noise. Under `residual_vol_scaled` its residual has no volatility to estimate, so it has no targets
and its status is `insufficient_pairs`. In the cross-section it is one asset whose residual is
exactly zero; leave it out of the factor if that is not what you want to rank.

### What a residual does not remove

- **Other common factors.** One benchmark is removed. Sector, size, momentum or funding exposures
  stay in the residual, and so does the part of a market move that a single beta does not capture,
  such as a different beta in falling markets.
- **Error in the beta.** The estimate is noisy (see above) and lags a beta that changes. What it
  misses stays in the residual as $(\beta - \hat\beta)\,R_b$. A score that times the benchmark
  earns nothing from it on average, because the error of an ex-ante estimate does not know the
  benchmark's future, but it adds noise to every target.
- **Stale prices.** An asset whose price is not updated when the benchmark moves shows a zero
  return on that bar and a catch-up later, which biases its beta towards zero
  ([Scholes and Williams 1977][scholes-williams]; [Dimson 1979][dimson]). The rule above limits the
  share of unchanged prices but does not correct the bias. Use bars long enough for every asset to
  trade in each.
- **Extreme returns.** Unlike the volatility, the beta does not limit extreme values. One large
  move of an asset on a bar when the benchmark also moved a lot shifts its beta for about a span.

### Calibration

The experiments in `tests/statistical/test_calibration.py` simulate ten assets with betas from 0.5
to 1.5 and their own noise, and a score that predicts only the benchmark's next return (a
correlation of 0.1). Over 1,000 hourly bars the time-series universe test at 5% rejects that score
in 80% of 200 samples under the `return` target, and in 4.0% to 4.5% under `residual` and
`residual_vol_scaled`, for Spearman, Pearson and the cosine. In 2,000 samples it rejects in 4.6%
to 5.1% under the residual targets with one-bar labels and Gaussian returns, and in 4.8% to 5.3%
with overlapping five-bar labels, heavy tails, clustered benchmark volatility and outages, where
the `return` target rejects in 51% to 59%. A score that predicts each asset's own return (a
correlation of 0.05) is found more often under `residual` than under `return`: in 99.7% of the
samples against 90% for Spearman, and in 97% against 70% in the harder regime, because the residual
no longer carries the benchmark's noise. With constant betas and the default span, the mean
estimated beta after 200 bars is within 0.0014 of the truth for Gaussian returns and within 0.003
with heavy tails, clustered benchmark volatility and outages, and the estimates' standard deviation
for Gaussian returns of equal volatility is 0.092, against the 0.091 that $1/\sqrt{120}$ predicts.

## Signal scaling

alphatonic does not rescale scores. A transformation can change what is being evaluated:

| Transformation within a paired sample | Spearman | Pearson | Cosine |
| --- | --- | --- | --- |
| Multiply by one positive constant | Unchanged | Unchanged | Unchanged |
| Add one constant | Unchanged | Unchanged | Can change |
| Strictly increasing transform | Unchanged | Can change | Can change |
| Cap scores or take their sign | Can change: creates ties | Can change | Can change |
| Divide by volatility that varies across observations | Can change | Can change | Can change |

Ranking preserves Spearman when it preserves the same ties. Cross-sectional z-scoring leaves both
cross-sectional correlations unchanged when the scale is nonzero. Cross-sectional ranking preserves
Spearman but can change Pearson. Either transformation can change time-series IC because it changes
the scores differently at different timestamps.

If scores represent positions, give zero a clear meaning and choose their units before interpreting
cosine. The [research-validity explanation](research-validity.md#what-the-chronological-boundary-protects)
covers look-ahead from fitted scaling.

## Why keep Spearman and Pearson?

Cosine includes average exposure; it does not replace a measure of timing. Spearman is useful when
ordering matters more than magnitude. Pearson helps reveal linear relationships and is more
sensitive to large values. Reading them together can expose a result driven by outliers or a few
large scores. Replacing magnitudes by ranks limits the effect of an extreme value's size, but
does not protect against data leakage, selective missingness or a small number of informative
observations. A zero Pearson or Spearman IC also does not rule out every nonlinear relationship.

Kendall's tau is another rank-association measure. alphatonic does not currently report it. The
supported methods and their columns are listed in the [results reference](../reference/results.md).

## References

- Spearman, C. (1904). [The Proof and Measurement of Association between Two Things][spearman].
  *The American Journal of Psychology*, 15(1), 72–101. Rank association.
- Lim, B., Zohren, S. and Roberts, S. (2019). [Enhancing Time Series Momentum Strategies Using
  Deep Neural Networks][lim]. arXiv:1904.04912; linked text is revision 3 (2020).
  §III defines volatility-scaled exposure; §VI examines position changes and costs.
- Lo, A. W. (2002). [The Statistics of Sharpe Ratios][lo]. *Financial Analysts Journal*,
  58(4), 36–52. Sharpe-ratio uncertainty and time aggregation with serial dependence.
- MacKinlay, A. C. (1997). [Event Studies in Economics and Finance][mackinlay]. *Journal of
  Economic Literature*, 35(1), 13–39. Abnormal returns from the market-model regression.
- Scholes, M. and Williams, J. (1977). [Estimating Betas from Nonsynchronous
  Data][scholes-williams]. *Journal of Financial Economics*, 5(3), 309–327. Bias of betas from
  prices that are not updated.
- Dimson, E. (1979). [Risk Measurement When Shares Are Subject to Infrequent Trading][dimson].
  *Journal of Financial Economics*, 7(2), 197–226. The same bias for thinly traded shares.

[spearman]: https://doi.org/10.2307/1412159
[mackinlay]: https://www.jstor.org/stable/2729691
[scholes-williams]: https://doi.org/10.1016/0304-405X(77)90041-1
[dimson]: https://doi.org/10.1016/0304-405X(79)90013-8
[lim]: https://arxiv.org/html/1904.04912v3
[lo]: https://traders.studentorg.berkeley.edu/papers/The-Statistics-of-Sharpe-Ratios.pdf
