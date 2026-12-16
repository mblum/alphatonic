# Prepare factor and prices

Prepare a price table and a score table before calling `evaluate(factor, prices, ...)`, and a table
of cash flows if the labels should be total returns. Check their timestamps, asset labels and timing
using the steps below.

## The two tables

**Prices** is a `DataFrame` with one row per bar and one column per asset. The index is a
`DatetimeIndex`, sorted and unique, and the columns are unique asset labels. Values are positive,
finite prices; `NaN` marks a missing price. Adjust prices for splits. For dividends, either use
dividend-adjusted prices or pass the dividends as [cash flows](#cash-flows-funding-and-dividends),
not both. Asset labels may be anything hashable: tickers, integers, `venue:symbol` strings.

**Factor** holds the scores, larger meaning a higher expected return. Pass either layout:

=== "Wide"

    ```python
    import pandas as pd

    index = pd.date_range("2024-01-01", periods=4, freq="B")
    factor = pd.DataFrame(
        {"AAPL": [0.5, 0.1, -0.2, 0.3], "MSFT": [-0.4, 0.2, 0.0, 0.6], "XOM": [0.1, -0.3, 0.4, 0.2]},
        index=index,
    )
    print(factor)
    ```

=== "Long (Series with a MultiIndex)"

    ```python
    import pandas as pd

    index = pd.date_range("2024-01-01", periods=4, freq="B")
    wide = pd.DataFrame(
        {"AAPL": [0.5, 0.1, -0.2, 0.3], "MSFT": [-0.4, 0.2, 0.0, 0.6], "XOM": [0.1, -0.3, 0.4, 0.2]},
        index=index,
    )
    factor = wide.stack()  # a Series indexed by (timestamp, asset)
    print(factor.head())
    ```

A long `Series` needs a two-level index where one level holds timestamps (either order). `NaN` and
infinite scores mean "no score for this asset at this time". An asset or a timestamp without a score
is fine; a factor never needs the same shape as prices.

alphatonic uses the scores as supplied. Spearman measures their ordering; Pearson also depends on
the distances between scores. Cosine depends on their size and zero point. If you use cosine to
assess a position signal, zero should mean no position. See [targets, scaling and the cosine
IC](../explanation/targets-and-scaling.md#signal-scaling).

## How the two are aligned

- **Rows of `prices` are the bars.** Horizons and delays count rows, not clock time. A
  5-bar horizon on a table of trading days is a 5-trading-day return.
- **Scores must sit on rows that exist in `prices`.** A score on a timestamp without a price row
  is an error that names the first offending timestamp. Rows of the factor that are entirely
  `NaN` are ignored.
- **Factor assets without prices are dropped** with a warning. Priced assets without a
  factor column simply have no scores.
- **Timestamps are UTC.** Naive timestamps are read as UTC and timezone-aware ones are converted.
  Calendar months, used by the monthly time-series view, are UTC calendar months.
- **Inputs are never modified.** Nothing is forward-filled or interpolated.

## Choose the evaluation window

By default the window starts at the first finite score for a priced asset, or the first price row if
that is later. It ends at the last price timestamp plus the median spacing between rows. To evaluate
a sub-period, pass `start` and `end`:

```python
from alphatonic import evaluate
from alphatonic.demo import synthetic_market

factor, prices = synthetic_market(n_assets=30, n_bars=400, seed=1)
result = evaluate(factor, prices, start="2020-06-01", end="2021-06-01", horizons=[5])
print(result.start, result.end)
```

`start` is inclusive and `end` is exclusive. Prices at or after `end` are **ignored**, so no label
can look past the window: the last `delay + horizon` bars before `end` simply have no label. Prices
before `start` are used to estimate volatility for `vol_scaled` targets. Scores before `start` do
not enter the evaluation.

For a holdout, set `start` to its first timestamp. Compute each score using only information
available at that timestamp. Setting the window cannot remove future information already embedded in
a score.

## Timing: when is the score known?

A score at row `t` must be computable from information available **at the price of row `t`**. The
label starts from that same price. If your data is only available after the bar (a daily signal
computed after the close and traded at the next close), say so with `delay`:

```python
result = evaluate(factor, prices, horizons=[5], delay=1)
```

With `delay=1` the label for row `t` is the return from row `t+1` to row `t+1+5`. Choose one timing
convention and apply it consistently. Shifting scores as well as setting `delay` can apply the same
delay twice.

### Check a factor for look-ahead

Recompute your factor on truncated history and compare it with the full-history value at the same
row. A difference shows that later data affects an earlier score:

```python
import numpy as np


def momentum(prices, window=20):
    return prices / prices.shift(window) - 1


def assert_causal(compute, prices, cuts=(150, 250, 350)):
    full = compute(prices)
    for cut in cuts:
        truncated = compute(prices.iloc[:cut])
        np.testing.assert_allclose(
            truncated.iloc[-1].to_numpy(), full.iloc[cut - 1].to_numpy(), equal_nan=True
        )


assert_causal(momentum, prices)
```

This can catch centred windows, `shift(-k)`, and statistics computed over the whole sample. It
cannot catch information you loaded from elsewhere (for example restated fundamentals).

## Calendars

Because rows are bars, nothing special is needed for equities: a table of trading days has no
weekend rows and a 5-bar horizon spans five trading days. Holidays can make that longer than one
calendar week. The tearsheet then labels horizons as "5 bars" without a clock duration, because the
spacing is irregular.

For a regular 24/7 market, a missing **row** makes a fixed number of bars span more clock time. Put
missing bars on the grid first so a gap becomes a `NaN` price instead:

```python
regular = prices.asfreq("h")  # inserts NaN rows for missing hours; use your bar size
```

A `NaN` price removes every label whose path crosses it, so a gap never turns a 24-bar label into a
longer return. Evaluate the regular grid and the tearsheet reports durations such as "24 bars · 1d".

## Cash flows: funding and dividends

A label is the price return unless you pass `cash_flows`. Holding an asset also pays or costs cash:
perpetual futures exchange funding between longs and shorts every few hours, and shares pay
dividends. With `cash_flows` the labels are total returns, `result.returns` is `"total"`, and the
tearsheet says so under "Forward returns".

`cash_flows` has the layout of `prices`: one row per bar and one column per asset. The value at row
`k` is what a long position of one unit receives over the bar from row `k - 1` to row `k`, as a
fraction of the price at row `k - 1`. The one-bar total return is then

$$
r_k = \frac{p_k}{p_{k-1}} - 1 + c_k,
$$

and a label compounds these over the bars of its horizon (see
[forward-return labels](../explanation/methodology.md#forward-return-labels)).

| Cash flow over the bar | Sign | Value at row `k` |
| --- | --- | --- |
| Funding paid by longs (a positive funding rate) | Negative | `-rate * mark / p[k-1]`, about `-rate` |
| Funding paid to longs (a negative funding rate) | Positive | The same formula |
| A dividend whose ex-date is row `k` | Positive | `dividend / p[k-1]` |
| Nothing paid | Zero | `0` |
| Not known | — | `NaN` |

### Funding of perpetual futures

Exchanges publish a funding rate for each funding time, often every eight hours. A long pays the rate
times the position's value at that time when the rate is positive, and receives it when the rate is
negative, so the cash flow is the negative of the rate. A payment made when a row's price is taken
belongs to the bar that ends at that row; on bars longer than the funding interval, add up the
payments of each bar. Nothing is paid between funding times, so those bars are zero:

```python
import numpy as np
import pandas as pd

from alphatonic import evaluate
from alphatonic.demo import synthetic_market

factor, prices = synthetic_market(n_assets=10, n_bars=24 * 60, freq="h", seed=3)

# Funding rates as an exchange publishes them: what longs pay shorts, every eight hours.
schedule = prices.index[prices.index.hour % 8 == 0]
rng = np.random.default_rng(3)
rates = pd.DataFrame(
    rng.normal(0.0001, 0.0002, (len(schedule), 10)), index=schedule, columns=prices.columns
)

cash_flows = pd.DataFrame(0.0, index=prices.index, columns=prices.columns)  # nothing in between
cash_flows.loc[schedule] = -rates.reindex(schedule)  # a missing record stays NaN: unknown

result = evaluate(
    factor, prices, cash_flows=cash_flows, horizons=[8, 24], time_series={"bootstrap_samples": 0}
)
print(result.returns)  # total
```

The exact cash flow is `-rate * mark / p[k-1]`, with `mark` the price funding was charged on. `-rate`
differs from it by about the rate times the bar's return: a millionth for one basis point of funding
on a bar that moves 1%.

### Dividends

A dividend is paid to whoever holds the share at the close before its ex-date, and the price falls
by about the dividend when the share goes ex. Put each dividend on the bar that ends on its ex-date, divided by
the previous close. Use prices adjusted for splits but not for dividends: adjusted prices already
contain the dividends, and passing both would count each one twice.

```python
factor, prices = synthetic_market(n_assets=5, n_bars=300, seed=4)

# Cash dividends per share, on their ex-dates.
dividends = pd.DataFrame(
    {"A001": [0.80, 0.85], "A003": [1.10, 1.10]}, index=prices.index[[60, 185]]
)

paid = dividends.reindex(index=prices.index, columns=prices.columns, fill_value=0.0)
cash_flows = paid / prices.shift(1)  # each as a fraction of the previous close

result = evaluate(factor, prices, cash_flows=cash_flows, horizons=[1, 5])
print(result.returns)  # total
```

Filling with zero is right here because a dividend table lists every dividend paid, so a day without
one paid nothing.

### Borrow fees

A short pays a fee to borrow the asset, which a long does not receive unless it lends the asset out.
A short earns the negative of the label, so a fee entered as a *positive* cash flow charges it to
shorts, and also credits it to longs in the same asset. A negative entry would credit the fee to
shorts. Enter it only for assets your signal shorts, or account for borrow costs outside the IC.

### What alphatonic checks

- **Every priced asset needs a column.** The error lists the missing ones. Add them with
  `cash_flows.reindex(columns=prices.columns, fill_value=0)` only if those assets paid nothing;
  columns of assets without prices are ignored.
- **Rows are matched to the price rows.** A row of `prices` that `cash_flows` lacks is unknown. A
  value at a timestamp between two price rows, before the end of the window, is an error, because no
  bar would receive it. Rows at or before the first price, or at or after the end, are ignored.
  Timestamps are UTC, as for prices.
- **`NaN` means unknown, never zero.** The bar's total return is missing, so every label whose path
  crosses the bar is missing, exactly as with a missing price: the path from the score's row
  through the end of the label, including the `delay` bars. `evaluate` warns with the number of
  priced bars in the window whose cash flow is unknown. A cash flow on a bar without both of its
  prices is not used.
- **Malformed values are errors.** Cash flows must be finite. One that makes a bar's total return
  -100% or less, `p[k] / p[k-1] + c[k] <= 0`, would leave the holder with nothing or less, and
  is refused. This is usually a unit mistake: a cash flow is a fraction, so one basis point of
  funding paid by longs is `-0.0001`, not `-1`.
- **The volatility estimate uses them too.** A [vol-scaled target](../explanation/targets-and-scaling.md#volatility-scaled-targets)
  divides by the volatility of one-bar total returns, which reads the bars before `start`.
  Supply cash flows for those rows as well, or the estimate is missing until it has seen
  `vol_min_bars` known ones.

`Study.evaluate` passes `cash_flows` to `evaluate` and adds them to the trial's data fingerprint, so
you need not record "net of funding" in `context`.

## Universe and survivorship

alphatonic evaluates the assets you give it. If your universe contains only assets that survived to
today, the results can suffer from survivorship bias. alphatonic cannot detect this. Include assets
that were delisted, with their prices up to the end of trading.

A price that turns `NaN` after delisting removes every label that would end after it, so the
delisting return itself is **not** counted: the worst outcomes drop out of the sample, which is a
bias of its own. If delistings matter for your strategy, end such an asset's price series with a
positive value that reflects what a holder received, if one exists. The library rejects zero prices,
so a total loss cannot be represented exactly. Do not replace it with an arbitrary small positive
price; account for that outcome separately when assessing the strategy.

## Checklist

- Prices are positive, sorted, unique in time, one column per asset.
- Cash flows, if any, are fractions of the previous bar's price, negative when a long pays, on the
  bars of the prices, with `NaN` only where a cash flow is really unknown; dividends are not also
  in the prices.
- The factor uses information available at the price of its row, or `delay` says otherwise.
- Gaps are `NaN`, not forward-filled values and not missing rows (on 24/7 markets).
- The universe includes assets that disappeared.
- Prices start early enough to warm up the volatility estimate of vol-scaled targets (20 bars
  by default), or you accept a shorter first window.
- For the time-series cosine, a score of zero means no position.
- You decided the window and any holdout **before** looking at results.
