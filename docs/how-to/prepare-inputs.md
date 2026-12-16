# Prepare factor and prices

Prepare a price table and a score table before calling `evaluate(factor, prices, ...)`. Check their
timestamps, asset labels and timing using the steps below.

## The two tables

**Prices** is a `DataFrame` with one row per bar and one column per asset. The index is a
`DatetimeIndex`, sorted and unique, and the columns are unique asset labels. Values are positive,
finite prices; `NaN` marks a missing price. Use adjusted prices (splits and dividends) if you want
total-return labels. Asset labels may be anything hashable: tickers, integers, `venue:symbol`
strings.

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

Pass the function that computes your factor, and the data it reads, to `check_causal`. It computes
the factor from all of the data, then again from the bars before each of a few cuts, and reports
every score before a cut that changed when the later bars were removed:

```python
from alphatonic import check_causal


def momentum(prices, window=20):
    return prices / prices.shift(window) - 1


report = check_causal(momentum, prices, lookback=21)
print(report.causal, report.bounded)  # True True
```

`lookback` is the number of bars a score needs, counting the bar it scores: a 20-bar momentum reads
21 prices. With it, the check also computes the factor from the last `lookback` bars before each
cut alone, and the score at the bar before the cut must not change. That finds a factor that uses
more history than you think, such as an expanding mean. Leave `lookback` out to check look-ahead
only.

A failed check names the first score that changed. A centred window reads two bars ahead:

```python
report = check_causal(lambda prices: prices.rolling(5, center=True).mean(), prices)
print(report.causal, report.first_lookahead.row, report.cuts)  # False 98 (100, 200, 300)
print(report)
```

In a test of your factor code, or before an evaluation, `assert_causal` raises an
`AssertionError` with that summary when a check fails:

```python
from alphatonic import assert_causal

assert_causal(momentum, prices, lookback=21)
```

The factor can read any table indexed by time, such as candles with a column level for the
fields, or a long table indexed by `(timestamp, asset)`. Cuts count bars, the distinct timestamps,
so a cut never splits a bar. The factor returns scores in a shape `evaluate` accepts:

```python
long = prices.stack().rename("close").to_frame()  # one row per (timestamp, asset)


def long_momentum(table, window=20):
    close = table["close"]
    return close / close.groupby(level=1).shift(window) - 1  # a (timestamp, asset) Series


assert_causal(long_momentum, long, lookback=21)
```

By default there are three cuts, spread evenly from `lookback` (or the first bar) to the last
bar; pass `cuts`, as numbers of bars to keep, to choose others. Each cut costs one call to the
factor, two with `lookback`. Every call gets its own copy of the rows, so a factor that modifies
its input cannot change your data or the check.

A score counts as unchanged when it moved by at most `atol + rtol * abs(score)`, where `score` is
computed from all the data. An exponentially weighted factor gives every past bar some weight, so
its lookback check passes only when the bars beyond `lookback` carry a negligible share: up to
about `10.4 * (span + 1)` bars at the default tolerance. Pass a larger `rtol` to accept more.

The check finds scores that depend on later rows of the data you pass. It cannot find future
information that was already in that data, such as restated fundamentals or a universe of today's
survivors. [What the check can and cannot
see](../explanation/research-validity.md#what-the-causality-check-can-and-cannot-see) explains
both.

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
- The factor uses information available at the price of its row, or `delay` says otherwise,
  and `check_causal` finds no score that changes when later bars are removed.
- Gaps are `NaN`, not forward-filled values and not missing rows (on 24/7 markets).
- The universe includes assets that disappeared.
- Prices start early enough to warm up the volatility estimate of vol-scaled targets (20 bars
  by default), or you accept a shorter first window.
- For the time-series cosine, a score of zero means no position.
- You decided the window and any holdout **before** looking at results.
