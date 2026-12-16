# Check whether an IC depends on a few events, hours or groups

A positive mean IC can come from a broad, steady relationship or from a few liquidation days, one
hour of the day, one sector or a handful of thin assets with stale prices. Every evaluation carries
tables that tell these apart; this guide reads them. [Diagnostics of an
IC](../explanation/diagnostics.md) explains how they are computed and why none of them carries a
test, and [results and metrics](../reference/results.md#diagnostics) lists their columns.

The examples use twelve weeks of simulated hourly bars:

```python
import pandas as pd

from alphatonic import evaluate
from alphatonic.demo import synthetic_market

factor, prices = synthetic_market(n_assets=40, n_bars=24 * 7 * 12, freq="h", ic=0.03, seed=3)
options = {"horizons": [1, 8], "time_series": {"bootstrap_samples": 0}}
result = evaluate(factor, prices, **options)
summary = result.summary.query("method == 'spearman'").set_index("horizon")
```

## Check how much a few bars carry

`result.concentration` has a row per analysis and horizon. Compare the mean with the mean without
its best 1% of timestamps (cross-section) or bars (time series), and read the share of the total
that those carry and that the best UTC month carries:

```python
table = result.concentration.set_index(["analysis", "horizon"])
print(table[["mean", "mean_without_top", "top_share"]].round(3))
print(table[["best_month", "best_month_share", "n_months"]].round({"best_month_share": 3}))
```

The top 1% carry more than 1% of the sum even when nothing unusual happens, because the mean IC is
small beside its spread. For normally distributed cross-sectional ICs the share is about
`0.01 + 0.0267 / ic_ir`:

```python
cs = result.concentration.query("analysis == 'cs'").set_index("horizon")
print(pd.DataFrame({"top_share": cs.top_share, "normal": 0.01 + 0.0267 / summary.ic_ir}).round(3))
```

A share far above the normal benchmark, or a `mean_without_top` near zero, means the IC rests on a
few events. Look at those timestamps in `result.periods` before you trust the mean. A
`top_status` or `month_status` of `nonpositive_total` means the sum of the ICs is not positive,
so a share of it would mean nothing; `too_few_periods` means fewer than 100 observations.

## Check hours and weekdays

`result.calendar` averages the cross-sectional rank IC by UTC hour (for bars shorter than a day)
and UTC weekday, with the count of timestamps and a standard error:

```python
hours = result.calendar.query("horizon == 8 and dimension == 'hour'").set_index("value")
print(hours[["n_periods", "mean", "hac_se"]].round(3))
```

Read the cells together. A run of neighbouring hours, or a pattern you expected before looking,
such as the hours around a funding payment, says more than a single cell far from the others. With
24 cells, one or two lie more than two standard errors from the true mean by chance:

```python
outside = ((hours["mean"] - summary.loc[8, "mean"]).abs() > 2 * hours.hac_se).sum()
print(f"{outside} of {len(hours)} hours lie more than two standard errors from the overall mean")
```

## Compare groups of assets

Pass `groups` to `evaluate` to compute the IC within each group. A mapping from asset to label
gives each asset one group; a DataFrame of labels per bar and asset gives the group known at each
bar. Here the assets fall into three volatility buckets, each formed from the past week of returns
only:

```python
returns = prices / prices.shift() - 1
rank = returns.rolling(24 * 7).std().rank(axis=1, pct=True)
buckets = pd.DataFrame("mid", index=rank.index, columns=rank.columns)
buckets = buckets.mask(rank <= 1 / 3, "low").mask(rank > 2 / 3, "high").where(rank.notna())
result = evaluate(factor, prices, groups=buckets, **options)
columns = ["horizon", "group", "n_periods", "mean", "hac_se"]
print(result.groups.query("method == 'spearman'")[columns].round(3))
```

During the first week the buckets have no label, so the assets are in no group; they still count
in the main IC. The DataFrame needs a row for every bar of the evaluation window. If your labels
change less often, forward-fill them onto the bars first, for example
`labels.reindex(prices.index, method="ffill")`.

If every group's IC is near zero while the main IC is positive, the signal ranks the groups rather
than the assets within them. If the IC lives in one group, check whether that group is one you can
trade.

## Compare regimes

Pass `regimes`, a Series with a label per timestamp, to average the IC within each label. To act on
a regime later, compute it from data available at each timestamp, as here:

```python
moves = returns.abs().mean(axis=1).rolling(24).mean()
regime = (moves > moves.expanding().median()).map({True: "volatile", False: "calm"})
result = evaluate(factor, prices, regimes=regime.where(moves.notna()), **options)
columns = ["horizon", "regime", "total_periods", "n_periods", "mean", "hac_se"]
print(result.regimes[columns].round(3))
```

Timestamps without a label belong to no regime. A regime that occurs in a few long runs gives
little evidence about that regime in general, whatever its count of bars.

## Check the prices behind the IC

`result.data_quality` has one row per asset: priced and missing bars, the share of priced bars
whose price repeats the previous one (stale), and the longest runs of unchanged prices and of
missing bars. Here one asset is made to trade only every sixth hour:

```python
thin = prices.copy()
thin["A000"] = thin["A000"].iloc[::6].reindex(thin.index).ffill()
result = evaluate(factor, thin, **options)
quality = result.data_quality.sort_values("stale_fraction", ascending=False)
print(quality[["asset", "missing_fraction", "stale_fraction", "longest_unchanged"]].head(3))
```

Stale prices make returns zero and then jump, which a score built from past prices can appear to
predict. To see how much such assets add, put them in a group of their own:

```python
stale = result.data_quality.set_index("asset").stale_fraction
liquidity = {asset: "stale" if share > 0.2 else "traded" for asset, share in stale.items()}
result = evaluate(factor, thin, groups=liquidity, **options)
by_group = result.groups.query("method == 'spearman' and horizon == 1")
print(by_group[["group", "n_periods", "mean", "mean_n_pairs", "status"]].round(3))
```

A group needs `min_assets` pairs at a timestamp, so a single stale asset has no IC of its own; the
`traded` group shows the IC without it.

## Keep the search honest

Each cell, group and regime is another comparison. If one of them suggests a narrower signal, such
as trading only in volatile markets, treat it as a new hypothesis: run it as a new trial of a
[study](run-a-study.md), which counts it, and confirm it once on the holdout. `Study.evaluate`
accepts the same `groups` and `regimes` and includes them in the trial's data fingerprint.

The tearsheet shows these tables under the study design, the cross-section and the time series, in
sections that appear only when they have something to show. `save` writes them, and an evaluation
saved before format 6 loads with them as `None`.
