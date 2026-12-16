# Read the break-even cost

Use the break-even cost to judge whether a signal's edge could pay for the trading it needs. It is
the gross return of a simple book built from the scores divided by the notional the book trades,
under conventions stated in [break-even cost](../explanation/break-even-cost.md). It does not model
costs, market impact, financing or funding.

## 1. Read the two books

Every evaluation computes `result.break_even`. The rows with `scope` `cs` (rank weights) and `ts`
(score divided by volatility, all assets together) summarise a book per horizon:

```python
from alphatonic import evaluate
from alphatonic.demo import synthetic_market

factor, prices = synthetic_market(n_assets=50, n_bars=750, ic=0.05, seed=3)
result = evaluate(factor, prices, horizons=[1, 5, 20])

table = result.break_even
books = table[table.scope != "asset"].set_index(["scope", "horizon"])
print(books[["break_even_bps", "hac_z", "n_held", "n_bars", "status"]].round(2))
```

Check `status` first. A value other than `valid` explains a missing break-even cost (see [results
and metrics](../reference/results.md#break-even-cost)). Then check `n_held` against `n_bars`: a
book that holds positions on few bars describes few bars.

## 2. Compare it with your cost per unit traded

`break_even_bps` is a cost per unit of notional traded on **one side** of a trade, in basis points.
Compare it with what one side costs you, about half the bid–ask spread plus commissions and fees:

```python
cost_bps = 5.0  # your estimate: half the spread plus fees, per unit traded
print((books.break_even_bps - cost_bps).round(1))
```

A positive margin says the gross return would pay for that cost under these conventions. Ask for a
wide margin: market impact, wider spreads in the assets and periods the book trades, financing
and drift between rebalances all add cost that this number leaves out. A negative break-even cost
means the book loses before any cost.

## 3. Check that the gross return is not noise

`hac_z` tests the mean gross return per bar with a Newey–West standard error. A break-even cost
whose $z$ is small (say below 2 in absolute value) is not distinguishable from zero, however large
it looks. The same applies to the comparison between horizons: overlapping horizons are not
independent evidence.

## 4. Compare horizons and variants

A longer horizon holds each cohort longer, so it trades less per bar but holds older scores. Read
`break_even_bps` across horizons together with the IC at each. To see whether a slower version of
the signal pays for its trading better, evaluate it on the same inputs:

```python
slow = evaluate(factor.ewm(span=10).mean(), prices, horizons=[1, 5, 20])
slow_books = slow.break_even[slow.break_even.scope != "asset"].set_index(["scope", "horizon"])
print(slow_books[["break_even_bps", "hac_z"]].round(2))
```

Every variant you try is a trial. Keep them in a [study](run-a-study.md) so that the count is
recorded.

## 5. Look at single assets with care

The rows with `scope` `asset` give each asset's own break-even cost under the time-series
convention; the pooled `ts` row weights them by the notional they trade, so assets with low
volatility count more. The assets' values vary widely in a short sample. Choosing assets by their
in-sample break-even cost is a selection that the evaluation cannot account for.

## In the tearsheet and in metrics

The tearsheet's **Break-even cost** section shows both books by horizon, with the gross return and
the notional traded per unit of the book's gross exposure, and the asset rows in a table below.
`result.metrics()` has the same rows as `break_even.<cs|ts>.h<horizon>.<column>`, such as
`break_even.cs.h5.break_even_bps`. Evaluations saved before format 6 have no break-even table:
`result.break_even` is `None` after loading them; evaluate again to compute it.
