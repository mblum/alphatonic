"""Forward-return labels on a bar grid."""

from __future__ import annotations

import numpy as np
import pandas as pd


def forward_returns(
    prices: pd.DataFrame,
    horizon: int,
    delay: int = 0,
    *,
    cash_flows: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Compute exact-horizon simple returns, requiring an unbroken path of prices.

    For the bar at row `t`, the label is `prices[t + delay + horizon] / prices[t + delay] - 1`.
    Rows are bars, so `horizon` and `delay` count rows, not clock time. The label is missing
    unless every row from `t` through `t + delay + horizon` has a price, so a gap never turns an
    h-bar label into a longer return, and the last `delay + horizon` rows have no label.
    Non-finite returns, such as a jump from a vanishing price, are missing too.

    With `cash_flows`, the label is the total return instead: the one-bar total returns
    `prices[k] / prices[k - 1] - 1 + cash_flows[k]` of the rows `k` from `t + delay + 1`
    through `t + delay + horizon`, compounded. It is missing unless the cash flow of every row
    from `t + 1` through `t + delay + horizon` is known, so an unknown (`NaN`) cash flow breaks
    the path as a missing price does. Zero cash flows give the price return exactly.

    Args:
        prices: Prices with one row per bar and one column per asset. `NaN` marks a missing price.
        horizon: Number of bars the return spans.
        delay: Bars between the observation and the start of the return.
        cash_flows: What a long position receives over the bar that ends at each row, as a
            fraction of the price of the row before; negative when it pays. Rows and columns
            are matched to `prices`, and a missing row or column is unknown. `None` gives price
            returns.

    Returns:
        A frame shaped like `prices` holding the forward return of each bar.
    """
    span = delay + horizon
    continuous = prices.notna().rolling(span + 1).sum().shift(-span).eq(span + 1)
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        ratio = prices.shift(-span) / prices.shift(-delay)
        if cash_flows is None:
            returns = ratio - 1
        else:
            flows = cash_flows.reindex(index=prices.index, columns=prices.columns)
            continuous &= flows.notna().rolling(span).sum().shift(-span).eq(span)
            # p[k] / p[k-1] + c[k] = (p[k] / p[k-1]) * (1 + c[k] * p[k-1] / p[k]): the price ratio
            # over the horizon times the growth from reinvesting each cash flow at its bar's
            # price. Zero cash flows multiply by exactly 1, so they give the price return exactly.
            reinvested = 1 + flows * prices.shift(1) / prices
            returns = ratio * _compound(reinvested, horizon).shift(-(delay + 1)) - 1
    return returns.where(continuous & np.isfinite(returns))


def _compound(growth: pd.DataFrame, bars: int) -> pd.DataFrame:
    """Multiply `bars` consecutive rows of `growth`, in the window that starts at each row.

    Windows that run past the last row are `NaN`. Products over 1, 2, 4, ... rows are combined
    as in binary exponentiation, so the work grows with `log2(bars)`, not with `bars`.
    """
    result: pd.DataFrame | None = None
    block, size, offset, remaining = growth, 1, 0, bars
    while remaining:
        if remaining & 1:
            part = block.shift(-offset)
            result = part if result is None else result * part
            offset += size
        remaining >>= 1
        if remaining:
            block = block * block.shift(-size)
            size *= 2
    if result is None:
        raise ValueError(f"bars must be positive, not {bars}")
    return result


def bar_volatility(
    prices: pd.DataFrame,
    span: int = 60,
    min_bars: int = 20,
    clip: float | None = 5.0,
    *,
    cash_flows: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Estimate each asset's ex-ante volatility of a one-bar return, at every bar.

    The estimate at row `t` is the exponentially weighted standard deviation of the one-bar
    returns ending at or before `t`, so it is known when the score at `t` is observed. A
    one-bar return needs prices on two consecutive rows, and a return `k` rows back has weight
    `(1 - 2 / (span + 1)) ** k`, whether or not the rows between have prices.

    The estimate is missing (`NaN`) unless the returns that moved (finite and not exactly zero)
    carry at least the weight that `min_bars` consecutive latest bars would. Without gaps or
    unchanged prices that is the first `min_bars` returns. Across a gap, or a run of unchanged
    prices, the last estimate carries forward only while that holds (about 22 bars at the
    defaults, once warmed up); after a longer one it returns when enough new returns have been
    seen (`min_bars` of them after a long gap). It is also missing where it is zero.

    One extreme return would otherwise raise the estimate for about `span` bars. So each return
    enters limited to `clip` times the estimate of the row before, computed from the returns as
    they are. A return with no estimate before it is not limited.

    Args:
        prices: Prices with one row per bar and one column per asset. Rows before the
            evaluation window are welcome: they warm the estimate up.
        span: Span of the exponential weights, in bars.
        min_bars: Consecutive latest bars whose weight the moving returns must reach.
        clip: Largest size of a return, in multiples of the estimate before it, that enters the
            estimate. `None` uses every return as it is.
        cash_flows: Cash flows as for [`forward_returns`][alphatonic.forward_returns]. The
            one-bar returns are then total returns, `prices[k] / prices[k - 1] - 1 +
            cash_flows[k]`, and a bar whose cash flow is unknown has no return, like a gap.

    Returns:
        A frame shaped like `prices` holding the standard deviation of a one-bar return.
    """
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        returns = prices / prices.shift(1) - 1
    if cash_flows is not None:
        returns = returns + cash_flows.reindex(index=prices.index, columns=prices.columns)
    returns = returns.where(np.isfinite(returns))
    # An unchanged price says nothing about the scale of a move, so only moves count here.
    moved = (returns.notna() & returns.ne(0)).astype(float)
    weight = moved.ewm(span=span).sum()
    decay = 1 - 2 / (span + 1)
    needed = (1 - decay**min_bars) / (1 - decay)
    # The slack absorbs rounding when exactly `min_bars` consecutive returns have been seen.
    supported = weight >= needed * (1 - 1e-9)

    def estimate(values: pd.DataFrame) -> pd.DataFrame:
        volatility = values.ewm(span=span, min_periods=min_bars).std()
        return volatility.where((volatility > 0) & supported)

    volatility = estimate(returns)
    if clip is None:
        return volatility
    # The limit of a return is known before its bar; where no estimate precedes it, none applies.
    limit = (clip * volatility.shift(1)).fillna(np.inf)
    return estimate(returns.clip(lower=-limit, upper=limit))


def scale_by_volatility(
    labels: pd.DataFrame, volatility: pd.DataFrame, horizon: int
) -> pd.DataFrame:
    """Divide `horizon`-bar labels by the volatility of a `horizon`-bar return.

    The divisor is `volatility * sqrt(horizon)`, so the scaled label has roughly unit variance
    at every horizon. Labels without a volatility estimate are missing.
    """
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        scaled = labels / (volatility * np.sqrt(horizon))
    return scaled.where(np.isfinite(scaled))


def label_endpoints(index: pd.DatetimeIndex, span: int) -> pd.DatetimeIndex:
    """Return the timestamp at which each bar's label ends: `span` rows later, or `NaT`."""
    return pd.DatetimeIndex(index.to_series().shift(-span))
