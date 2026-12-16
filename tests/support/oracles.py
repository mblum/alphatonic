"""Scalar mathematical references, deliberately independent of package helpers."""

from math import fsum, sqrt

import numpy as np


def ranks(values):
    return [1 + sum(w < v for w in values) + (sum(w == v for w in values) - 1) / 2 for v in values]


def correlation(x, y, method="pearson"):
    pairs = [
        (float(a), float(b)) for a, b in zip(x, y, strict=True) if np.isfinite(a) and np.isfinite(b)
    ]
    if len(pairs) < 3:
        return np.nan
    a, b = map(list, zip(*pairs, strict=True))
    if method == "spearman":
        a, b = ranks(a), ranks(b)
    a = [v / max(map(abs, a), default=1) if any(a) else 0 for v in a]
    b = [v / max(map(abs, b), default=1) if any(b) else 0 for v in b]
    if method != "cosine":
        if len(set(a)) == 1 or len(set(b)) == 1:
            return np.nan
        ma, mb = fsum(a) / len(a), fsum(b) / len(b)
        a, b = [v - ma for v in a], [v - mb for v in b]
    denominator = sqrt(fsum(v * v for v in a) * fsum(v * v for v in b))
    return fsum(v * w for v, w in zip(a, b, strict=True)) / denominator if denominator else np.nan


def returns(prices, horizon, delay=0):
    result = np.full(prices.shape, np.nan)
    for t in range(len(prices) - horizon - delay):
        for j in range(prices.shape[1]):
            if all(np.isfinite(prices[k, j]) for k in range(t, t + delay + horizon + 1)):
                result[t, j] = prices[t + delay + horizon, j] / prices[t + delay, j] - 1
    return result


def one_bar(prices):
    """One asset's simple return from the row before, `NaN` unless both rows have prices."""
    return [
        prices[i] / prices[i - 1] - 1
        if i and np.isfinite(prices[i]) and np.isfinite(prices[i - 1])
        else np.nan
        for i in range(len(prices))
    ]


def volatility(prices, span, min_bars, clip=5.0):
    """One asset's exponentially weighted standard deviation of one-bar returns, row by row.

    A return `k` rows back has weight `decay ** k`. The estimate is missing unless the returns
    that moved weigh at least as much as `min_bars` consecutive latest bars would. With `clip`,
    the estimate is computed once from the returns as they are; each return is then limited to
    `clip` times that first estimate of the row before (when there is one) and the estimate is
    computed again.
    """
    return return_volatility(one_bar(prices), span, min_bars, clip)


def return_volatility(raw, span, min_bars, clip=5.0):
    """The estimate of `volatility`, from one-bar returns `raw` (`NaN` where missing)."""
    decay = 1 - 2 / (span + 1)
    needed = fsum(decay**k for k in range(min_bars))
    rows = range(len(raw))

    def estimate(values):
        result = []
        for t in rows:
            pairs = [(decay ** (t - i), values[i]) for i in range(t + 1) if np.isfinite(raw[i])]
            moved = fsum(w for (w, _), i in zip(pairs, _finite(raw, t), strict=True) if raw[i])
            if len(pairs) < max(min_bars, 2) or moved < needed - 1e-12:
                result.append(np.nan)
                continue
            total = fsum(w for w, _ in pairs)
            mean = fsum(w * r for w, r in pairs) / total
            variance = fsum(w * (r - mean) ** 2 for w, r in pairs) / (
                total - fsum(w * w for w, _ in pairs) / total
            )
            result.append(sqrt(variance) if variance > 0 else np.nan)
        return result

    first = estimate(raw)
    if clip is None:
        return first
    limited = list(raw)
    for i in rows:
        if i and np.isfinite(raw[i]) and np.isfinite(first[i - 1]):
            limit = clip * first[i - 1]
            limited[i] = max(-limit, min(limit, raw[i]))
    return estimate(limited)


def _finite(values, last):
    return [i for i in range(last + 1) if np.isfinite(values[i])]


def beta(prices, benchmark, span, min_bars):
    """One asset's exponentially weighted beta to a benchmark, row by row.

    The slope of a weighted least-squares line, with intercept, through the bars up to the row
    on which both one-bar returns are finite; a bar `k` rows back has weight `decay ** k`. The
    estimate is missing unless the bars on which both returns are non-zero weigh at least as
    much as `min_bars` consecutive latest bars would.
    """
    decay = 1 - 2 / (span + 1)
    needed = fsum(decay**k for k in range(min_bars))
    x, y = one_bar(benchmark), one_bar(prices)
    result = []
    for t in range(len(prices)):
        pairs = [
            (decay ** (t - i), x[i], y[i])
            for i in range(t + 1)
            if np.isfinite(x[i]) and np.isfinite(y[i])
        ]
        if fsum(w for w, a, b in pairs if a != 0 and b != 0) < needed - 1e-12:
            result.append(np.nan)
            continue
        total = fsum(w for w, _, _ in pairs)
        mx = fsum(w * a for w, a, _ in pairs) / total
        my = fsum(w * b for w, _, b in pairs) / total
        covariance = fsum(w * (a - mx) * (b - my) for w, a, b in pairs)
        variance = fsum(w * (a - mx) ** 2 for w, a, _ in pairs)
        result.append(covariance / variance if variance > 0 else np.nan)
    return result


def residual_volatility(prices, benchmark, betas, span, min_bars, clip=5.0):
    """`return_volatility` of one asset's one-bar residuals `r - beta[k - 1] * r_benchmark`."""
    x, y = one_bar(benchmark), one_bar(prices)
    residual = [
        y[k] - betas[k - 1] * x[k] if k and np.isfinite(betas[k - 1]) else np.nan
        for k in range(len(prices))
    ]
    return return_volatility(
        [v if np.isfinite(v) else np.nan for v in residual], span, min_bars, clip
    )


def hac(values, lags):
    valid = [v for v in values if np.isfinite(v)]
    n = len(valid)
    mean = fsum(valid) / n
    scores = [v - mean if np.isfinite(v) else 0 for v in values]
    meat = fsum(v * v for v in scores)
    for lag in range(1, lags + 1):
        meat += (
            2
            * (1 - lag / (lags + 1))
            * fsum(scores[t] * scores[t - lag] for t in range(lag, len(scores)))
        )
    return sqrt(max(0, meat) / (n * (n - 1)))


def ewc(values, dof):
    n, k = values.shape
    return np.array(
        [
            sum(
                (
                    sqrt(2 / n)
                    * sum(np.cos(np.pi * j * (t + 0.5) / n) * values[t, c] for t in range(n))
                )
                ** 2
                for j in range(1, dof + 1)
            )
            / dof
            for c in range(k)
        ]
    )
