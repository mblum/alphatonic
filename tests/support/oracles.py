"""Scalar mathematical references, deliberately independent of package helpers."""

from fractions import Fraction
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


def volatility(prices, span, min_bars, clip=5.0):
    """One asset's exponentially weighted standard deviation of one-bar returns, row by row.

    A return `k` rows back has weight `decay ** k`. The estimate is missing unless the returns
    that moved weigh at least as much as `min_bars` consecutive latest bars would. With `clip`,
    the estimate is computed once from the returns as they are; each return is then limited to
    `clip` times that first estimate of the row before (when there is one) and the estimate is
    computed again.
    """
    decay = 1 - 2 / (span + 1)
    needed = fsum(decay**k for k in range(min_bars))
    rows = range(len(prices))
    raw = [
        prices[i] / prices[i - 1] - 1
        if i and np.isfinite(prices[i]) and np.isfinite(prices[i - 1])
        else np.nan
        for i in rows
    ]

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


def ewc_mean_test(values, horizon):
    """The EWC t-test of a mean IC, from its definition: `(dof, se, t)`, or `dof` alone.

    The rows from the first to the last finite value are kept in place; missing ones contribute
    zero after centring. The terms are the largest `j` with `j <= 0.4 * T ** (2 / 3)`, capped at
    `T // (2 * horizon)`.
    """
    present = [i for i, v in enumerate(values) if np.isfinite(v)]
    span = list(values[present[0] : present[-1] + 1]) if present else []
    rows = len(span)
    terms = sum(1 for j in range(1, rows + 1) if Fraction(j) ** 3 <= Fraction(2, 5) ** 3 * rows**2)
    dof = min(terms, rows // (2 * horizon))
    valid = [v for v in span if np.isfinite(v)]
    n = len(valid)
    if dof < 1 or n < 2:
        return dof, None, None
    mean = fsum(valid) / n
    centred = np.array([[v - mean if np.isfinite(v) else 0.0] for v in span])
    se = sqrt(rows * ewc(centred, dof)[0]) / n
    return dof, se, mean / se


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
