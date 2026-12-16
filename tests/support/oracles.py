"""Scalar mathematical references, deliberately independent of package helpers."""

from itertools import combinations
from math import fsum, log, sqrt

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


def split(rows, count, gap):
    """Row positions of `count` consecutive blocks `gap` rows apart, the first ones longest."""
    usable = rows - gap * (count - 1)
    blocks, start = [], 0
    for block in range(count):
        size = usable // count + (1 if block < usable % count else 0)
        blocks.append(list(range(start, start + size)))
        start += size + gap
    return blocks


def performance(values, statistic):
    """Mean of a list, or mean over its sample standard deviation (`NaN` if that is zero)."""
    mean = fsum(values) / len(values)
    if statistic == "mean":
        return mean
    std = sqrt(fsum((v - mean) ** 2 for v in values) / (len(values) - 1))
    return mean / std if std > 1e-12 else np.nan


def cscv(table, blocks, statistic="mean", purge=0):
    """Combinatorially symmetric cross-validation (Bailey et al. 2017), split by split.

    `table` is a list of rows of trial ICs; rows with a missing value are dropped. Returns the
    PBO and one tuple per split: selected column, in-sample and out-of-sample performance of
    it, its out-of-sample rank among all columns (average ranks, 1 the worst) and the logit.
    """
    rows = [list(map(float, row)) for row in table if all(np.isfinite(v) for v in row)]
    n = len(rows[0])
    parts = split(len(rows), blocks, purge)
    splits = []
    for chosen in combinations(range(blocks), blocks // 2):
        inside = [i for b in chosen for i in parts[b]]
        outside = [i for b in range(blocks) if b not in chosen for i in parts[b]]
        own = [performance([rows[i][j] for i in inside], statistic) for j in range(n)]
        rest = [performance([rows[i][j] for i in outside], statistic) for j in range(n)]
        # Performances that agree to 12 decimal places are ties.
        best = max(range(n), key=lambda j: (round(own[j], 12), -j))
        rank = ranks([round(v, 12) for v in rest])[best]
        splits.append((best, own[best], rest[best], rank, log(rank / (n + 1 - rank))))
    pbo = sum(logit <= 0 for *_, logit in splits) / len(splits)
    return pbo, splits


def period_rank_correlations(table, periods, statistic="mean", purge=0):
    """Spearman correlations of the columns' performance between consecutive periods."""
    rows = [list(map(float, row)) for row in table if all(np.isfinite(v) for v in row)]
    n = len(rows[0])
    parts = split(len(rows), periods, purge)
    scores = [
        [performance([rows[i][j] for i in part], statistic) for j in range(n)] for part in parts
    ]
    scores = [[round(v, 12) for v in score] for score in scores]
    return [correlation(a, b, "spearman") for a, b in zip(scores, scores[1:], strict=False)]
