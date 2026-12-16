"""Scalar mathematical references, deliberately independent of package helpers."""

from math import erfc, fsum, sqrt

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


def rank_weights(scores, members, min_assets):
    """One row's rank weights: `(rank - mean rank) / sum(|rank - mean rank|)` over its members.

    All zero with fewer than `min_assets` members or when every member has the same score.
    """
    chosen = [j for j in range(len(scores)) if members[j]]
    weights = [0.0] * len(scores)
    if len(chosen) < min_assets:
        return weights
    r = ranks([scores[j] for j in chosen])
    mean = fsum(r) / len(r)
    gross = fsum(abs(v - mean) for v in r)
    if gross == 0:
        return weights
    for j, v in zip(chosen, r, strict=True):
        weights[j] = (v - mean) / gross
    return weights


def break_even_bars(scores, prices, volatility, horizon, delay, min_assets):
    """Bar-by-bar accounting of both sizing conventions, by explicit loops.

    A cohort is formed at row `t` from the assets with a finite score and a finite label. The book
    at `t` is the plain average of the cohorts at `t - horizon + 1 .. t`; it earns the one-bar
    return from `t + delay` and trades `|book[t] - book[t - 1]|`. Returns the used rows and, for
    `cs` and `ts`, one list per used row of `(gross, turnover, exposure, held)` per asset, where
    `gross` is `NaN` if a held asset has no return.
    """
    bars, k = scores.shape
    label = returns(prices, horizon, delay)
    one = returns(prices, 1, delay)
    paired = [
        [bool(np.isfinite(scores[t, j]) and np.isfinite(label[t, j])) for j in range(k)]
        for t in range(bars)
    ]
    cohorts = {
        "cs": [rank_weights(list(scores[t]), paired[t], min_assets) for t in range(bars)],
        "ts": [
            [
                float(scores[t, j]) / float(volatility[t, j])
                if paired[t][j] and np.isfinite(volatility[t, j])
                else 0.0
                for j in range(k)
            ]
            for t in range(bars)
        ],
    }

    def book(positions, t):
        return [fsum(positions[t - m][j] for m in range(horizon)) / horizon for j in range(k)]

    used = list(range(horizon, bars - delay - horizon))
    result = {"bars": used}
    for name, positions in cohorts.items():
        rows = []
        for t in used:
            now, before = book(positions, t), book(positions, t - 1)
            entries = []
            for j in range(k):
                held = any(positions[t - m][j] != 0 for m in range(horizon))
                if not held:
                    gross = 0.0
                elif np.isfinite(one[t, j]):
                    gross = now[j] * float(one[t, j])
                else:
                    gross = np.nan
                entries.append((gross, abs(now[j] - before[j]), abs(now[j]), held))
            rows.append(entries)
        result[name] = rows
    return result


def break_even_summary(gross, turnover, exposure, held, horizon, hac_lags=None):
    """Summarise per-bar series as the break-even table does, from scalar definitions.

    Bars whose gross return is `NaN` leave every sum. The break-even cost is the sum of gross
    returns over the sum of turnover, in basis points; the test divides the mean gross return by
    its Newey-West standard error.
    """
    defined = [bool(np.isfinite(g)) for g in gross]
    n = sum(defined)
    automatic = int(4 * (n / 100) ** (2 / 9)) if n else 0
    lags = max(horizon - 1, hac_lags if hac_lags is not None else automatic)
    result = {
        "n_bars": n,
        "n_held": sum(h and d for h, d in zip(held, defined, strict=True)),
        "hac_lags": lags,
    }
    if not result["n_held"]:
        return result
    total = fsum(g for g, d in zip(gross, defined, strict=True) if d)
    traded = fsum(v for v, d in zip(turnover, defined, strict=True) if d)
    result.update(
        mean_gross_return=total / n,
        mean_turnover=traded / n,
        mean_exposure=fsum(v for v, d in zip(exposure, defined, strict=True) if d) / n,
        break_even_bps=1e4 * total / traded if traded > 0 else np.nan,
    )
    if n > lags + 1:
        se = hac([g if d else np.nan for g, d in zip(gross, defined, strict=True)], lags)
        z = (total / n) / se
        result.update(hac_se=se, hac_z=z, hac_p_value=erfc(abs(z) / sqrt(2)))
    return result
