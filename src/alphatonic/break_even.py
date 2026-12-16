"""Break-even cost: the trading cost at which a simple book built from the scores earns nothing.

Two stated sizing conventions turn scores into positions: rank weights for the cross-section and
volatility-targeted positions for each asset. Each book holds the cohorts of the last `horizon`
bars. The break-even cost is the gross return of the book divided by the notional it trades. It is
a diagnostic under these conventions, not a profit and loss: it models no costs, market impact,
financing or funding, and positions are rebalanced to their targets every bar.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from alphatonic.config import EvaluationConfig
from alphatonic.returns import forward_returns
from alphatonic.stats import average_ranks, summarize_ic

COLUMNS = [
    "scope",
    "horizon",
    "asset",
    "n_bars",
    "n_held",
    "mean_gross_return",
    "mean_turnover",
    "mean_exposure",
    "break_even_bps",
    "hac_lags",
    "hac_se",
    "hac_z",
    "hac_p_value",
    "status",
]
"""Columns of the break-even table, in order."""

SCOPES = ("cs", "ts", "asset")
"""Rows of the table: the cross-sectional book, the time-series positions of all assets pooled,
and each asset's time-series position."""

_STATISTICS = (
    "mean_gross_return",
    "mean_turnover",
    "mean_exposure",
    "break_even_bps",
    "hac_se",
    "hac_z",
    "hac_p_value",
)


def rank_weights(
    scores: np.ndarray, member: np.ndarray, min_assets: int
) -> tuple[np.ndarray, np.ndarray]:
    """Return the rank weights of each row's cohort, and whether the row formed one.

    Within a row, the members are ranked by score (ties share their average rank) and weighted
    `(rank - mean rank) / sum(|rank - mean rank|)`: the weights sum to zero and their absolute
    values to one. A row with fewer than `min_assets` members, or whose members all have the same
    score, forms no cohort, and its weights are zero.

    Args:
        scores: Scores with shape `(bars, assets)`.
        member: Which entries take part.
        min_assets: Members a row needs.

    Returns:
        `(weights, formed)`: weights shaped like `scores`, zero outside a cohort, and one flag per
        row.
    """
    values = np.where(member, scores, np.nan)
    ranks = average_ranks(values.T).T
    count = member.sum(axis=1)
    centred = np.where(member, ranks - (count[:, None] + 1) / 2, 0.0)
    gross = np.abs(centred).sum(axis=1)
    formed = (count >= min_assets) & (gross > 0)
    weights = np.divide(centred, gross[:, None], out=np.zeros(centred.shape), where=formed[:, None])
    return weights, formed


def _power_of_two(values: np.ndarray) -> float:
    """The smallest power of two at least the largest magnitude, or 1 for none or zeros only."""
    largest = float(np.max(np.abs(values), initial=0.0))
    return float(2.0 ** np.frexp(largest)[1]) if largest > 0 else 1.0


def _book(
    positions: np.ndarray, returns: np.ndarray, horizon: int, rows: np.ndarray
) -> dict[str, np.ndarray]:
    """Hold the last `horizon` cohorts of `positions` and account for the bars in `rows`.

    The book at bar `t` is the mean of the cohorts formed at `t - horizon + 1` through `t`, where
    a missing cohort is zero. It earns `returns[t]`, the one-bar return that starts `delay` bars
    after `t`. Reaching it from the book of bar `t - 1` trades `|positions[t] - positions[t -
    horizon]| / horizon` of each asset. Every row in `rows` must be at least `horizon`.

    Returns:
        Arrays with one row per entry of `rows` and one column per asset: `gross` (the return of
        each holding, zero where nothing is held, `NaN` where a holding has no return),
        `turnover`, `exposure` (absolute holdings) and `held` (a cohort holds the asset).
    """
    width = positions.shape[1]
    cumulative = np.vstack([np.zeros((1, width)), np.cumsum(positions, axis=0)])
    holders = np.vstack(
        [np.zeros((1, width), dtype=np.int64), np.cumsum(positions != 0, axis=0, dtype=np.int64)]
    )
    held = holders[rows + 1] > holders[rows + 1 - horizon]
    # Without a holding cohort the book is exactly zero, whatever rounding the sums left.
    book = np.where(held, (cumulative[rows + 1] - cumulative[rows + 1 - horizon]) / horizon, 0.0)
    earned = returns[rows]
    with np.errstate(invalid="ignore", over="ignore"):
        gross = np.where(held, book * earned, 0.0)
    gross[held & ~np.isfinite(earned)] = np.nan
    return {
        "gross": gross,
        "turnover": np.abs(positions[rows] - positions[rows - horizon]) / horizon,
        "exposure": np.abs(book),
        "held": held,
    }


def _summary(
    gross: np.ndarray,
    turnover: np.ndarray,
    exposure: np.ndarray,
    held: np.ndarray,
    scale: float,
    horizon: int,
    config: EvaluationConfig,
) -> dict[str, float | int]:
    """Summarise one book's bars: means, the break-even cost and the HAC test of the gross return.

    `gross` is `NaN` on bars that are not defined; they leave every sum. `scale` multiplies the
    means back to the units of the positions. The statistics are `NaN` here; the caller sets the
    status and decides which to keep.
    """
    defined = np.isfinite(gross)
    n = int(defined.sum())
    automatic = int(np.floor(4 * (n / 100) ** (2 / 9))) if n else 0
    lags = max(horizon - 1, config.hac_lags if config.hac_lags is not None else automatic)
    row: dict[str, float | int] = {
        "n_bars": n,
        "n_held": int((held & defined).sum()),
        "hac_lags": lags,
        **dict.fromkeys(_STATISTICS, np.nan),
    }
    if not row["n_held"]:
        return row
    total_gross = float(np.sum(gross[defined]))
    total_turnover = float(np.sum(turnover[defined]))
    total_exposure = float(np.sum(exposure[defined]))
    row["mean_gross_return"] = scale * total_gross / n
    row["mean_turnover"] = scale * total_turnover / n
    row["mean_exposure"] = scale * total_exposure / n
    if total_turnover > 0:
        row["break_even_bps"] = 1e4 * total_gross / total_turnover
    # Per unit of the mean exposure the series has the size of a return, whatever the scale of
    # the positions, so the summary's thresholds for a constant series mean the same for all.
    unit = total_exposure / n if total_exposure > 0 else 1.0
    inference = summarize_ic(pd.Series(gross / unit), lags)
    if "hac_se" in inference:
        row["hac_se"] = scale * unit * inference["hac_se"]
        row["hac_z"] = inference["hac_z"]
        row["hac_p_value"] = inference["hac_p_value"]
    return row


def _status(row: dict, position: str, any_held: bool) -> str:
    """The status of a summarised book; `position` explains a book that never holds anything."""
    if not row["n_held"]:
        return "missing_returns" if any_held else position
    if not row["mean_turnover"] > 0:
        return "zero_turnover"
    return "valid"


def _finish(row: dict, status: str) -> dict:
    """Set the status and clear statistics that an unavailable book cannot have."""
    row["status"] = status
    if status not in ("valid", "zero_turnover"):
        row.update(dict.fromkeys(_STATISTICS, np.nan))
    if status == "zero_turnover":
        row["break_even_bps"] = np.nan
    return row


def evaluate_break_even(
    factor: pd.DataFrame,
    prices: pd.DataFrame,
    labels: dict[int, pd.DataFrame],
    volatility: pd.DataFrame,
    config: EvaluationConfig,
) -> pd.DataFrame:
    """Compute the break-even cost of both sizing conventions at every horizon.

    A cohort is formed at each bar from the entries with a finite score and a finite label at
    that horizon, the pairs of the IC. The cross-sectional cohort has rank weights (see
    `rank_weights`). The time-series cohort holds `score / volatility` in each asset that also
    has a volatility estimate. The book holds the last `horizon` cohorts with equal weight, a
    missing cohort being zero, and earns the one-bar return that starts `delay` bars after it is
    formed. Positions return to their targets every bar.

    A bar is used when its book and the book before it consist of cohorts inside the window whose
    labels end inside it: bars `horizon` through `T - 1 - delay - horizon` of a grid of `T` bars.
    A bar on which a holding has no finite one-bar return is left out of its row (and out of the
    pooled time-series row).

    Args:
        factor: Scores on the evaluation grid.
        prices: Prices on the same grid.
        labels: The forward returns of each horizon.
        volatility: The ex-ante volatility of a one-bar return on the grid.
        config: The evaluation options: `horizons`, `delay`, `min_assets` and `hac_lags`.

    Returns:
        One row per scope, horizon and (for scope `asset`) asset, with the columns of `COLUMNS`.
    """
    scores = factor.to_numpy(float)
    sigma = volatility.reindex(index=factor.index, columns=factor.columns).to_numpy(float)
    one_bar = forward_returns(prices, 1, config.delay).to_numpy(float)
    bars, assets = scores.shape
    tables: dict[str, list[dict]] = {scope: [] for scope in SCOPES}
    for horizon in config.horizons:
        label = labels[horizon].reindex(index=factor.index, columns=factor.columns)
        paired = np.isfinite(scores) & np.isfinite(label.to_numpy(float))
        rows = np.arange(horizon, max(bars - config.delay - horizon, horizon))
        # The cohorts that books of the used bars hold.
        cohorts = slice(1, max(bars - config.delay - horizon, 1))

        weights, _ = rank_weights(scores, paired, config.min_assets)
        book = _book(weights, one_bar, horizon, rows)
        gross = book["gross"].sum(axis=1)
        held = book["held"].any(axis=1)
        row = _summary(
            gross,
            book["turnover"].sum(axis=1),
            book["exposure"].sum(axis=1),
            held,
            1.0,
            horizon,
            config,
        )
        enough = (paired[cohorts].sum(axis=1) >= config.min_assets).any()
        reason = "constant_signal" if enough else "insufficient_assets"
        status = "no_bars" if not len(rows) else _status(row, reason, bool(held.any()))
        tables["cs"].append({"scope": "cs", "horizon": horizon, **_finish(row, status)})

        # Positions are computed and summed in units of a power of two, which is exact and keeps
        # large finite scores from overflowing; the means are scaled back.
        targeted = paired & np.isfinite(sigma)
        score_scale = _power_of_two(np.where(targeted, scores, 0.0))
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            positions = np.where(
                targeted, (scores / score_scale) / np.where(targeted, sigma, 1.0), 0.0
            )
        position_scale = _power_of_two(positions)
        positions = positions / position_scale
        scale = score_scale * position_scale
        book = _book(positions, one_bar, horizon, rows)
        held = book["held"]
        for j, asset in enumerate(factor.columns):
            row = _summary(
                book["gross"][:, j],
                book["turnover"][:, j],
                book["exposure"][:, j],
                held[:, j],
                scale,
                horizon,
                config,
            )
            if not paired[cohorts, j].any():
                reason = "no_signal"
            elif not targeted[cohorts, j].any():
                reason = "no_volatility"
            else:
                reason = "zero_signal"
            status = "no_bars" if not len(rows) else _status(row, reason, bool(held[:, j].any()))
            tables["asset"].append(
                {"scope": "asset", "horizon": horizon, "asset": asset, **_finish(row, status)}
            )
        # A bar of the pooled book is defined when every holding has a return.
        pooled = book["gross"].sum(axis=1)
        any_held = held.any(axis=1)
        row = _summary(
            pooled,
            book["turnover"].sum(axis=1),
            book["exposure"].sum(axis=1),
            any_held,
            scale,
            horizon,
            config,
        )
        status = "no_bars" if not len(rows) else _status(row, "no_position", bool(any_held.any()))
        tables["ts"].append({"scope": "ts", "horizon": horizon, **_finish(row, status)})
    table = pd.DataFrame([row for scope in SCOPES for row in tables[scope]], columns=COLUMNS)
    return table.astype({"horizon": int, "n_bars": int, "n_held": int, "hac_lags": int})
