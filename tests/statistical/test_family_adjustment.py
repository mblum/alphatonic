"""The board's adjusted p-values protect a researcher who scans every cell of a family.

Estimand: the familywise error rate of the rule "claim every cell (trial, horizon, test) whose
adjusted p-value is at most .05", read from `Study.board` at every horizon, with and without a
declared primary test. Bonferroni's inequality (Dunn, 1961) bounds it by .05 for valid p-values
whatever their dependence, so the bound is the predeclared one.

Mechanism: R = 2000 families, each of four trials with horizons (1, 5), (1, 5, 10), (5) and
(5, 10), so 24 cells; every trial has the three tests at each horizon. Each cell's p-value is
two-sided normal, `2 * norm.sf(abs(z))`. `z` mixes a family factor, a trial factor and the cell's
own noise. Regimes: independent nulls; nulls correlated .6 within a trial and .3 across trials;
and independent cells whose declared primary (cross-sectional at 5 bars) has a mean of 5, which
is a real effect, so only the other cells count as errors. MC SE at .05 is .0049. Each of the six
checks compares the count of families with a false claim with the 1 - .01 / 6 binomial quantile
at .05.

Sensitivity: the rule this replaces for declared families, the primary times the trials and each
other cell times the comparisons with no gate, has an error rate near .087 under independent
nulls; the experiment must detect it. Every cell that exists has an adjusted p-value, so no check
passes by returning no tests.
"""

from datetime import UTC, datetime

import numpy as np
import pytest
from scipy.stats import binom, norm

from alphatonic.study import TESTS, Declaration, Study, Trial

REPETITIONS = 2000
LEVEL = 0.05
HORIZONS = ([1, 5], [1, 5, 10], [5], [5, 10])
CELLS = [(i, h, t) for i, horizons in enumerate(HORIZONS) for h in horizons for t in TESTS]
METRIC = {
    "cs": "cs.h{}.spearman.hac_p_value",
    "ts": "ts.h{}.spearman.hac_p_value",
    "ts_cosine": "ts.h{}.cosine.hac_p_value",
}
ADJUSTED = {"cs": "adjusted_p", "ts": "ts_adjusted_p", "ts_cosine": "ts_cosine_adjusted_p"}
PRIMARY = np.array([h == 5 and t == "cs" for _, h, t in CELLS])
REGIMES = {
    # Share of the variance from the family factor and from the trial factor, the primary's mean.
    "independent": (0.0, 0.0, 0.0),
    "correlated": (0.3, 0.3, 0.0),
    "primary-effect": (0.0, 0.0, 5.0),
}
BOUND = binom.ppf(1 - 0.01 / 6, REPETITIONS, LEVEL)
WHEN = datetime(2024, 1, 1, tzinfo=UTC)


def _p_values(regime: str, seed: int) -> np.ndarray:
    family_share, trial_share, effect = REGIMES[regime]
    rng = np.random.default_rng(np.random.SeedSequence([20261216, seed]))
    common = rng.standard_normal((REPETITIONS, 1))
    trial = rng.standard_normal((REPETITIONS, len(HORIZONS)))
    own = rng.standard_normal((REPETITIONS, len(CELLS)))
    of_trial = [i for i, _, _ in CELLS]
    z = (
        np.sqrt(family_share) * common
        + np.sqrt(trial_share) * trial[:, of_trial]
        + np.sqrt(1 - family_share - trial_share) * own
        + effect * PRIMARY
    )
    return 2 * norm.sf(np.abs(z))


def _trials(p: np.ndarray) -> list[Trial]:
    """One family per repetition, its trials holding the cells' p-values as metrics."""
    return [
        Trial(
            id=f"r{r}-t{i}",
            created_at=WHEN,
            signal=f"t{i}",
            family=f"r{r}",
            sample="in_sample",
            start=WHEN,
            end=WHEN,
            horizons=horizons,
            metrics={
                METRIC[t].format(h): float(p[r, k]) for k, (j, h, t) in enumerate(CELLS) if j == i
            },
        )
        for r in range(REPETITIONS)
        for i, horizons in enumerate(HORIZONS)
    ]


def _adjusted(trials: list[Trial], declared: bool) -> np.ndarray:
    """The board's adjusted p-value of every cell, read at each horizon."""
    declarations = {
        f"r{r}": Declaration(family=f"r{r}", horizon=5, test="cs", declared_at=WHEN)
        for r in range(REPETITIONS)
        if declared
    }
    adjusted = np.full((REPETITIONS, len(CELLS)), np.nan)
    for horizon in sorted({h for _, h, _ in CELLS}):
        board = Study._board(trials, horizon, None, None, declarations)
        for k, (i, h, t) in enumerate(CELLS):
            if h == horizon:
                rows = [f"r{r}-t{i}" for r in range(REPETITIONS)]
                adjusted[:, k] = board.loc[rows, ADJUSTED[t]].to_numpy(dtype=float)
    return adjusted


@pytest.mark.statistical
@pytest.mark.parametrize("regime", list(REGIMES))
def test_scanning_every_cell_keeps_the_familywise_error_rate(regime, record_property):
    p = _p_values(regime, list(REGIMES).index(regime))
    null = ~PRIMARY if REGIMES[regime][2] else np.ones(len(CELLS), dtype=bool)
    trials = _trials(p)
    for declared in (False, True):
        adjusted = _adjusted(trials, declared)
        unavailable = int(np.isnan(adjusted).sum())
        errors = int(np.any((adjusted <= LEVEL) & null, axis=1).sum())
        label = "declared" if declared else "undeclared"
        record_property(f"{label}_repetitions", REPETITIONS)
        record_property(f"{label}_rejections", errors)
        record_property(f"{label}_unavailable", unavailable)
        assert unavailable == 0, {"unavailable": unavailable, "declared": declared}
        assert errors <= BOUND, {"errors": errors, "denominator": REPETITIONS, "label": label}
    if regime == "independent":
        # The same p-values under the rule without the gate: primary x trials, others x
        # comparisons. Its error rate is near .087, which the experiment must tell apart.
        trials_count = len(HORIZONS)
        comparisons = np.array([trials_count * len(HORIZONS[i]) * len(TESTS) for i, _, _ in CELLS])
        ungated = np.minimum(1, p * np.where(PRIMARY, trials_count, comparisons))
        leaked = int(np.any(ungated <= LEVEL, axis=1).sum())
        record_property("ungated_rejections", leaked)
        assert leaked > BOUND, {"ungated": leaked, "bound": BOUND}
