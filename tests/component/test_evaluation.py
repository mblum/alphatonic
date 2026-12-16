import json
from math import floor

import numpy as np
import pytest
from scipy.stats import norm
from scipy.stats import t as student

from alphatonic import evaluate
from tests.support import oracles
from tests.support.assertions import same_frame, same_numbers


def test_options_equivalent_ic_order_metrics_and_export(panel, config):
    a = evaluate(*panel, config)
    b = evaluate(*panel, **config.model_dump())
    same_frame(a.periods, b.periods)
    assert list(a.ic()) == list(config.horizons)
    with pytest.raises(ValueError, match="method"):
        a.ic("cosine")
    with pytest.raises(TypeError, match="either"):
        evaluate(*panel, config, horizons=[1])
    assert "Evaluation(horizons=" in repr(a)
    metrics = a.metrics()
    assert metrics and all(isinstance(v, float) and np.isfinite(v) for v in metrics.values())
    assert {"cs", "ts", "persistence"} == {key.split(".")[0] for key in metrics}
    doc = a.to_dict()
    json.dumps(doc, allow_nan=False)
    assert doc["format"] == "alphatonic.evaluation" and doc["format_version"] == 1
    assert doc["bar_seconds"] == 86400
    for name, table in [("periods", a.periods), ("summary", a.summary), ("quantiles", a.quantiles)]:
        stored = doc["cross_section"][name]
        assert list(stored) == list(table)
        assert all(len(v) == len(table) for v in stored.values())


@pytest.mark.parametrize("cs", ["return", "vol_scaled"])
@pytest.mark.parametrize("ts", ["return", "vol_scaled"])
def test_targets_keep_raw_labels_and_volatility_presence(panel, config, cs, ts):
    from alphatonic.evaluation import _targets
    from alphatonic.inputs import prepare

    factor, prices = panel
    prices = prices.copy()
    prices.iloc[40:43, 0] = np.nan  # a short gap: the estimate carries across it
    prices.iloc[50:76, 1] = prices.iloc[50, 1]  # a stale price: the estimate expires
    config = config.model_copy(
        update={"target": cs, "time_series": config.time_series.model_copy(update={"target": ts})}
    )
    values = prices.to_numpy()
    labels = {h: oracles.returns(values, h) for h in config.horizons}
    vol = np.column_stack(
        [oracles.volatility(column, config.vol_span, config.vol_min_bars) for column in values.T]
    )
    assert np.isfinite(vol[43, 0]) and np.isnan(vol[75, 1]) and np.isfinite(vol[99, 1])
    scaled = {h: labels[h] / (vol * np.sqrt(h)) for h in config.horizons}

    a = evaluate(factor, prices, config)
    panel_data = prepare(factor, prices, config)
    _, targets = _targets(a.forward_returns, panel_data, config)
    if cs == ts == "return":
        assert a.volatility is None
    else:
        same_numbers(a.volatility, vol)
    for h in config.horizons:
        same_numbers(a.forward_returns[h], labels[h])
        for analysis, kind in [("cross_sectional", cs), ("time_series", ts)]:
            expected = labels[h] if kind == "return" else scaled[h]
            same_numbers(targets[analysis][h], expected)


def test_progress_hook_does_not_change_results(panel, config, progress_log):
    progress, events = progress_log
    a = evaluate(*panel, config, progress=progress)
    b = evaluate(*panel, config)
    same_frame(a.summary, b.summary)
    assert events and events[-1][0] == "close"


def _delayed_panel(panel, config):
    factor, prices = (table.copy() for table in panel)
    prices.iloc[40, 1] = np.nan  # removes every label whose path crosses row 40
    factor.iloc[10, 2] = np.nan
    return factor, prices, config.model_copy(update={"delay_profile": (2,)})


@pytest.mark.parametrize("horizon", [1, 3])
def test_delay_profile_cross_section_matches_independent_delayed_labels(panel, config, horizon):
    factor, prices, config = _delayed_panel(panel, config)
    scores, values = factor.to_numpy(), prices.to_numpy()
    labels = oracles.returns(values, horizon, delay=2)
    profile = evaluate(factor, prices, config).delay_profile
    for method in ("spearman", "pearson"):
        series = [oracles.correlation(scores[t], labels[t], method) for t in range(len(values))]
        valid = [v for v in series if np.isfinite(v)]
        # The last horizon + delay rows have no label; the gaps leave four pairs, enough here.
        assert len(valid) == len(values) - horizon - 2
        se = oracles.hac(series, max(horizon - 1, config.hac_lags))
        z = np.mean(valid) / se
        row = profile.query(
            "analysis == 'cs' and method == @method and horizon == @horizon and delay == 2"
        ).iloc[0]
        assert (row.n_valid, row.n_total) == (len(valid), len(values))
        assert row["mean"] == pytest.approx(np.mean(valid), rel=1e-12)
        assert row.hac_se == pytest.approx(se, rel=1e-12)
        assert row.hac_z == pytest.approx(z, rel=1e-12)
        assert row.hac_p_value == pytest.approx(2 * norm.sf(abs(z)), rel=1e-12)
        assert np.isnan(row.hac_t)


@pytest.mark.parametrize("horizon", [1, 3])
def test_delay_profile_time_series_matches_independent_delayed_labels(panel, config, horizon):
    factor, prices, config = _delayed_panel(panel, config)
    scores, values = factor.to_numpy(), prices.to_numpy()
    labels = oracles.returns(values, horizon, delay=2)
    profile = evaluate(factor, prices, config).delay_profile
    # Only labels that end inside the window take part: the last horizon + delay rows have none.
    mature = len(values) - horizon - 2
    x, y = scores[:mature], labels[:mature]
    dof = min(floor(0.4 * mature ** (2 / 3)), mature // (2 * horizon))
    for method in ("spearman", "pearson", "cosine"):
        ics = [oracles.correlation(x[:, j], y[:, j], method) for j in range(x.shape[1])]
        shares = np.column_stack(
            [
                np.array(oracles.products(x[:, j], y[:, j], method))
                / np.sum(np.isfinite(x[:, j]) & np.isfinite(y[:, j]))
                for j in range(x.shape[1])
            ]
        )
        se = np.sqrt(mature * oracles.ewc(shares.mean(axis=1)[:, None], dof))[0]
        t = np.mean(ics) / se
        row = profile.query(
            "analysis == 'ts' and method == @method and horizon == @horizon and delay == 2"
        ).iloc[0]
        assert (row.n_valid, row.n_total) == (x.shape[1], x.shape[1])
        assert row["mean"] == pytest.approx(np.mean(ics), rel=1e-12)
        assert row.hac_se == pytest.approx(se, rel=1e-12)
        assert row.hac_t == pytest.approx(t, rel=1e-12)
        assert row.hac_p_value == pytest.approx(2 * student.sf(abs(t), dof), rel=1e-12)
        assert np.isnan(row.hac_z)


def _same_rows(profile, analysis, delay, summary):
    """The profile's rows of one analysis and delay hold the summary's values, unchanged."""
    rows = profile.query("analysis == @analysis and delay == @delay")
    assert rows.method.tolist() == summary.method.tolist()
    counts = {"cs": ["n_periods", "total_periods"], "ts": ["n_assets", "total_assets"]}[analysis]
    statistic = {"cs": "hac_z", "ts": "hac_t"}[analysis]
    np.testing.assert_array_equal(
        rows[
            ["horizon", "mean", "n_valid", "n_total", "hac_se", statistic, "hac_p_value"]
        ].to_numpy(dtype=float),
        summary[["horizon", "mean", *counts, "hac_se", statistic, "hac_p_value"]].to_numpy(
            dtype=float
        ),
    )


def test_delay_profile_rows_of_the_evaluated_delay_are_the_summaries(panel, config):
    result = evaluate(*panel, config.model_copy(update={"delay": 1, "delay_profile": (3, 0)}))
    profile = result.delay_profile
    assert list(profile) == [
        "horizon",
        "analysis",
        "method",
        "delay",
        "mean",
        "n_valid",
        "n_total",
        "hac_se",
        "hac_z",
        "hac_t",
        "hac_p_value",
    ]
    # One row per horizon, analysis, method and delay, so that each mean reads as a profile.
    keys = [
        (h, a, m, d)
        for h in (1, 3)
        for a, methods in [
            ("cs", ["spearman", "pearson"]),
            ("ts", ["spearman", "pearson", "cosine"]),
        ]
        for m in methods
        for d in (0, 1, 3)
    ]
    assert list(profile[["horizon", "analysis", "method", "delay"]].itertuples(index=False)) == keys
    _same_rows(profile, "cs", 1, result.summary)
    _same_rows(profile, "ts", 1, result.time_series.summary)


@pytest.mark.parametrize(
    ("delay", "other", "cs", "ts"),
    [
        (0, 1, "return", "return"),
        (1, 0, "vol_scaled", "vol_scaled"),
        (0, 4, "return", "vol_scaled"),
    ],
)
def test_delay_profile_reports_what_an_evaluation_at_that_delay_summarises(
    panel, config, delay, other, cs, ts
):
    # The same volatility serves every delay: it is known at the score's timestamp.
    options = {"target": cs, "time_series": config.time_series.model_copy(update={"target": ts})}
    config = config.model_copy(update={**options, "delay": delay, "delay_profile": (other,)})
    profile = evaluate(*panel, config).delay_profile
    separate = evaluate(*panel, config.model_copy(update={"delay": other, "delay_profile": ()}))
    _same_rows(profile, "cs", other, separate.summary)
    _same_rows(profile, "ts", other, separate.time_series.summary)


def test_delay_profile_absent_by_default_and_outside_metrics(panel, config, progress_log):
    plain = evaluate(*panel, config)
    assert plain.delay_profile is None and plain.to_dict()["delay_profile"] is None
    progress, events = progress_log
    profiled = evaluate(
        *panel, config.model_copy(update={"delay_profile": (1, 2)}), progress=progress
    )
    assert profiled.metrics() == plain.metrics()
    same_frame(profiled.summary, plain.summary)
    assert ("open", "Delay profile", 2) in events
    doc = profiled.to_dict()
    json.dumps(doc, allow_nan=False)
    stored = doc["delay_profile"]
    assert list(stored) == list(profiled.delay_profile)
    assert stored["delay"] == profiled.delay_profile.delay.tolist()
    assert stored["hac_z"] == [
        None if np.isnan(v) else v for v in profiled.delay_profile.hac_z.tolist()
    ]
