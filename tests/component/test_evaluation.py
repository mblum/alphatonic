import json

import numpy as np
import pandas as pd
import pytest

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


def test_to_dict_holds_the_diagnostic_tables_and_null_for_absent_ones(panel, config):
    factor, prices = panel
    plain = evaluate(*panel, config).to_dict()
    assert list(plain["diagnostics"]) == [
        "concentration",
        "calendar",
        "groups",
        "regimes",
        "data_quality",
    ]
    assert plain["diagnostics"]["groups"] is None and plain["diagnostics"]["regimes"] is None
    result = evaluate(
        factor,
        prices,
        config,
        groups={asset: "all" for asset in prices},
        regimes=pd.Series("all", index=prices.index),
    )
    doc = result.to_dict()
    json.dumps(doc, allow_nan=False)
    for name, table in result.diagnostics().items():
        stored = doc["diagnostics"][name]
        assert list(stored) == list(table) and all(len(v) == len(table) for v in stored.values())
    concentration = doc["diagnostics"]["concentration"]
    assert concentration["best_month"][0].endswith("-01T00:00:00+00:00")
    # The metrics, which feed a study's board, leave the diagnostics out.
    assert result.metrics() == evaluate(*panel, config).metrics()
