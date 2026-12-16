import json

import numpy as np
import pandas as pd
import pytest

from alphatonic import evaluate, forward_returns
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
    targets = _targets(a.forward_returns, panel_data, config).by_analysis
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


def _residual_targets(factor, prices, benchmark, config):
    from alphatonic.evaluation import _targets
    from alphatonic.inputs import prepare

    labels = {h: forward_returns(prices, h, config.delay) for h in config.horizons}
    return _targets(labels, prepare(factor, prices, config, benchmark), config).by_analysis


def test_residual_labels_hand_computed_with_delay_and_benchmark_gap(config):
    # The asset's one-bar return is twice the benchmark's on every bar, so every weighted line
    # has slope 2. With span 3 and two minimum bars the beta exists from row 2; the benchmark has
    # no price on row 8, so rows 8 to 10 have too little recent weight (0.98, 0.49 and 1.25 of the
    # 1.5 needed) and row 11 has it again. With delay 1 and horizon 2 the label of row t spans rows
    # t + 1 to t + 3, and (1 + 2a)(1 + 2b) - 1 - 2((1 + a)(1 + b) - 1) = 2ab for one-bar
    # returns a and b. Rows 2, 3 and 4 have a beta and a benchmark path; rows 5 to 8 cross the
    # gap, rows 9 to 11 have no label, and rows 0 and 1 no beta.
    moves = np.array([0.1, -0.05, 0.02, 0.04, -0.1, 0.05, 0.03, 0.02, -0.04, 0.06, 0.01])
    index = pd.date_range("2024-01-01", periods=12, freq="D", tz="UTC")
    benchmark = pd.Series(100 * np.cumprod(np.r_[1, 1 + moves]), index=index, name="index")
    benchmark.iloc[8] = np.nan
    prices = pd.DataFrame({"a": 100 * np.cumprod(np.r_[1, 1 + 2 * moves])}, index=index)
    factor = pd.DataFrame({"a": np.arange(12.0)}, index=index)
    options = config.time_series.model_copy(update={"target": "residual"})
    config = config.model_copy(
        update={
            "horizons": (2,),
            "delay": 1,
            "beta_span": 3,
            "beta_min_bars": 2,
            "time_series": options,
        }
    )
    expected = np.full(12, np.nan)
    expected[2:5] = [2 * 0.04 * -0.1, 2 * -0.1 * 0.05, 2 * 0.05 * 0.03]
    targets = _residual_targets(factor, prices, benchmark, config)
    same_numbers(targets["time_series"][2]["a"].to_numpy(), expected)
    result = evaluate(factor, prices, config, benchmark=benchmark)
    beta = np.where(np.isin(np.arange(12), [0, 1, 8, 9, 10]), np.nan, 2.0)
    same_numbers(result.beta["a"].to_numpy(), beta)
    assert result.benchmark == "index" and result.residual_volatility is None
    assert result.volatility is None
    assert result.forward_returns[2]["a"].notna().sum() == 9  # the labels stay raw returns


@pytest.mark.parametrize(
    ("cs", "ts"),
    [
        ("residual", "residual_vol_scaled"),
        ("residual_vol_scaled", "return"),
        ("vol_scaled", "residual"),
    ],
)
def test_residual_targets_and_estimates_follow_the_oracles(panel, config, cs, ts):
    factor, prices = panel
    prices = prices.copy()
    prices.iloc[40:43, 0] = np.nan  # an asset's gap
    prices.iloc[50:76, 1] = prices.iloc[50, 1]  # a stale asset price
    rng = np.random.default_rng(9)
    market = 100 * np.cumprod(1 + 0.01 * rng.standard_normal(len(prices)))
    market[60:64] = np.nan  # the benchmark's gap
    benchmark = pd.Series(market, index=prices.index, name="market")
    config = config.model_copy(
        update={
            "target": cs,
            "beta_span": 20,
            "beta_min_bars": 10,
            "time_series": config.time_series.model_copy(update={"target": ts}),
        }
    )
    values = prices.to_numpy()
    beta = np.column_stack([oracles.beta(column, market, 20, 10) for column in values.T])
    residual_vol = np.column_stack(
        [
            oracles.residual_volatility(column, market, list(beta[:, j]), 60, 20)
            for j, column in enumerate(values.T)
        ]
    )
    # The oracle's beta has a warm-up, expires across the benchmark's gap and the stale price.
    assert np.isnan(beta[:10]).all() and np.isfinite(beta[10:55]).all()
    assert np.isnan(beta[64]).all() and np.isnan(beta[55:85, 1]).all()
    assert np.isfinite(beta[85:]).all()
    expected = {}
    for h in config.horizons:
        labels = oracles.returns(values, h)
        residual = labels - beta * oracles.returns(market[:, None], h)
        expected[h] = {
            "return": labels,
            "residual": residual,
            "residual_vol_scaled": residual / (residual_vol * np.sqrt(h)),
        }

    targets = _residual_targets(factor, prices, benchmark, config)
    for h in config.horizons:
        for analysis, kind in [("cross_sectional", cs), ("time_series", ts)]:
            if kind != "vol_scaled":
                same_numbers(targets[analysis][h].to_numpy(), expected[h][kind])
    result = evaluate(factor, prices, config, benchmark=benchmark)
    same_numbers(result.beta.to_numpy(), beta)
    if "residual_vol_scaled" in (cs, ts):
        same_numbers(result.residual_volatility.to_numpy(), residual_vol)
    else:
        assert result.residual_volatility is None
    assert (result.volatility is None) == ("vol_scaled" not in (cs, ts))


def test_benchmark_among_the_assets_gets_zero_residual_statuses_not_noise(panel, config):
    factor, prices = panel
    benchmark = prices["asset0"].rename("asset0")
    options = config.time_series.model_copy(update={"target": "residual"})
    config = config.model_copy(
        update={"beta_span": 20, "beta_min_bars": 10, "time_series": options}
    )
    result = evaluate(factor, prices, config, benchmark=benchmark)
    assert (result.beta["asset0"].dropna() == 1.0).all()
    rows = result.time_series.assets.set_index(["asset", "method"]).status.sort_index()
    for method, status in [
        ("spearman", "constant_returns"),
        ("pearson", "constant_returns"),
        ("cosine", "zero_returns"),
    ]:
        assert rows.loc["asset0", method].eq(status).all()  # at every horizon
    assert (rows.drop("asset0", level="asset") == "valid").all()
    # With the residual scaled by its own volatility, that volatility has no estimate.
    options = options.model_copy(update={"target": "residual_vol_scaled"})
    scaled = evaluate(
        factor, prices, config.model_copy(update={"time_series": options}), benchmark=benchmark
    )
    rows = scaled.time_series.assets.set_index(["asset", "method"]).sort_index()
    assert scaled.residual_volatility["asset0"].isna().all()
    assert rows.loc["asset0"].status.eq("insufficient_pairs").all()
    assert rows.loc["asset0"].n_pairs.eq(0).all()
