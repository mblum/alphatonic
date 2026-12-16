import numpy as np
import pandas as pd
import pytest

from alphatonic import Study, evaluate
from tests.support.assertions import same_frame


@pytest.mark.parametrize("sign", [1, -1, 0])
def test_known_cross_sectional_association(sign, config):
    index = pd.date_range("2024-01-01", periods=6, tz="UTC")
    score = np.array([-1.0, 0, 1])
    returns = np.array([0.01, -0.02, 0.01]) if sign == 0 else sign * 0.01 * score
    p = pd.DataFrame(100 * (1 + returns) ** np.arange(6)[:, None], index=index, columns=list("abc"))
    x = pd.DataFrame(np.tile(score, (6, 1)), index=index, columns=list("abc"))
    result = evaluate(x, p, config.model_copy(update={"horizons": (1,)}))
    assert result.periods.n_pairs.tolist() == [3] * 5 + [0]
    np.testing.assert_allclose(result.ic("pearson").iloc[:5, 0], sign, atol=2e-12)


def test_bounded_evaluation_ignores_future_prices(panel, config):
    x, p = panel
    config = config.model_copy(update={"end": p.index[50]})
    a = evaluate(x, p, config)
    changed = p.copy()
    changed.iloc[50:] *= 3
    b = evaluate(x, changed, config)
    for name in ["periods", "summary", "quantiles"]:
        same_frame(getattr(a, name), getattr(b, name))
    for name, table in a.time_series.tables().items():
        same_frame(table, b.time_series.tables()[name])
    for h, labels in a.forward_returns.items():
        assert labels.iloc[-h:].isna().all().all()


def test_constant_nonzero_position_has_cosine_but_no_centred_ic(panel, config):
    x, p = panel
    result = evaluate(x * 0 + 0.1, p, config)
    assert result.periods.spearman.isna().all()
    rows = result.time_series.assets
    assert rows.loc[rows.method == "pearson", "status"].eq("constant_signal").all()
    assert rows.loc[rows.method == "cosine", "ic"].notna().all()


def test_holdout_labels_end_before_boundary(panel, config, tmp_path):
    s = Study(tmp_path, holdout_start=panel[1].index[50])
    trial = s.evaluate(*panel, config, signal="bounded")
    loaded = s.evaluation(trial.id)
    assert loaded.periods.timestamp.max() < s.holdout_start
    for h in config.horizons:
        rows = loaded.periods.loc[loaded.periods.horizon == h]
        assert rows.tail(h).n_pairs.eq(0).all()


@pytest.mark.property
def test_generated_panels_column_permutations_and_missing_pairs(config):
    # Fixed independent streams make panel-level metamorphic failures reproducible.
    from tests.support.oracles import correlation
    from tests.support.panels import market

    for seed in range(8):
        x, p = market(24, 4, seed)
        x.iloc[seed::5, seed % 4] = np.nan
        p.iloc[(seed + 2) :: 9, (seed + 1) % 4] = np.nan
        a = evaluate(x, p, config)
        order = list(reversed(x.columns))
        b = evaluate(x[order], p[order], config)
        same_frame(a.periods, b.periods)
        for row in a.periods.itertuples():
            timestamp = x.index.get_loc(row.timestamp)
            horizon = row.horizon
            pairs = []
            for asset in x:
                if timestamp + horizon >= len(p):
                    continue
                path = p[asset].iloc[timestamp : timestamp + horizon + 1].to_numpy()
                score = x[asset].iloc[timestamp]
                if np.isfinite(score) and np.isfinite(path).all():
                    pairs.append((score, path[-1] / path[0] - 1))
            assert row.n_pairs == len(pairs)
            if row.status == "valid":
                scores, labels = zip(*pairs, strict=True)
                assert row.spearman == pytest.approx(
                    correlation(scores, labels, "spearman"), abs=2e-12
                )


def test_known_time_series_positive_negative_and_zero_association(config):
    index = pd.date_range("2024-01-01", periods=7, tz="UTC")
    score = np.array([-1, 0, 1, -1, 0, 1, 0.0])
    raw = np.array([0.01, -0.02, 0.01, 0.01, -0.02, 0.01])
    prices = np.column_stack(
        [
            np.r_[100, 100 * np.cumprod(1 + 0.01 * score[:-1])],
            np.r_[100, 100 * np.cumprod(1 - 0.01 * score[:-1])],
            np.r_[100, 100 * np.cumprod(1 + raw)],
        ]
    )
    p = pd.DataFrame(prices, index=index, columns=list("abc"))
    x = pd.DataFrame(np.tile(score[:, None], (1, 3)), index=index, columns=p.columns)
    result = evaluate(x, p, config.model_copy(update={"horizons": (1,)}))
    pearson = result.time_series.assets.loc[
        result.time_series.assets.method == "pearson"
    ].set_index("asset")
    np.testing.assert_allclose(pearson.ic, [1, -1, 0], atol=2e-12)
    assert pearson.n_pairs.tolist() == [6, 6, 6]


def test_residual_target_strips_benchmark_timing_and_matches_independent_oracle(config):
    # A researcher asks whether a crypto signal is more than bitcoin beta. Four assets move with
    # a benchmark (betas 0.5 to 1.5) plus their own noise; the scores know the benchmark's next
    # return and nothing about the assets' own moves. Every IC of the residual target must equal
    # the correlation of the scores with residuals built by the scalar oracles from the prices.
    from tests.support import oracles

    rng = np.random.default_rng(2024)
    n, betas = 160, np.array([0.5, 0.9, 1.2, 1.5])
    index = pd.date_range("2024-01-01", periods=n, freq="h", tz="UTC")
    market = 0.01 * rng.standard_normal(n)
    returns = market[:, None] * betas + 0.006 * rng.standard_normal((n, len(betas)))
    benchmark = 100 * np.cumprod(1 + market)
    benchmark[60:63] = np.nan
    prices = 100 * np.cumprod(1 + returns, axis=0)
    prices[100:102, 2] = np.nan
    scores = np.tile(np.r_[market[1:], np.nan][:, None], (1, len(betas)))
    scores += 0.004 * rng.standard_normal(scores.shape)
    columns = [f"coin{j}" for j in range(len(betas))]
    x = pd.DataFrame(scores, index=index, columns=columns)
    p = pd.DataFrame(prices, index=index, columns=columns)
    options = config.time_series.model_copy(update={"target": "residual"})
    config = config.model_copy(
        update={"target": "residual", "beta_span": 30, "beta_min_bars": 10, "time_series": options}
    )
    result = evaluate(x, p, config, benchmark=pd.Series(benchmark, index=index, name="BTC"))
    returns_only = options.model_copy(update={"target": "return"})
    raw = evaluate(
        x, p, config.model_copy(update={"target": "return", "time_series": returns_only})
    )

    beta = np.column_stack([oracles.beta(column, benchmark, 30, 10) for column in prices.T])
    assets = result.time_series.assets.set_index(["horizon", "method", "asset"])
    for h in config.horizons:
        residual = oracles.returns(prices, h) - beta * oracles.returns(benchmark[:, None], h)
        for method in ["spearman", "pearson", "cosine"]:
            for j, asset in enumerate(columns):
                expected = oracles.correlation(scores[:, j], residual[:, j], method)
                assert assets.loc[(h, method, asset), "ic"] == pytest.approx(expected, abs=2e-12)
        periods = result.periods.loc[result.periods.horizon == h].reset_index(drop=True)
        for t, row in periods.iterrows():
            expected = oracles.correlation(scores[t], residual[t], "spearman")
            assert row.spearman == pytest.approx(expected, abs=2e-12, nan_ok=True)
        assert periods.status.eq("valid").sum() > 100
    # The timing that the raw return rewards is gone from the residual.
    summary = {
        name: frame.time_series.summary.set_index(["horizon", "method"])["mean"]
        for name, frame in [("residual", result), ("return", raw)]
    }
    assert summary["return"][1, "pearson"] > 0.5
    assert abs(summary["residual"][1, "pearson"]) < 0.15
