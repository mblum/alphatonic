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


def test_time_series_judges_assets_on_their_listed_life(config):
    from tests.support.oracles import correlation, returns

    # Sixty daily bars; the window starts at row 10, so rows 0-9 are earlier history. Horizon 2:
    # the window's 50 rows hold 48 labels that end inside it.
    index = pd.date_range("2024-01-01", periods=60, tz="UTC")
    names = ["steady", "listed", "delisted", "outage", "gone"]
    rng = np.random.default_rng(23)
    prices = 100 * np.cumprod(1 + 0.01 * rng.normal(size=(60, 5)), axis=0)
    rows = np.arange(60)[:, None]
    priced = np.column_stack(
        [
            rows[:, 0] >= 0,
            rows[:, 0] >= 30,  # listed at row 30, the window's 21st bar
            rows[:, 0] <= 34,  # last price at row 34
            (rows[:, 0] < 10) | (rows[:, 0] >= 30),  # priced before the window, then 20 missing
            rows[:, 0] <= 5,  # gone before the window starts
        ]
    )
    p = pd.DataFrame(np.where(priced, prices, np.nan), index=index, columns=names)
    x = pd.DataFrame(np.where(priced, rng.normal(size=(60, 5)), np.nan), index=index, columns=names)
    options = config.time_series.model_copy(update={"min_coverage": 0.8})
    result = evaluate(
        x,
        p,
        config.model_copy(update={"horizons": (2,), "start": index[10], "time_series": options}),
    )
    assets = result.time_series.assets.loc[result.time_series.assets.method == "pearson"]
    assets = assets.set_index("asset")
    # "listed" can label its 28 rows from row 30; "delisted" the 23 rows up to row 32; "outage"
    # is judged on all 48 rows, since its earlier prices make the 20 missing rows a gap.
    assert assets.n_expected.tolist() == [48, 28, 23, 48, 0]
    assert assets.n_pairs.tolist() == [48, 28, 23, 28, 0]
    assert assets.status.tolist() == ["valid", "valid", "valid", "low_coverage", "short_listing"]
    assert assets.loc["outage", "pair_coverage"] == pytest.approx(28 / 48)
    assert np.isnan(assets.loc["gone", "pair_coverage"])
    labels = returns(p.to_numpy(), 2)
    for j, name in enumerate(names[:3]):
        assert assets.loc[name, "ic"] == pytest.approx(
            correlation(x.iloc[10:58, j], labels[10:58, j], "pearson"), rel=1e-12
        )
    summary = result.time_series.summary.set_index("method").loc["pearson"]
    assert summary.n_assets == 3 and summary.total_assets == 5
    assert summary.mean_pair_coverage == pytest.approx((1 + 1 + 1 + 28 / 48) / 4)


def test_point_in_time_universe_counts_only_members(config, tmp_path):
    from tests.support.oracles import correlation, returns

    # Eight assets; at each bar the universe holds the five with the largest trailing "volume",
    # which drifts, so assets join and leave. Prices and scores exist throughout.
    index = pd.date_range("2024-01-01", periods=80, tz="UTC")
    names = [f"a{j}" for j in range(8)]
    rng = np.random.default_rng(29)
    prices = pd.DataFrame(
        100 * np.cumprod(1 + 0.01 * rng.normal(size=(80, 8)), axis=0), index=index, columns=names
    )
    x = pd.DataFrame(rng.normal(size=(80, 8)), index=index, columns=names)
    volume = np.cumsum(rng.normal(size=(80, 8)), axis=0)
    ranks = (-volume).argsort(axis=1).argsort(axis=1)
    universe = pd.DataFrame(ranks < 5, index=index, columns=names)
    share = universe.mean()
    assert universe.sum(axis=1).eq(5).all() and share.between(0, 1, inclusive="neither").any()
    assert share.min() == 0  # one asset never makes the universe
    result = evaluate(x, prices, config.model_copy(update={"horizons": (1,)}), universe=universe)
    assert result.universe

    labels = returns(prices.to_numpy(), 1)
    member = universe.to_numpy()
    periods = result.periods.set_index("timestamp")
    assert periods.n_available.eq(5).all()
    for t in (0, 17, 41, 78):
        chosen = member[t]
        row = periods.loc[index[t]]
        assert row.n_pairs == 5
        for method in ("spearman", "pearson"):
            assert row[method] == pytest.approx(
                correlation(x.to_numpy()[t, chosen], labels[t, chosen], method), rel=1e-12
            )
    assert np.isnan(periods.loc[index[79], "spearman"])  # the last bar has no label

    # An asset's time-series IC uses its member bars, and those are its expected bars.
    assets = result.time_series.assets
    assets = assets.loc[assets.method == "pearson"].set_index("asset")
    for j, name in enumerate(names):
        rows = member[:79, j]
        assert assets.loc[name, "n_expected"] == assets.loc[name, "n_pairs"] == rows.sum()
        if not rows.any():
            assert assets.loc[name, "status"] == "short_membership"
            assert np.isnan(assets.loc[name, "pair_coverage"])
            continue
        assert assets.loc[name, "ic"] == pytest.approx(
            correlation(x.to_numpy()[:79, j][rows], labels[:79, j][rows], "pearson"), rel=1e-12
        )

    # A universe that holds every asset throughout changes nothing but the flag.
    everyone = evaluate(x, prices, config, universe=pd.DataFrame(True, index=index, columns=names))
    plain = evaluate(x, prices, config)
    for name in ("periods", "summary", "quantiles"):
        same_frame(getattr(everyone, name), getattr(plain, name))
    for name, table in plain.time_series.tables().items():
        same_frame(everyone.time_series.tables()[name], table)
    for name, table in plain.persistence.tables().items():
        same_frame(everyone.persistence.tables()[name], table)
    assert everyone.universe and not plain.universe

    # A study records the universe in the evaluation and in the data fingerprint.
    study = Study(tmp_path)
    with_universe = study.evaluate(x, prices, config, universe=universe, signal="noise")
    without = study.evaluate(x, prices, config, signal="noise")
    assert with_universe.data_fingerprint != without.data_fingerprint
    assert study.evaluation(with_universe.id).universe
    assert not study.evaluation(without.id).universe
