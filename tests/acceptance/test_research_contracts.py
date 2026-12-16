import json

import numpy as np
import pandas as pd
import pytest

import alphatonic
from alphatonic import Study, TrialInputs, evaluate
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


def _variant(x, parameters):
    # The test's own rule for building a variant's scores from its parameters.
    return x.shift(parameters.get("lag", 0)) * parameters.get("sign", 1)


def test_recomputed_study_counts_every_trial_with_fresh_numbers(
    panel, config, tmp_path, monkeypatch
):
    x, p = panel
    holdout = pd.Timestamp("2024-03-11", tz="UTC")
    variants = [
        {"signal": "a", "parameters": {"lag": 0}, "report": True},
        {
            "signal": "a",
            "parameters": {"lag": 1},
            "context": {"Returns": "close to close"},
            "note": "lagged",
            "versions": {"code": "abc123"},
        },
        {
            "signal": "b",
            "family": "reversal",
            "summary": "bets on reversal",
            "parameters": {"sign": -1},
        },
        {"signal": "a", "parameters": {"lag": 0}, "holdout": True},
        {"signal": "b2", "family": "reversal", "parameters": {"sign": -1, "lag": 2}},
    ]
    counts = {"a": 3, "reversal": 2}
    old = Study(tmp_path / "old", holdout_start=holdout, name="Research")
    # The trials were saved by an earlier release, whose numbers the upgrade makes stale.
    with monkeypatch.context() as earlier:
        earlier.setattr("alphatonic.study._version", lambda: "0.0.1")
        for variant in variants:
            old.evaluate(_variant(x, variant["parameters"]), p, config, **variant)
    for path in (tmp_path / "old").glob("*/record.json"):
        record = json.loads(path.read_text(encoding="utf-8"))
        record["metrics"] = {name: value / 2 for name, value in record["metrics"].items()}
        path.write_text(json.dumps(record), encoding="utf-8")
    sources = sorted(old.trials(), key=lambda trial: trial.created_at)
    before = {f: f.read_bytes() for f in (tmp_path / "old").rglob("*") if f.is_file()}

    def rebuild(trial, options):
        return TrialInputs(factor=_variant(x, trial.parameters), prices=p)

    recomputed = old.recompute(tmp_path / "new", rebuild)

    assert before == {f: f.read_bytes() for f in (tmp_path / "old").rglob("*") if f.is_file()}
    new = Study(tmp_path / "new", holdout_start=holdout)
    assert sorted(t.id for t in new.trials()) == sorted(t.id for t in recomputed)
    assert new.recomputed_from() == {t.id: s.id for t, s in zip(recomputed, sources, strict=True)}
    board = new.board(horizon=1)
    for trial, source, variant in zip(recomputed, sources, variants, strict=True):
        assert source.parameters == variant["parameters"]
        for field in [
            "signal",
            "family",
            "summary",
            "parameters",
            "sample",
            "holdout_start",
            "start",
            "end",
            "horizons",
            "delay",
            "assets",
            "bar_seconds",
            "data_fingerprint",
            "context",
            "note",
        ]:
            assert getattr(trial, field) == getattr(source, field), field
        assert trial.versions == {
            **variant.get("versions", {}),
            "alphatonic": alphatonic.__version__,
        }
        assert trial.created_at > sources[-1].created_at
        provenance = json.loads((tmp_path / "new" / trial.id / "recomputed_from.json").read_text())
        assert provenance == {
            "format_version": 1,
            "study": str((tmp_path / "old").resolve()),
            "trial": source.id,
        }
        stored = tmp_path / "new" / trial.id / "tearsheet.html"
        assert stored.is_file() == variant.get("report", False)
        if stored.is_file():
            assert "Research" in stored.read_text(encoding="utf-8")

        # Expected statistics come from evaluating the variant directly on the window the study's
        # holdout rule gives it, and from the counts of the variants above.
        window = {"start": holdout} if variant.get("holdout") else {"end": holdout}
        direct = evaluate(_variant(x, variant["parameters"]), p, config.model_copy(update=window))
        cs_p = direct.summary.set_index(["horizon", "method"]).loc[(1, "spearman"), "hac_p_value"]
        ts = direct.time_series.summary.set_index(["horizon", "method"])
        ts_p = ts.loc[(1, "spearman"), "hac_p_value"]
        assert np.isfinite(cs_p) and np.isfinite(ts_p)
        trials = counts[variant.get("family", variant["signal"])]
        row = board.loc[trial.id]
        assert row.trials == trials
        assert row.holdout_uses == (1 if row.family == "a" else 0)
        assert row.cs_p == pytest.approx(cs_p, rel=1e-12)
        assert row.adjusted_p == pytest.approx(min(1.0, cs_p * trials), rel=1e-12)
        assert row.ts_p == pytest.approx(ts_p, rel=1e-12)
        assert row.ts_adjusted_p == pytest.approx(min(1.0, ts_p * trials), rel=1e-12)
