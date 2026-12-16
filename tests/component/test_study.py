import json
from pathlib import Path

import pandas as pd
import pytest
from pydantic import ValidationError

from alphatonic import HoldoutError, Study, UnknownTrialError
from alphatonic.study import Trial, _fingerprint


def test_holdout_exact_boundary_and_crossing_rejection(tmp_path):
    s = Study(tmp_path, holdout_start="2024-02-01")
    boundary = pd.Timestamp("2024-02-01", tz="UTC")
    assert s.window() == (None, boundary)
    assert s.window(holdout=True) == (boundary, None)
    for kwargs in [
        {"end": "2024-02-02"},
        {"start": "2024-01-31", "holdout": True},
        {"start": "2024-02-01"},
        {"start": "2024-02-02", "end": "2024-02-01", "holdout": True},
    ]:
        with pytest.raises(HoldoutError):
            s.window(**kwargs)
    with pytest.raises(HoldoutError):
        Study(tmp_path).window(holdout=True)


def test_repeated_variants_preserve_family_counts_across_samples(panel, config, tmp_path):
    s = Study(tmp_path, holdout_start="2024-02-01", name="Research")
    records = [
        s.evaluate(
            *panel,
            config,
            signal="Signal / <name>",
            family="idea",
            parameters={"a": 1},
            holdout=holdout,
        )
        for holdout in [False, False, True]
    ]
    assert len({t.id for t in records}) == 3
    fresh = Study(tmp_path)
    assert len(fresh.trials()) == 3
    assert all(t.data_fingerprint == records[0].data_fingerprint for t in records)
    board = fresh.board(sort="adjusted_p")
    assert board.trials.tolist() == [3, 3, 3]
    assert board.holdout_uses.tolist() == [1, 1, 1]
    for row in board.itertuples():
        if pd.notna(row.cs_p):
            assert row.adjusted_p == pytest.approx(min(1, row.cs_p * 3))
    doc = fresh.to_dict()
    json.dumps(doc, allow_nan=False)
    assert doc["families"] == {"idea": {"trials": 3, "holdout_uses": 1}}
    assert set(doc["horizons"]) == set(config.horizons)
    for trial in records:
        loaded = fresh.evaluation(trial.id)
        assert loaded.start == trial.start and loaded.end == trial.end
    with pytest.raises(ValueError, match="sort"):
        fresh.board(sort="parameters")
    with pytest.raises(ValueError, match="board columns"):
        s.evaluate(*panel, config, signal="x", context={"id": "bad"})
    with pytest.raises(TypeError):
        s.evaluate(*panel, config, signal="x", horizons=[1])


def test_tearsheet_shows_family_count_now_and_written_page_the_count_then(panel, config, tmp_path):
    s = Study(tmp_path)
    first = s.evaluate(*panel, config, signal="a", family="idea", report=True)
    s.evaluate(*panel, config, signal="other")
    second = s.evaluate(*panel, config, signal="b", family="idea")
    assert s.board().loc[first.id, "trials"] == 2
    assert "2 of idea; this one was number 1" in s.render_tearsheet(first.id)
    assert "2 of idea, this one included" in s.render_tearsheet(second.id)
    written = (tmp_path / first.id / "tearsheet.html").read_text(encoding="utf-8")
    assert "1 of idea when it ran, this one included" in written


@pytest.mark.parametrize("identifier", ["../x", "%2e%2e", "unknown", "/etc/passwd", "a/b", ""])
def test_unknown_and_unsafe_identifiers_refused(tmp_path, identifier):
    with pytest.raises(UnknownTrialError):
        Study(tmp_path).trial(identifier)


def test_unreadable_partial_legacy_future_and_extra_records(tmp_path, panel, config):
    s = Study(tmp_path)
    assert s.trials() == [] and s.board().empty
    trial = s.evaluate(*panel, config, signal="a")
    data = trial.model_dump(mode="json")
    data.pop("family")
    data["extra"] = "allowed"
    assert Trial.model_validate(data).family == "a"
    data["format_version"] = 99
    with pytest.raises(ValidationError):
        Trial.model_validate(data)
    bad = tmp_path / "bad"
    bad.mkdir()
    (bad / "record.json").write_text("{")
    partial = tmp_path / "abandoned"
    partial.mkdir()
    (partial / "record.json.partial").write_text("{}")
    assert len(s.trials()) == 1
    assert s.unreadable() == [bad / "record.json"]
    assert s.to_dict()["unreadable"] == ["bad/record.json"]


def test_failure_before_record_commit_does_not_count(panel, config, tmp_path, monkeypatch):
    from alphatonic import Evaluation

    s = Study(tmp_path)
    original = s.evaluate(*panel, config, signal="ok")
    record = tmp_path / original.id / "record.json"
    before = record.read_bytes()

    def fail(*args, **kwargs):
        raise OSError("injected save failure")

    monkeypatch.setattr(Evaluation, "save", fail)
    with pytest.raises(OSError, match="injected"):
        s.evaluate(*panel, config, signal="fails")
    assert [t.id for t in s.trials()] == [original.id]
    assert record.read_bytes() == before


def test_fingerprint_tracks_raw_values_index_and_labels(panel):
    x, p = panel
    expected = _fingerprint(x, p)
    assert expected == _fingerprint(x.copy(), p.copy())
    for changed in [
        x + 1,
        x.rename(columns=lambda c: c + "new"),
        x.set_axis(x.index + pd.Timedelta(1, "h")),
    ]:
        assert _fingerprint(changed, p) != expected


def test_forced_identifier_collision_refuses_overwrite(panel, config, tmp_path, monkeypatch):
    from datetime import UTC, datetime
    from types import SimpleNamespace

    class FixedClock:
        @classmethod
        def now(cls, tz):
            return datetime(2024, 6, 1, tzinfo=UTC)

    monkeypatch.setattr("alphatonic.study.datetime", FixedClock)
    monkeypatch.setattr("alphatonic.study.uuid4", lambda: SimpleNamespace(hex="abcdef012345"))
    s = Study(tmp_path)
    first = s.evaluate(*panel, config, signal="collision")
    before = {p.relative_to(tmp_path): p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    with pytest.raises(FileExistsError):
        s.evaluate(panel[0] * -1, panel[1], config, signal="collision")
    assert [t.id for t in s.trials()] == [first.id]
    assert before == {
        p.relative_to(tmp_path): p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()
    }


@pytest.mark.parametrize("failure", ["report", "rename"])
def test_failed_report_or_record_rename_has_no_commit(
    panel, config, tmp_path, monkeypatch, failure
):
    from alphatonic import Evaluation

    def fail(*args, **kwargs):
        raise OSError("injected commit failure")

    if failure == "report":
        monkeypatch.setattr(Evaluation, "tearsheet", fail)
    else:
        monkeypatch.setattr(Path, "replace", fail)
    study = Study(tmp_path)
    with pytest.raises(OSError, match="injected"):
        study.evaluate(*panel, config, signal="failed", report=failure == "report")
    assert study.trials() == []
    assert not list(tmp_path.glob("*/record.json"))
    if failure == "rename":
        assert list(tmp_path.glob("*/record.json.partial"))


def test_holdout_clamps_actual_end_and_rejects_empty_data_window(panel, config, tmp_path):
    study = Study(tmp_path, holdout_start="2030-01-01")
    trial = study.evaluate(*panel, config, signal="clamped")
    assert trial.end == panel[1].index[-1] + pd.Timedelta(1, "D")
    with pytest.raises(ValueError, match="prices end"):
        study.evaluate(*panel, config, signal="outside", holdout=True)
    assert "Study(" in repr(study)


def test_hand_authored_record_loaded_by_fresh_study(tmp_path):
    import shutil

    source = Path(__file__).parents[1] / "data/studies/v1"
    shutil.copytree(source, tmp_path / "records")
    study = Study(tmp_path / "records")
    records = study.trials()
    assert len(records) == 1 and records[0].family == "manual"
    assert records[0].metrics["cs.h1.spearman.mean"] == 0.5
    assert study.board().trials.item() == 1


def selection_study(panel, config, tmp_path):
    """A study whose families have IC series of known correlation, a holdout look, a trial
    without the horizon and a trial without tables."""
    import shutil

    import numpy as np

    factor, prices = panel
    noise = factor * 0 + np.random.default_rng(12).normal(size=factor.shape)
    study = Study(tmp_path, holdout_start="2024-03-15")
    for name, scores in [("plain", factor), ("negated", -factor), ("again", factor)]:
        study.evaluate(scores, prices, config, signal=name, family="copies")
    study.evaluate(factor, prices, config, signal="plain", family="copies", holdout=True)
    study.evaluate(
        factor, prices, config.model_copy(update={"horizons": (3,)}), signal="h3", family="copies"
    )
    study.evaluate(factor, prices, config, signal="a", family="pair")
    study.evaluate(noise, prices, config, signal="b", family="pair")
    shutil.copytree(Path(__file__).parents[1] / "data/studies/v1", tmp_path, dirs_exist_ok=True)
    return study


def test_ic_by_timestamp_reads_each_saved_in_sample_series(panel, config, tmp_path):
    study = selection_study(panel, config, tmp_path)
    ics = study.ic_by_timestamp(family="copies")
    in_sample = [t for t in study.trials() if t.family == "copies" and t.sample == "in_sample"]
    assert list(ics.columns) == [t.id for t in in_sample if 1 in t.horizons]  # newest first
    assert ics.index.is_monotonic_increasing and str(ics.index.tz) == "UTC"
    for identifier in ics.columns:
        expected = study.evaluation(identifier).ic()[1]
        pd.testing.assert_series_equal(
            ics[identifier], expected.reindex(ics.index), check_names=False, check_freq=False
        )
    assert study.ic_by_timestamp(3, family="copies").shape[1] == 4
    holdout = study.ic_by_timestamp(family="copies", sample="holdout")
    assert holdout.shape[1] == 1 and holdout.index.min() >= pd.Timestamp("2024-03-15", tz="UTC")
    assert set(study.ic_by_timestamp().columns) == {
        t.id for t in study.trials() if t.sample == "in_sample" and t.family != "manual"
    } - {t.id for t in study.trials() if t.signal == "h3"}
    with pytest.raises(ValueError, match="sample"):
        study.ic_by_timestamp(sample="both")
    assert Study(tmp_path / "empty").ic_by_timestamp().shape == (0, 0)


def test_effective_trials_per_family_beside_the_board_count(panel, config, tmp_path):
    import numpy as np

    from tests.support.oracles import correlation

    study = selection_study(panel, config, tmp_path)
    table = study.effective_trials()
    assert list(table.columns) == [
        "horizon",
        "trials",
        "n_trials",
        "excluded",
        "n_timestamps",
        "effective_trials",
        "status",
    ]
    assert list(table.index) == ["pair", "copies", "manual"]  # by newest trial; manual is 2024
    # Copies: the same scores, their negative and a repeat have IC series correlated +1 or -1,
    # which make one test. The h3 trial has no IC at h1, and the holdout look is another sample.
    copies = table.loc["copies"]
    assert (copies.horizon, copies.trials, copies.n_trials, copies.excluded) == (1, 5, 3, 1)
    assert copies.status == "valid" and copies.effective_trials == pytest.approx(1, rel=1e-12)
    # A pair with IC correlation r counts as 1 + sqrt(1 - r ** 2). Five assets give few distinct
    # rank ICs, and ICs that agree to 12 decimal places are ties.
    ics = study.ic_by_timestamp(family="pair").dropna()
    a, b = ([round(v, 12) for v in ics[column]] for column in ics.columns)
    r = correlation(a, b, "spearman")
    pair = table.loc["pair"]
    assert pair.n_timestamps == len(ics) and pair.status == "valid"
    assert pair.effective_trials == pytest.approx(1 + np.sqrt(1 - r**2), rel=1e-12)
    # The hand-authored record has no tables: excluded, and nothing to count.
    manual = table.loc["manual"]
    assert (manual.trials, manual.n_trials, manual.excluded, manual.status) == (
        1,
        0,
        1,
        "no_trials",
    )
    assert np.isnan(manual.effective_trials)
    assert study.effective_trials(sample="holdout").loc["copies", "effective_trials"] == 1.0
    short = study.effective_trials(min_overlap=len(ics) + 1).loc["pair"]
    assert short.status == "too_few_timestamps" and np.isnan(short.effective_trials)
    assert study.effective_trials(method="pearson").loc["copies", "status"] == "valid"
    assert study.board().loc[lambda board: board.family == "copies", "trials"].eq(5).all()
    with pytest.raises(ValueError, match="method"):
        study.effective_trials(method="kendall")
    empty = Study(tmp_path / "empty").effective_trials()
    assert empty.empty and list(empty.columns) == list(table.columns)


def test_family_overfitting_and_rank_stability_purge_overlapping_labels(panel, config, tmp_path):
    import numpy as np

    from tests.support.oracles import cscv, period_rank_correlations

    study = selection_study(panel, config, tmp_path)
    factor, prices = panel
    rng = np.random.default_rng(13)
    for variant in range(2):
        scores = factor + rng.normal(size=factor.shape)
        study.evaluate(scores, prices, config, signal=f"c{variant}", family="pair")
    ics = study.ic_by_timestamp(3, family="pair")
    result = study.backtest_overfitting("pair", horizon=3, blocks=4)
    pbo, splits = cscv(ics.to_numpy(), 4, "mean", purge=2)
    assert result.status == "valid" and result.purge == 2 and result.n_trials == 4
    assert result.pbo == pbo
    np.testing.assert_allclose(result.combinations["logit"], [s[4] for s in splits], rtol=1e-12)
    assert result.combinations["selected"].tolist() == [ics.columns[s[0]] for s in splits]
    stability = study.rank_stability("pair", horizon=3, statistic="ic_ir")
    expected = period_rank_correlations(ics.to_numpy(), 2, "ic_ir", purge=2)
    assert stability.status == "valid" and stability.purge == 2
    assert stability.rank_correlation == pytest.approx(expected[0], rel=1e-12, abs=1e-14)
    assert study.backtest_overfitting("pair").purge == 0  # one-bar labels do not overlap
    single = study.backtest_overfitting("copies", sample="holdout")
    assert single.status == "too_few_trials" and np.isnan(single.pbo)
    assert study.rank_stability("copies", sample="holdout").status == "too_few_trials"
    with pytest.raises(ValueError, match="family 'absent'"):
        study.backtest_overfitting("absent")
    with pytest.raises(ValueError, match="family 'absent'"):
        study.rank_stability("absent")
