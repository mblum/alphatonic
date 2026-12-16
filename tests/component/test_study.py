import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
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
    # 3 trials of 2 horizons (1 and 3 bars) and 3 tests each: 18 comparisons.
    assert board.comparisons.tolist() == [18, 18, 18]
    assert board.holdout_uses.tolist() == [1, 1, 1]
    for row in board.itertuples():
        if pd.notna(row.cs_p):
            assert row.adjusted_p == pytest.approx(min(1, row.cs_p * 18))
    doc = fresh.to_dict()
    json.dumps(doc, allow_nan=False)
    assert doc["families"] == {"idea": {"trials": 3, "holdout_uses": 1, "primary": None}}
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


def _write_record(study_directory, identifier, family, horizons, created, metrics, context=None):
    """Write a finished trial's record by hand, as another tool could, without the study."""
    directory = study_directory / identifier
    directory.mkdir(parents=True)
    record = {
        "format_version": 1,
        "id": identifier,
        "created_at": created,
        "signal": family,
        "sample": "in_sample",
        "start": "2024-01-01T00:00:00Z",
        "end": "2024-06-01T00:00:00Z",
        "horizons": horizons,
        "metrics": metrics,
        "context": context or {},
    }
    (directory / "record.json").write_text(json.dumps(record), encoding="utf-8")


def _p_values(**cells):
    """Metrics holding p-values, given as `cs_h1=0.01`: a test (cs, ts, cosine) and a horizon."""
    names = {"cs": "cs.h{}.spearman", "ts": "ts.h{}.spearman", "cosine": "ts.h{}.cosine"}
    metrics = {}
    for cell, p in cells.items():
        test, horizon = cell.rsplit("_h", 1)
        metrics[f"{names[test].format(horizon)}.hac_p_value"] = p
    return metrics


@pytest.fixture
def adjusted_study(tmp_path):
    """Two families of two trials each, one of them declared, with hand-picked p-values."""
    study = Study(tmp_path)
    study.declare("momentum", horizon=5, test="cs")
    # Undeclared: every p-value is multiplied by trials x the trial's horizons x 3 tests.
    _write_record(
        tmp_path,
        "a",
        "carry",
        [1, 5],
        "2024-07-01T00:00:00Z",
        _p_values(cs_h1=0.001, ts_h1=0.02, cosine_h1=0.5, cs_h5=0.004),
    )
    _write_record(
        tmp_path, "b", "carry", [1, 5, 10], "2024-07-02T00:00:00Z", _p_values(cs_h1=0.002)
    )
    # Declared (cross-sectional rank IC at 5 bars): that cell is multiplied by the trials, and
    # no other cell of a trial is adjusted below it.
    _write_record(
        tmp_path,
        "c",
        "momentum",
        [1, 5],
        "2024-07-03T00:00:00Z",
        _p_values(cs_h5=0.004, ts_h5=0.0001, cosine_h5=0.01, cs_h1=0.0002, ts_h1=0.3),
    )
    _write_record(
        tmp_path, "d", "momentum", [5], "2024-07-04T00:00:00Z", _p_values(cs_h5=0.6, ts_h5=1e-6)
    )
    return study


def test_board_multiplies_undeclared_p_values_by_trials_horizons_and_tests(adjusted_study):
    board = adjusted_study.board(1)
    # Trial a: 2 trials x 2 horizons x 3 tests = 12; trial b: 2 x 3 x 3 = 18.
    assert board.loc[["a", "b"], "trials"].tolist() == [2, 2]
    assert board.loc[["a", "b"], "comparisons"].tolist() == [12, 18]
    assert board.loc["a", "adjusted_p"] == pytest.approx(0.012, rel=1e-12)  # 12 x 0.001
    assert board.loc["a", "ts_adjusted_p"] == pytest.approx(0.24, rel=1e-12)  # 12 x 0.02
    assert board.loc["a", "ts_cosine_adjusted_p"] == 1.0  # 12 x 0.5, capped
    assert board.loc["b", "adjusted_p"] == pytest.approx(0.036, rel=1e-12)  # 18 x 0.002
    assert board.loc[["a", "b"], "primary"].isna().all()
    assert board.loc[["a", "b"], "primary_adjusted_p"].isna().all()
    # A p-value the trial lacks stays missing, adjusted or not.
    assert np.isnan(board.loc["b", "ts_adjusted_p"])
    assert adjusted_study.board(5).loc["a", "adjusted_p"] == pytest.approx(0.048, rel=1e-12)


def test_board_multiplies_declared_primary_by_trials_and_gates_the_rest(adjusted_study):
    at_primary = adjusted_study.board(5)
    assert at_primary.loc[["c", "d"], "primary"].tolist() == ["cs", "cs"]
    # Trial c: 2 trials x 2 horizons x 3 tests = 12 comparisons; trial d: 2 x 1 x 3 = 6.
    assert at_primary.loc[["c", "d"], "comparisons"].tolist() == [12, 6]
    # The primary cell: 2 x 0.004 = 0.008.
    assert at_primary.loc["c", "adjusted_p"] == pytest.approx(0.008, rel=1e-12)
    assert at_primary.loc["c", "primary_adjusted_p"] == pytest.approx(0.008, rel=1e-12)
    # 12 x 0.0001 = 0.0012 is below the primary 0.008, which it cannot be.
    assert at_primary.loc["c", "ts_adjusted_p"] == pytest.approx(0.008, rel=1e-12)
    # 12 x 0.01 = 0.12 is above it.
    assert at_primary.loc["c", "ts_cosine_adjusted_p"] == pytest.approx(0.12, rel=1e-12)
    # Trial d's primary test fails, 2 x 0.6 capped at 1, so its tiny 6e-6 x 6 counts for nothing.
    assert at_primary.loc["d", "adjusted_p"] == 1.0
    assert at_primary.loc["d", "primary_adjusted_p"] == 1.0
    assert at_primary.loc["d", "ts_adjusted_p"] == 1.0

    other = adjusted_study.board(1)
    assert other.loc[["c", "d"], "primary"].isna().all()
    # At another horizon every cell is a comparison: max(0.008, 12 x 0.0002 = 0.0024).
    assert other.loc["c", "adjusted_p"] == pytest.approx(0.008, rel=1e-12)
    assert other.loc["c", "ts_adjusted_p"] == 1.0  # 12 x 0.3, capped
    assert other.loc["c", "primary_adjusted_p"] == pytest.approx(0.008, rel=1e-12)
    # Trial d has no horizon of 1 bar, so no statistic there, but its primary result stands.
    assert other.loc["d", ["adjusted_p", "ts_adjusted_p", "ts_cosine_adjusted_p"]].isna().all()
    assert other.loc["d", "primary_adjusted_p"] == 1.0


def test_board_leaves_a_declared_trial_without_its_primary_p_value_unadjusted(tmp_path):
    study = Study(tmp_path)
    study.declare("value", horizon=1, test="ts")
    # The primary test could not be computed (metrics keep only finite values), so the trial
    # has no adjusted p-value at all rather than one that skipped the primary test.
    _write_record(
        tmp_path, "e", "value", [1], "2024-07-01T00:00:00Z", _p_values(cs_h1=1e-9, cosine_h1=1e-9)
    )
    row = study.board(1).loc["e"]
    assert row["primary"] == "ts" and row["comparisons"] == 3
    assert (
        row[["adjusted_p", "ts_adjusted_p", "ts_cosine_adjusted_p", "primary_adjusted_p"]]
        .isna()
        .all()
    )


def test_to_dict_carries_declarations_and_how_each_p_value_was_adjusted(adjusted_study):
    adjusted_study.declare("unused", horizon=3, test="ts_cosine")
    document = adjusted_study.to_dict(5)
    json.dumps(document, allow_nan=False)
    assert document["format_version"] == 2
    declared_at = adjusted_study.declarations()["momentum"].declared_at.isoformat()
    assert document["families"] == {
        "momentum": {
            "trials": 2,
            "holdout_uses": 0,
            "primary": {"horizon": 5, "test": "cs", "declared_at": declared_at},
        },
        "carry": {"trials": 2, "holdout_uses": 0, "primary": None},
        "unused": {
            "trials": 0,
            "holdout_uses": 0,
            "primary": {
                "horizon": 3,
                "test": "ts_cosine",
                "declared_at": adjusted_study.declarations()["unused"].declared_at.isoformat(),
            },
        },
    }
    rows = {row["id"]: row for row in document["trials"]}
    assert (rows["c"]["comparisons"], rows["c"]["primary"]) == (12, "cs")
    assert rows["c"]["primary_adjusted_p"] == pytest.approx(0.008, rel=1e-12)
    assert (rows["a"]["comparisons"], rows["a"]["primary"]) == (12, None)
    assert rows["a"]["primary_adjusted_p"] is None


def test_declarations_persist_in_one_named_file_each(tmp_path):
    declared = Study(tmp_path).declare("momentum", horizon=5, test="cs")
    assert declared.declared_at.tzinfo is not None
    # The name is the family's and the first 16 hex digits of the SHA-256 of its name.
    path = tmp_path / "declarations" / "momentum-446be308664e1964.json"
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert {key: saved[key] for key in ("format_version", "family", "horizon", "test")} == {
        "format_version": 1,
        "family": "momentum",
        "horizon": 5,
        "test": "cs",
    }
    assert [p.name for p in (tmp_path / "declarations").iterdir()] == [path.name]
    fresh = Study(tmp_path)
    assert fresh.declarations() == {"momentum": declared}
    assert fresh.trials() == [] and fresh.unreadable() == []


def test_hand_authored_declaration_loaded_by_fresh_study(tmp_path):
    import shutil

    source = Path(__file__).parents[1] / "data/studies/declared"
    shutil.copytree(source, tmp_path / "study")
    study = Study(tmp_path / "study")
    declared = study.declarations()["manual"]
    assert (declared.horizon, declared.test) == (5, "ts")
    assert declared.describe() == "time-series rank IC at 5 bars"
    # 1 trial x 2 horizons x 3 tests = 6 comparisons; the primary is 1 x 0.02.
    at_primary = study.board(5).loc["20240101-000000-manual-abcdef"]
    assert (at_primary["primary"], at_primary["comparisons"]) == ("ts", 6)
    assert at_primary["ts_adjusted_p"] == pytest.approx(0.02, rel=1e-12)
    assert at_primary["adjusted_p"] == 1.0  # max(0.02, 6 x 0.5 = 3), capped
    other = study.board(1).loc["20240101-000000-manual-abcdef"]
    assert other["adjusted_p"] == pytest.approx(0.06, rel=1e-12)  # max(0.02, 6 x 0.01)
    assert other["ts_cosine_adjusted_p"] == pytest.approx(0.02, rel=1e-12)  # max(0.02, 0.006)
    assert np.isnan(other["ts_adjusted_p"])
    assert study.unreadable() == []


def test_declare_after_a_trial_is_refused_with_the_count(panel, config, tmp_path):
    study = Study(tmp_path)
    study.evaluate(*panel, config, signal="momentum")
    with pytest.raises(ValueError, match="already has 1 trial, so"):
        study.declare("momentum", horizon=1, test="cs")
    study.evaluate(*panel, config, signal="a", family="momentum")
    with pytest.raises(ValueError, match="already has 2 trials"):
        study.declare("momentum", horizon=1, test="cs")
    assert study.declarations() == {}
    assert not (tmp_path / "declarations").exists()


def test_declare_again_returns_the_saved_declaration_and_never_replaces_it(tmp_path):
    study = Study(tmp_path)
    first = study.declare("momentum", horizon=5, test="cs")
    path = tmp_path / "declarations" / "momentum-446be308664e1964.json"
    before = path.read_bytes()
    assert Study(tmp_path).declare("momentum", horizon=5, test="cs") == first
    for horizon, test in [(1, "cs"), (5, "ts"), (5, "ts_cosine")]:
        with pytest.raises(ValueError, match="already declared its primary test as the cross"):
            study.declare("momentum", horizon=horizon, test=test)
    assert path.read_bytes() == before
    assert [p.name for p in path.parent.iterdir()] == [path.name]


@pytest.mark.parametrize(
    "family,horizon,test",
    [
        ("momentum", 5, "rank"),
        ("momentum", 5, "cs_p"),
        ("momentum", 0, "cs"),
        ("momentum", -1, "cs"),
        ("", 5, "cs"),
    ],
    ids=["unknown-test", "column-name", "zero-horizon", "negative-horizon", "empty-family"],
)
def test_declare_refuses_what_names_no_test_horizon_or_family(tmp_path, family, horizon, test):
    with pytest.raises(ValueError, match="ts_cosine|greater than 0|at least 1 character"):
        Study(tmp_path).declare(family, horizon=horizon, test=test)
    assert not (tmp_path / "declarations").exists()


def test_evaluate_refuses_a_trial_without_the_primary_horizon(panel, config, tmp_path):
    study = Study(tmp_path)
    study.declare("momentum", horizon=5, test="ts")
    for family, signal in [(None, "momentum"), ("momentum", "smoothed")]:
        with pytest.raises(ValueError, match=r"add 5 to horizons \[1, 3\]"):
            study.evaluate(*panel, config, signal=signal, family=family)
    assert study.trials() == []
    study.evaluate(*panel, config, signal="momentum", family="other")
    trial = study.evaluate(
        *panel, config.model_copy(update={"horizons": (1, 5)}), signal="momentum"
    )
    assert study.board(5).loc[trial.id, "primary"] == "ts"


@pytest.mark.parametrize("rival_horizon", [5, 10], ids=["same-test", "other-test"])
def test_declaration_made_by_another_process_meanwhile_is_not_replaced(
    tmp_path, monkeypatch, rival_horizon
):
    import os

    link = os.link

    def another_process_first(source, destination):
        # Another process declares the family between this one's check and its write.
        rival = Path(f"{destination}.rival")
        rival.write_text(
            json.dumps(
                {
                    "format_version": 1,
                    "family": "momentum",
                    "horizon": rival_horizon,
                    "test": "cs",
                    "declared_at": "2024-01-01T00:00:00Z",
                }
            ),
            encoding="utf-8",
        )
        link(rival, destination)
        rival.unlink()
        link(source, destination)

    monkeypatch.setattr(os, "link", another_process_first)
    study = Study(tmp_path)
    if rival_horizon == 5:
        assert study.declare("momentum", horizon=5, test="cs").declared_at == datetime(
            2024, 1, 1, tzinfo=UTC
        )
    else:
        with pytest.raises(ValueError, match="already declared its primary test"):
            study.declare("momentum", horizon=5, test="cs")
    assert study.declarations()["momentum"].horizon == rival_horizon
    assert [p.name for p in (tmp_path / "declarations").iterdir()] == [
        "momentum-446be308664e1964.json"
    ]


def test_declaration_without_hard_links_is_still_written_once(tmp_path, monkeypatch):
    import errno
    import os

    def no_hard_links(source, destination):
        raise OSError(errno.EPERM, "hard links are not supported")

    monkeypatch.setattr(os, "link", no_hard_links)
    study = Study(tmp_path)
    declared = study.declare("momentum", horizon=5, test="cs")
    assert Study(tmp_path).declarations() == {"momentum": declared}
    with pytest.raises(ValueError, match="already declared"):
        study.declare("momentum", horizon=1, test="cs")
    assert [p.name for p in (tmp_path / "declarations").iterdir()] == [
        "momentum-446be308664e1964.json"
    ]


@pytest.mark.parametrize("damage", ["truncated", "future-format", "misnamed"])
def test_unreadable_declaration_is_reported_and_leaves_the_family_undeclared(tmp_path, damage):
    study = Study(tmp_path)
    study.declare("momentum", horizon=5, test="cs")
    path = tmp_path / "declarations" / "momentum-446be308664e1964.json"
    if damage == "truncated":
        path.write_text('{"format_version": 1, "fam', encoding="utf-8")
    elif damage == "future-format":
        saved = json.loads(path.read_text(encoding="utf-8"))
        path.write_text(json.dumps({**saved, "format_version": 2}), encoding="utf-8")
    else:
        path.rename(path.with_name("copied-0123456789abcdef.json"))
        path = path.with_name("copied-0123456789abcdef.json")
    assert study.unreadable() == [path]
    assert study.declarations() == {}
    assert study.to_dict()["unreadable"] == [f"declarations/{path.name}"]
    _write_record(tmp_path, "t", "momentum", [5], "2024-07-01T00:00:00Z", _p_values(cs_h5=0.01))
    row = study.board(5).loc["t"]
    # Counted as undeclared: 1 trial x 1 horizon x 3 tests.
    assert row["primary"] is None or pd.isna(row["primary"])
    assert row["adjusted_p"] == pytest.approx(0.03, rel=1e-12)
    if damage != "misnamed":  # The file in the family's place is never replaced.
        with pytest.raises(ValueError, match="(?s)cannot be read.*cannot be declared again"):
            study.declare("momentum", horizon=5, test="cs")


def test_tearsheets_name_the_declared_primary_test(panel, config, tmp_path):
    study = Study(tmp_path)
    study.declare("momentum", horizon=3, test="ts_cosine")
    trial = study.evaluate(*panel, config, signal="momentum", report=True)
    line = "primary test declared in advance: time-series cosine IC at 3 bars"
    assert line in (tmp_path / trial.id / "tearsheet.html").read_text(encoding="utf-8")
    assert line in study.render_tearsheet(trial.id)
    other = study.evaluate(*panel, config, signal="other")
    assert "primary test declared" not in study.render_tearsheet(other.id)


def test_older_context_keys_named_like_new_board_columns_do_not_replace_them(tmp_path):
    # Context keys that are board columns are refused now, but a record can predate a column.
    context = {"primary": "an old key", "comparisons": "another", "Returns": "net of funding"}
    _write_record(tmp_path, "f", "old", [1], "2024-07-01T00:00:00Z", _p_values(cs_h1=0.01), context)
    study = Study(tmp_path)
    row = study.board(1).loc["f"]
    assert row["comparisons"] == 3 and row["Returns"] == "net of funding"
    assert row["adjusted_p"] == pytest.approx(0.03, rel=1e-12)
    assert list(study.board(1).columns).count("primary") == 1
    document = study.to_dict()
    assert document["context_keys"] == ["Returns"]
    assert document["trials"][0]["context"] == context
    assert document["trials"][0]["comparisons"] == 3
