import json
import shutil
from pathlib import Path

import pandas as pd
import pytest
from pydantic import ValidationError

from alphatonic import (
    EvaluationConfig,
    HoldoutError,
    RecomputeError,
    Study,
    TrialInputs,
    UnknownTrialError,
    evaluate,
)
from alphatonic.study import Trial, _fingerprint

DATA = Path(__file__).parents[1] / "data"
HOLDOUT = pd.Timestamp("2024-03-11", tz="UTC")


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


def test_config_reads_saved_options_without_the_tables(panel, config, tmp_path):
    study = Study(tmp_path, holdout_start=HOLDOUT)
    trial = study.evaluate(*panel, config, signal="a")
    # The study ends an in-sample window at the holdout start and leaves its start open.
    expected = config.model_copy(update={"end": HOLDOUT.to_pydatetime()})
    assert study.config(trial.id) == expected == study.evaluation(trial.id).config
    for table in (tmp_path / trial.id / "tables").glob("*.gz"):
        table.unlink()
    assert study.config(trial.id) == expected
    with pytest.raises(FileNotFoundError):
        study.evaluation(trial.id)
    (tmp_path / trial.id / "tables" / "evaluation.json").unlink()
    with pytest.raises(FileNotFoundError, match=trial.id):
        study.config(trial.id)
    with pytest.raises(UnknownTrialError):
        study.config("unknown")


@pytest.mark.parametrize("version", [1, 2, 3, 4, 5])
def test_config_reads_options_of_older_evaluation_formats(tmp_path, version):
    shutil.copytree(DATA / "studies/v1", tmp_path, dirs_exist_ok=True)
    identifier = "20240101-000000-manual-abcdef"
    shutil.copytree(DATA / f"evaluations/v{version}", tmp_path / identifier / "tables")
    # The hand-authored files store horizons [1] and min_assets 3. Format 1 predates the targets,
    # so both are `return`; later formats leave them at their defaults, and `mode` is retired.
    targets = {"target": "return", "time_series": {"target": "return"}} if version == 1 else {}
    expected = EvaluationConfig(horizons=[1], min_assets=3, **targets)
    assert Study(tmp_path).config(identifier) == expected


def test_config_refuses_a_future_evaluation_format(tmp_path):
    shutil.copytree(DATA / "studies/v1", tmp_path, dirs_exist_ok=True)
    tables = tmp_path / "20240101-000000-manual-abcdef" / "tables"
    shutil.copytree(DATA / "evaluations/v5", tables)
    metadata = json.loads((tables / "evaluation.json").read_text())
    (tables / "evaluation.json").write_text(json.dumps({**metadata, "format_version": 99}))
    with pytest.raises(ValueError, match="format 99"):
        Study(tmp_path).config("20240101-000000-manual-abcdef")


def _variant(x, parameters):
    # The test's own rule for building a variant's scores from its parameters.
    return x.shift(parameters.get("lag", 0)) * parameters.get("sign", 1)


def _source(tmp_path, panel, config):
    """A study with trials of `a`, of `b`, and of `a` in the holdout, oldest first."""
    x, p = panel
    study = Study(tmp_path / "old", holdout_start=HOLDOUT)
    study.evaluate(_variant(x, {"lag": 0}), p, config, signal="a", parameters={"lag": 0})
    study.evaluate(_variant(x, {"sign": -1}), p, config, signal="b", parameters={"sign": -1})
    study.evaluate(
        _variant(x, {"lag": 0}), p, config, signal="a", parameters={"lag": 0}, holdout=True
    )
    return study, sorted(study.trials(), key=lambda trial: trial.created_at)


def _rebuilder(panel, calls):
    def rebuild(trial, options):
        calls.append((trial.id, options))
        return TrialInputs(factor=_variant(panel[0], trial.parameters), prices=panel[1])

    return rebuild


def _files(directory):
    return {f: f.read_bytes() for f in Path(directory).rglob("*") if f.is_file()}


def test_recompute_passes_each_trial_its_options_and_window(panel, config, tmp_path):
    study, sources = _source(tmp_path, panel, config)
    calls = []
    study.recompute(tmp_path / "new", _rebuilder(panel, calls))
    assert [identifier for identifier, _ in calls] == [trial.id for trial in sources]
    for (_, options), trial in zip(calls, sources, strict=True):
        assert options == config.model_copy(update={"start": trial.start, "end": trial.end})
    assert [trial.start for trial in sources[:2]] == [panel[1].index[0]] * 2
    assert [trial.end for trial in sources[:2]] == [HOLDOUT] * 2
    assert sources[2].start == HOLDOUT
    assert sources[2].end == panel[1].index[-1] + pd.Timedelta(1, "D")


def test_recompute_refuses_what_would_change_the_count_or_the_holdout(panel, config, tmp_path):
    study, sources = _source(tmp_path, panel, config)
    calls = []
    rebuild = _rebuilder(panel, calls)
    before = _files(study.directory)
    with pytest.raises(ValueError, match="itself"):
        study.recompute(tmp_path / "old", rebuild)
    with pytest.raises(ValueError, match="itself"):
        study.recompute(Study(tmp_path / "new" / ".." / "old", holdout_start=HOLDOUT), rebuild)
    for other in [None, "2024-03-01"]:
        with pytest.raises(ValueError, match="holdout"):
            study.recompute(Study(tmp_path / "new", holdout_start=other), rebuild)
    # Opened without the boundary its trials ran with, the study cannot be recomputed.
    with pytest.raises(ValueError, match="ran with a holdout from 2024-03-11"):
        Study(tmp_path / "old").recompute(tmp_path / "new", rebuild)
    assert not (tmp_path / "new").exists()

    unrelated = Study(tmp_path / "unrelated", holdout_start=HOLDOUT)
    unrelated.evaluate(*panel, config, signal="unrelated")
    kept = _files(unrelated.directory)
    with pytest.raises(ValueError, match="already holds trials"):
        study.recompute(unrelated, rebuild)
    assert _files(unrelated.directory) == kept

    broken = tmp_path / "broken" / "bad"
    broken.mkdir(parents=True)
    (broken / "record.json").write_text("{")
    with pytest.raises(ValueError, match="cannot be read"):
        study.recompute(tmp_path / "broken", rebuild)

    (study.directory / "bad").mkdir()
    (study.directory / "bad" / "record.json").write_text("{")
    with pytest.raises(ValueError, match="would not be counted"):
        study.recompute(tmp_path / "new", rebuild)
    (study.directory / "bad" / "record.json").unlink()
    (study.directory / "bad").rmdir()

    assert calls == []
    assert not (tmp_path / "new").exists()
    assert _files(study.directory) == before


def test_recompute_refuses_a_trial_without_saved_options(tmp_path):
    shutil.copytree(DATA / "studies/v1", tmp_path / "old")
    calls = []
    with pytest.raises(FileNotFoundError, match="20240101-000000-manual-abcdef"):
        Study(tmp_path / "old").recompute(tmp_path / "new", lambda *args: calls.append(args))
    assert calls == [] and not (tmp_path / "new").exists()


def test_recompute_stops_at_a_failing_trial_and_resumes_without_repeats(panel, config, tmp_path):
    study, sources = _source(tmp_path, panel, config)
    calls = []
    rebuild = _rebuilder(panel, calls)

    def failing(trial, options):
        if trial.id == sources[1].id:
            raise KeyError("no data for b")
        return rebuild(trial, options)

    with pytest.raises(RecomputeError, match=sources[1].id) as caught:
        study.recompute(tmp_path / "new", failing)
    assert caught.value.trial == sources[1]
    assert isinstance(caught.value.__cause__, KeyError)
    assert "holds 1 of the 3 trials" in str(caught.value)
    partial = Study(tmp_path / "new", holdout_start=HOLDOUT)
    first = partial.trials()
    assert list(partial.recomputed_from().values()) == [sources[0].id]

    calls.clear()
    recomputed = study.recompute(tmp_path / "new", rebuild)
    assert [identifier for identifier, _ in calls] == [sources[1].id, sources[2].id]
    assert recomputed[0] == first[0]
    assert partial.recomputed_from() == {
        trial.id: source.id for trial, source in zip(recomputed, sources, strict=True)
    }
    assert len(partial.trials()) == 3
    families = partial.board().groupby("family")[["trials", "holdout_uses"]].max()
    assert families.to_dict("index") == {
        "a": {"trials": 2, "holdout_uses": 1},
        "b": {"trials": 1, "holdout_uses": 0},
    }

    # A complete target is left as it is.
    calls.clear()
    files = _files(tmp_path / "new")
    assert study.recompute(tmp_path / "new", rebuild) == recomputed
    assert calls == [] and _files(tmp_path / "new") == files

    # A target holding two recomputations of one trial would count it twice.
    copy = tmp_path / "new" / "copy"
    shutil.copytree(tmp_path / "new" / recomputed[0].id, copy)
    record = json.loads((copy / "record.json").read_text())
    (copy / "record.json").write_text(json.dumps({**record, "id": "copy"}))
    with pytest.raises(ValueError, match=f"{sources[0].id} recomputed twice"):
        study.recompute(tmp_path / "new", rebuild)
    assert calls == []


def test_recompute_interrupted_before_the_record_resumes_that_trial(
    panel, config, tmp_path, monkeypatch
):
    study, sources = _source(tmp_path, panel, config)
    original = Path.replace
    commits = []

    def interrupted(self, target):
        commits.append(target)
        if len(commits) == 2:
            raise OSError("injected commit failure")
        return original(self, target)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "replace", interrupted)
        with pytest.raises(RecomputeError, match=sources[1].id):
            study.recompute(tmp_path / "new", _rebuilder(panel, []))
    target = Study(tmp_path / "new", holdout_start=HOLDOUT)
    abandoned = [d for d in (tmp_path / "new").iterdir() if not (d / "record.json").exists()]
    assert len(abandoned) == 1 and (abandoned[0] / "recomputed_from.json").is_file()
    assert list(target.recomputed_from().values()) == [sources[0].id]

    study.recompute(target, _rebuilder(panel, []))
    assert sorted(target.recomputed_from().values()) == sorted(trial.id for trial in sources)
    assert len(target.trials()) == 3 and abandoned[0].is_dir()


@pytest.mark.parametrize(
    "inputs, cause, message",
    [
        (lambda trial, options, x, p: (x, p), TypeError, "returned tuple"),
        (
            lambda trial, options, x, p: TrialInputs(factor=x, prices=p.iloc[:60]),
            ValueError,
            "before the trial's window ends",
        ),
    ],
    ids=["tuple", "prices-end-early"],
)
def test_recompute_refuses_inputs_that_cannot_repeat_the_trial(
    panel, config, tmp_path, inputs, cause, message
):
    study, sources = _source(tmp_path, panel, config)
    with pytest.raises(RecomputeError, match=message) as caught:
        study.recompute(tmp_path / "new", lambda trial, options: inputs(trial, options, *panel))
    assert isinstance(caught.value.__cause__, cause)
    assert caught.value.trial == sources[0]
    assert Study(tmp_path / "new", holdout_start=HOLDOUT).trials() == []


def test_recompute_reruns_a_trial_saved_in_an_older_evaluation_format(panel, tmp_path):
    shutil.copytree(DATA / "studies/v1", tmp_path / "old")
    identifier = "20240101-000000-manual-abcdef"
    shutil.copytree(DATA / "evaluations/v1", tmp_path / "old" / identifier / "tables")
    x, p = panel
    (recomputed,) = Study(tmp_path / "old").recompute(
        tmp_path / "new", lambda trial, options: TrialInputs(factor=x, prices=p)
    )
    # The hand-authored record evaluated [2024-01-01, 2024-02-01) at horizon 1 with three assets,
    # and format 1 computed both analyses on returns.
    expected = evaluate(
        x,
        p,
        horizons=[1],
        min_assets=3,
        target="return",
        time_series={"target": "return"},
        start="2024-01-01",
        end="2024-02-01",
    )
    mean = expected.summary.set_index(["horizon", "method"]).loc[(1, "spearman"), "mean"]
    assert recomputed.metrics["cs.h1.spearman.mean"] == pytest.approx(mean, rel=1e-12)
    assert mean != 0.5
    assert (recomputed.signal, recomputed.family, recomputed.horizons) == ("manual", "manual", [1])
    assert Study(tmp_path / "new").recomputed_from() == {recomputed.id: identifier}


def test_recompute_reports_progress(panel, config, tmp_path, progress_log):
    progress, events = progress_log
    study, _ = _source(tmp_path, panel, config)
    study.recompute(tmp_path / "new", _rebuilder(panel, []), progress=progress)
    assert events[0] == ("open", "Recomputing trials", 3)
    assert events[-1] == ("close", "Recomputing trials")


def test_hand_authored_recomputed_from_file_is_read(tmp_path):
    shutil.copytree(DATA / "studies/v1", tmp_path, dirs_exist_ok=True)
    shutil.copytree(DATA / "studies/recomputed-v1", tmp_path, dirs_exist_ok=True)
    study = Study(tmp_path)
    recomputed = "20240102-000000-manual-123456"
    assert len(study.trials()) == 2
    assert study.recomputed_from() == {recomputed: "20240101-000000-manual-abcdef"}
    path = tmp_path / recomputed / "recomputed_from.json"
    path.write_text(json.dumps({**json.loads(path.read_text()), "format_version": 2}))
    with pytest.raises(ValueError, match="cannot be read"):
        study.recomputed_from()
