import json
import math
import re
import shutil
from decimal import Decimal
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from alphatonic import HoldoutError, Study, UnknownTrialError
from alphatonic.study import Trial, _context_text, _fingerprint

STUDIES = Path(__file__).parents[1] / "data/studies"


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
    shutil.copytree(STUDIES / "v1", tmp_path / "records")
    study = Study(tmp_path / "records")
    manual = study.trial("20240101-000000-manual-abcdef")
    assert manual.family == "manual" and manual.context == {}
    assert manual.metrics["cs.h1.spearman.mean"] == 0.5
    assert len(study.trials()) == 2 and study.unreadable() == []
    assert study.board().loc[manual.id, "trials"] == 1


def test_context_values_are_recorded_as_given_and_shown_readably(panel, config, tmp_path):
    study = Study(tmp_path)
    context = {
        "Returns": "net of funding",
        "Forecast scalar": 20,
        "Cap": 0.1 + 0.2,
        "Neutralised": True,
        "Lookback": np.int64(60),
        "Half-life": np.float64(0.5),
        "Clipped": np.bool_(False),
        "Label": np.str_("x"),
    }
    trial = study.evaluate(*panel, config, signal="scaled", context=context)
    # The file holds JSON numbers and booleans, and NumPy scalars as plain ones.
    written = json.loads((tmp_path / trial.id / "record.json").read_text(encoding="utf-8"))
    assert written["format_version"] == 2
    expected = {
        "Returns": "net of funding",
        "Forecast scalar": 20,
        "Cap": 0.30000000000000004,
        "Neutralised": True,
        "Lookback": 60,
        "Half-life": 0.5,
        "Clipped": False,
        "Label": "x",
    }
    assert written["context"] == expected
    read = study.trial(trial.id).context
    assert read == expected
    assert {name: type(value) for name, value in read.items()} == {
        "Returns": str,
        "Forecast scalar": int,
        "Cap": float,
        "Neutralised": bool,
        "Lookback": int,
        "Half-life": float,
        "Clipped": bool,
        "Label": str,
    }
    # The tearsheet shows each value in the facts of its design, without binary noise.
    page = study.render_tearsheet(trial.id)
    for name, text in [
        ("Forecast scalar", "20"),
        ("Cap", "0.3"),
        ("Neutralised", "True"),
        ("Lookback", "60"),
        ("Half-life", "0.5"),
        ("Clipped", "False"),
    ]:
        assert f"<dt>{name}</dt><dd>{text}</dd>" in page
    assert "0.30000000000000004" not in page


@pytest.mark.parametrize(
    "value,error,message",
    [
        (
            None,
            TypeError,
            "'x' is None; give a string, a finite number (int or float) or a boolean",
        ),
        ([1, 2], TypeError, "'x' is a list; give a string"),
        ({"a": 1}, TypeError, "'x' is a dict; give a string"),
        (Decimal("1.5"), TypeError, "'x' is a Decimal; give a string"),
        (pd.Timestamp("2024-01-01"), TypeError, "'x' is a Timestamp; give a string"),
        (np.timedelta64(1, "D"), TypeError, "'x' is a timedelta64; give a string"),
        (math.nan, ValueError, "'x' is nan; give a finite number"),
        (math.inf, ValueError, "'x' is inf; give a finite number"),
        (-math.inf, ValueError, "'x' is -inf; give a finite number"),
        (np.float64("nan"), ValueError, "'x' is nan; give a finite number"),
    ],
    ids=[
        "none",
        "list",
        "dict",
        "decimal",
        "timestamp",
        "timedelta",
        "nan",
        "infinity",
        "negative-infinity",
        "numpy-nan",
    ],
)
def test_context_value_refused_before_evaluation_with_what_is_accepted(
    panel, config, tmp_path, monkeypatch, value, error, message
):
    def evaluated(*args, **kwargs):
        raise AssertionError("the context must be checked before evaluating")

    monkeypatch.setattr("alphatonic.study.evaluate", evaluated)
    study = Study(tmp_path)
    with pytest.raises(error, match="^" + re.escape(f"the context value of {message}")):
        study.evaluate(*panel, config, signal="s", context={"ok": 1, "x": value})
    assert not any(tmp_path.iterdir())


@pytest.mark.parametrize(
    "value,text",
    [
        ("20", "20"),
        ("", ""),
        (20, "20"),
        (-3, "-3"),
        (12345678901234567890, "12345678901234567890"),
        (True, "True"),
        (False, "False"),
        (20.0, "20"),
        (0.1 + 0.2, "0.3"),
        (1 - 0.9, "0.1"),
        (-2.5, "-2.5"),
        (1 / 3, "0.333333333333"),
        (0.0001, "0.0001"),
        (0.00001, "1e-05"),
        (123456789012.0, "123456789012"),
        (1e12, "1e+12"),
    ],
)
def test_context_text_shows_numbers_without_binary_noise(value, text):
    assert _context_text(value) == text


def _record(number, context):
    """A hand-written record of format 2, created on day `number` of January 2024."""
    identifier = f"202401{number:02d}-000000-s-{number:06d}"
    return identifier, {
        "format_version": 2,
        "id": identifier,
        "created_at": f"2024-01-{number:02d}T00:00:00Z",
        "signal": "s",
        "sample": "in_sample",
        "start": "2024-01-01T00:00:00Z",
        "end": "2024-02-01T00:00:00Z",
        "horizons": [1],
        "context": context,
    }


def _write(directory, number, context):
    identifier, record = _record(number, context)
    (directory / identifier).mkdir(parents=True)
    (directory / identifier / "record.json").write_text(json.dumps(record), encoding="utf-8")
    return identifier


def test_board_types_context_columns_by_their_values_and_sorts_them(tmp_path):
    contexts = {
        1: {"Scalar": 9, "Cap": 0.5, "Neutralised": True, "Universe": "large", "Mixed": "20"},
        2: {"Scalar": 10, "Cap": 2, "Neutralised": False, "Universe": "Small", "Mixed": 9},
        3: {"Scalar": 100, "Cap": 1.25, "Neutralised": True, "Mixed": True},
        4: {},
        5: {"Scalar": -1, "Cap": -0.5, "Neutralised": False, "Universe": "all", "Mixed": 10},
    }
    t = {number: _write(tmp_path, number, context) for number, context in contexts.items()}
    study = Study(tmp_path)
    board = study.board()
    assert board.index.tolist() == [t[5], t[4], t[3], t[2], t[1]]
    assert str(board["Scalar"].dtype) == "Int64"
    assert board["Cap"].dtype == np.float64
    assert str(board["Neutralised"].dtype) == "boolean"
    assert board["Mixed"].dtype == object
    assert pd.api.types.infer_dtype(board["Universe"], skipna=True) == "string"
    assert board["Scalar"].isna().tolist() == [False, True, False, False, False]

    # Numbers and booleans sort by value, rows without one last, ties in the board's order.
    orders = {
        ("Scalar", False): [5, 1, 2, 3, 4],
        ("Scalar", True): [3, 2, 1, 5, 4],
        ("Cap", False): [5, 1, 3, 2, 4],
        ("Cap", True): [2, 3, 1, 5, 4],
        ("Neutralised", False): [5, 2, 3, 1, 4],
        ("Neutralised", True): [3, 1, 5, 2, 4],
        # Text sorts by code point, as before: capitals first.
        ("Universe", False): [2, 5, 1, 4, 3],
        # A mixed column sorts by the text shown: "10" < "20" < "9" < "True".
        ("Mixed", False): [5, 1, 2, 3, 4],
        ("Mixed", True): [3, 2, 1, 5, 4],
    }
    for (column, descending), numbers in orders.items():
        expected = [t[number] for number in numbers]
        assert study.board(sort=column, descending=descending).index.tolist() == expected
        document = study.to_dict(sort=column, descending=descending)
        assert [trial["id"] for trial in document["trials"]] == expected
    # Context columns sort smallest first unless asked otherwise.
    assert study.board(sort="Scalar").index.tolist() == [t[n] for n in (5, 1, 2, 3, 4)]


def test_to_dict_gives_context_numbers_and_booleans_as_json_values(tmp_path):
    _write(tmp_path, 1, {"Scalar": 20, "Cap": 0.30000000000000004, "Neutral": False, "Ret": "net"})
    _write(tmp_path, 2, {"Scalar": 2.0})
    text = json.dumps(Study(tmp_path).to_dict(), allow_nan=False)
    # JSON numbers and booleans, not text, with every digit recorded.
    expected = '{"Scalar": 20, "Cap": 0.30000000000000004, "Neutral": false, "Ret": "net"}'
    assert f'"context": {expected}' in text and '"context": {"Scalar": 2.0}' in text
    document = json.loads(text)
    newest, oldest = (trial["context"] for trial in document["trials"])
    assert [type(value) for value in oldest.values()] == [int, float, bool, str]
    assert type(newest["Scalar"]) is float
    assert document["context_keys"] == ["Scalar", "Cap", "Neutral", "Ret"]


def test_records_of_both_formats_are_read_and_old_text_stays_text(tmp_path):
    for version in ("v1", "v2"):
        shutil.copytree(STUDIES / version, tmp_path, dirs_exist_ok=True)
    study = Study(tmp_path)
    assert study.unreadable() == []
    trials = {trial.id: trial for trial in study.trials()}
    old, ten, nine = (
        "20240102-000000-scaled-abcdef",
        "20240103-000000-scaled-123456",
        "20240104-000000-scaled-789abc",
    )
    assert [trials[i].format_version for i in (old, ten, nine)] == [1, 2, 2]
    assert trials[old].context == {
        "Returns": "net of funding",
        "Forecast scalar": "20",
        "Neutralised": "true",
    }
    assert trials[ten].context == {
        "Returns": "net of funding",
        "Forecast scalar": 10,
        "Cap": 2.5,
        "Neutralised": True,
    }
    assert trials[nine].context == {
        "Forecast scalar": 9,
        "Cap": 0.30000000000000004,
        "Neutralised": False,
    }
    assert type(trials[nine].context["Forecast scalar"]) is int
    assert type(trials[nine].context["Neutralised"]) is bool

    # The format-2 records alone have a numeric column, sorted by value: 9 before 10.
    alone = Study(tmp_path / "alone")
    for identifier in (ten, nine):
        shutil.copytree(tmp_path / identifier, tmp_path / "alone" / identifier)
    board = alone.board(sort="Forecast scalar")
    assert board.index.tolist() == [nine, ten] and str(board["Forecast scalar"].dtype) == "Int64"
    assert alone.board(sort="Neutralised").index.tolist() == [nine, ten]

    # The old record's "20" is text, so the column mixes kinds and sorts as text.
    assert study.board(sort="Forecast scalar").index.tolist()[:3] == [ten, old, nine]
    # "False" < "True" < "true": the old record's "true" is not a boolean.
    assert study.board(sort="Neutralised").index.tolist()[:3] == [nine, ten, old]
    document = json.loads(json.dumps(study.to_dict(sort="Forecast scalar"), allow_nan=False))
    shown = [trial["context"].get("Forecast scalar") for trial in document["trials"]]
    assert shown[:3] == [10, "20", 9]


@pytest.mark.parametrize(
    "context",
    ['{"Cap": NaN}', '{"Cap": Infinity}', '{"Cap": null}', '{"Cap": [1]}', '{"Cap": {"a": 1}}'],
    ids=["nan", "infinity", "null", "list", "object"],
)
def test_record_with_a_context_value_that_is_no_fact_is_unreadable(tmp_path, context):
    identifier, record = _record(1, {})
    text = json.dumps(record).replace('"context": {}', f'"context": {context}')
    (tmp_path / identifier).mkdir()
    (tmp_path / identifier / "record.json").write_text(text, encoding="utf-8")
    study = Study(tmp_path)
    assert study.trials() == [] and study.unreadable() == [tmp_path / identifier / "record.json"]
