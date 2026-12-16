import json
from pathlib import Path

import numpy as np
import pytest

from alphatonic import Evaluation
from tests.support.assertions import same_frame

DATA = Path(__file__).parents[1] / "data" / "evaluations"


def test_roundtrip_every_table_metadata_and_deterministic_gzip(result, tmp_path):
    result.save(tmp_path)
    first = {p.name: p.read_bytes() for p in tmp_path.glob("*.gz")}
    loaded = Evaluation.load(tmp_path)
    for name in ["periods", "summary", "quantiles"]:
        same_frame(getattr(loaded, name), getattr(result, name))
    for subsystem in ["time_series", "persistence"]:
        for name, table in getattr(result, subsystem).tables().items():
            same_frame(getattr(loaded, subsystem).tables()[name], table)
    same_frame(loaded.break_even, result.break_even)
    assert json.loads((tmp_path / "evaluation.json").read_text())["format_version"] == 6
    assert (
        loaded.config == result.config and loaded.start == result.start and loaded.end == result.end
    )
    assert loaded.bar == result.bar and loaded.forward_returns == {} and loaded.volatility is None
    result.save(tmp_path)
    assert first == {p.name: p.read_bytes() for p in tmp_path.glob("*.gz")}
    json.dumps(loaded.to_dict(), allow_nan=False)


@pytest.mark.parametrize("version", [1, 2, 3, 4, 5, 6])
def test_immutable_historical_evaluations_readable(version):
    result = Evaluation.load(DATA / f"v{version}")
    assert result.periods.n_pairs.tolist() == [3, 0]
    assert result.periods.status.tolist() == ["valid", "insufficient_assets"]
    assert result.periods.spearman.iloc[0] == 1
    assert result.time_series is None and result.persistence is None
    if version == 1:
        assert result.config.target == result.config.time_series.target == "return"
    assert (result.break_even is None) == (version < 6)


def test_hand_written_break_even_table_of_format_6():
    table = Evaluation.load(DATA / "v6").break_even
    assert table.scope.tolist() == ["cs", "ts", "asset", "asset"]
    assert table.asset.isna().tolist() == [True, True, False, False]
    assert table.asset.iloc[2:].tolist() == ["a", "b"]
    assert table.n_held.tolist() == [40, 38, 38, 0] and table.hac_lags.eq(3).all()
    np.testing.assert_array_equal(table.break_even_bps, [12.5, 250, np.nan, np.nan])
    np.testing.assert_array_equal(table.mean_turnover, [0.4, 80, 0, np.nan])
    assert table.status.tolist() == ["valid", "valid", "zero_turnover", "no_volatility"]
    metrics = Evaluation.load(DATA / "v6").metrics()
    assert metrics["break_even.cs.h1.break_even_bps"] == 12.5
    assert "break_even.ts.h1.hac_z" in metrics
    assert not any(key.startswith("break_even.asset") for key in metrics)


def test_metadata_errors_missing_tables_fallback_and_compressed_preference(result, tmp_path):
    with pytest.raises(ValueError, match="EvaluationConfig"):
        Evaluation.load(tmp_path)
    result.save(tmp_path)
    metadata = tmp_path / "evaluation.json"
    data = json.loads(metadata.read_text())
    metadata.write_text("{")
    with pytest.raises(json.JSONDecodeError):
        Evaluation.load(tmp_path)
    metadata.write_text(json.dumps({**data, "format_version": 999}))
    with pytest.raises(ValueError, match="format"):
        Evaluation.load(tmp_path)
    metadata.unlink()
    loaded = Evaluation.load(tmp_path, result.config)
    assert loaded.start == result.start and loaded.end == result.end and loaded.bar == result.bar
    (tmp_path / "ic_by_timestamp.csv").write_text("corrupt")
    assert len(Evaluation.load(tmp_path, result.config).periods) == len(result.periods)
    (tmp_path / "ic_by_timestamp.csv.gz").unlink()
    (tmp_path / "ic_by_timestamp.csv").unlink()
    with pytest.raises(FileNotFoundError):
        Evaluation.load(tmp_path, result.config)


def test_repeated_save_removes_plain_and_stale_persistence(result, tmp_path):
    result.save(tmp_path)
    (tmp_path / "ic_by_timestamp.csv").write_text("stale")
    result.persistence = None
    result.break_even = None
    result.save(tmp_path)
    assert not (tmp_path / "ic_by_timestamp.csv").exists()
    assert not list(tmp_path.glob("persistence_*"))
    assert not list(tmp_path.glob("break_even*"))
    loaded = Evaluation.load(tmp_path)
    assert loaded.persistence is None and loaded.break_even is None


def test_table_write_failure_is_visible_and_not_transactional(result, tmp_path, monkeypatch):
    import alphatonic.persistence as storage

    def fail(*args, **kwargs):
        raise OSError("injected table failure")

    monkeypatch.setattr(storage, "_write", fail)
    with pytest.raises(OSError, match="injected"):
        result.save(tmp_path)
    assert not (tmp_path / "evaluation.json").exists()


def test_replacing_evaluation_without_time_series_removes_stale_tables(result, tmp_path):
    result.save(tmp_path)
    result.time_series = None
    result.save(tmp_path)
    assert not list(tmp_path.glob("ts_*.csv*"))
    assert Evaluation.load(tmp_path).time_series is None
