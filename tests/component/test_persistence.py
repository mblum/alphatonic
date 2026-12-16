import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from alphatonic import Evaluation, evaluate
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
    if version < 6:
        assert set(result.diagnostics().values()) == {None}
        assert "Concentration in a few" not in result.render_tearsheet()


def test_format_6_diagnostics_read_labels_as_text_and_times_as_utc():
    result = Evaluation.load(DATA / "v6")
    # Labels that a CSV reader would take for numbers or missing values stay text.
    assert result.groups.group.tolist() == ["1", "NA"]
    assert result.regimes.regime.tolist() == ["2", "null"]
    assert result.groups.status.tolist() == ["too_few_periods", "insufficient_assets"]
    assert result.groups.n_periods.tolist() == [1, 0] and np.isnan(result.groups["mean"].iloc[1])
    concentration = result.concentration
    assert concentration.analysis.tolist() == ["cs", "ts"]
    assert concentration.best_month.iloc[0] == pd.Timestamp("2024-01-01", tz="UTC")
    assert pd.isna(concentration.best_month.iloc[1]) and np.isnan(concentration.top_share).all()
    assert result.calendar.value.tolist() == [0, 1]
    assert result.calendar.status.tolist() == ["too_few_periods", "no_valid_periods"]
    quality = result.data_quality
    assert quality.first_priced.iloc[0] == pd.Timestamp("2024-01-01", tz="UTC")
    assert quality.last_priced.iloc[0] == pd.Timestamp("2024-01-02", tz="UTC")
    assert pd.isna(quality.first_priced.iloc[1]) and np.isnan(quality.stale_fraction.iloc[1])
    assert quality.status.tolist() == ["valid", "no_prices"]
    json.dumps(result.to_dict(), allow_nan=False)
    page = result.render_tearsheet()
    assert 'id="cs-groups"' in page and 'id="cs-regimes"' in page and "NA</th>" in page


def test_diagnostics_roundtrip_with_text_labels_and_stale_files_removed(panel, config, tmp_path):
    factor, prices = panel
    assets = list(prices)
    groups = {asset: ["NA", "1", "null"][j % 3] for j, asset in enumerate(assets)}
    regimes = pd.Series(np.where(np.arange(len(prices)) < 50, "1", "N/A"), index=prices.index)
    result = evaluate(factor, prices, config, groups=groups, regimes=regimes)
    result.save(tmp_path)
    loaded = Evaluation.load(tmp_path)
    for name, table in result.diagnostics().items():
        assert table is not None, name
        same_frame(getattr(loaded, name), table)
    result.groups = result.regimes = None
    result.save(tmp_path)
    assert not list(tmp_path.glob("ic_groups.csv*")) and not list(tmp_path.glob("ic_regimes*"))
    reloaded = Evaluation.load(tmp_path)
    assert reloaded.groups is None and reloaded.regimes is None
    same_frame(reloaded.calendar, result.calendar)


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
    result.save(tmp_path)
    assert not (tmp_path / "ic_by_timestamp.csv").exists()
    assert not list(tmp_path.glob("persistence_*"))
    assert Evaluation.load(tmp_path).persistence is None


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
