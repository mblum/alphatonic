import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from alphatonic import evaluate
from alphatonic.inputs import (
    clean_factor,
    clean_groups,
    clean_prices,
    clean_regimes,
    prepare,
    utc_index,
)


def test_wide_long_level_order_and_unsorted_factor_equivalent(panel, config):
    x, p = panel
    expected = prepare(x, p, config)
    for factor in [x.iloc[::-1], x.stack(), x.stack().swaplevel()]:
        actual = prepare(factor, p, config)
        assert_frame_equal(actual.factor, expected.factor)
        assert_frame_equal(actual.prices, expected.prices)
    assert_frame_equal(x, panel[0])


@pytest.mark.parametrize("clean", [clean_prices, clean_factor])
def test_invalid_shape_and_labels(clean, panel):
    x = panel[0]
    for value, error, match in [
        (x.reset_index(drop=True), TypeError, "DatetimeIndex"),
        (pd.concat([x, x]), ValueError, "duplicate timestamps"),
        (pd.concat([x, x], axis=1), ValueError, "duplicate asset"),
        (x.astype(str).mask(x.notna(), "nonnumeric"), ValueError, "numeric"),
    ]:
        with pytest.raises(error, match=match):
            clean(value)
    bad = x.copy()
    bad.index = pd.DatetimeIndex([pd.NaT, *x.index[1:]])
    with pytest.raises(ValueError, match="NaT"):
        clean(bad)
    bad = x.copy()
    bad.columns = pd.MultiIndex.from_product([["field"], x.columns])
    with pytest.raises(ValueError):
        clean(bad)


@pytest.mark.parametrize("value", [0, -1, np.inf, -np.inf])
def test_prices_reject_nonpositive_or_infinite(panel, value):
    p = panel[1].copy()
    p.iloc[1, 1] = value
    with pytest.raises(ValueError, match="positive|finite"):
        clean_prices(p)


def test_inputs_types_no_scores_short_no_assets_and_off_grid(panel, config):
    x, p = panel
    with pytest.raises(TypeError):
        clean_prices([])
    with pytest.raises(TypeError):
        clean_factor([])
    with pytest.raises(ValueError):
        clean_factor(pd.Series([1, 2]))
    with pytest.raises(TypeError):
        clean_factor(pd.Series([1], index=pd.MultiIndex.from_tuples([("a", "b")])))
    long = x.stack()
    long = pd.concat([long, long])
    with pytest.raises(ValueError, match="duplicate"):
        clean_factor(long)
    with pytest.raises(ValueError, match="sorted"):
        clean_prices(p.iloc[::-1])
    with pytest.raises(ValueError, match="finite scores"):
        prepare(x * np.nan, p, config)
    with pytest.raises(ValueError, match="at least two"):
        prepare(x, p.iloc[:1], config)
    with pytest.raises(ValueError, match="no factor asset"):
        prepare(x.rename(columns=lambda c: c + "x"), p, config)
    stray = x.iloc[:1].copy()
    stray.index += pd.Timedelta(1, "h")
    with pytest.raises(ValueError, match="not in prices"):
        prepare(pd.concat([x, stray]), p, config)
    actual = prepare(pd.concat([x, stray * np.nan]), p, config)
    assert len(actual.factor) == len(x)


def test_overlap_order_warning_missing_assets_and_input_immutability(panel, config):
    x, p = panel
    original = x.copy(deep=True)
    factor = x.iloc[:, :2].assign(unpriced=1)
    with pytest.warns(UserWarning, match="no prices"):
        result = prepare(factor, p, config)
    assert list(result.factor) == list(p)
    assert result.factor.iloc[:, 2:].isna().all().all()
    assert_frame_equal(x, original)
    inf = x.copy()
    inf.iloc[0, 0] = np.inf
    assert pd.isna(clean_factor(inf).iloc[0, 0])


def test_windows_history_regular_irregular_and_timezone(panel, config):
    x, p = panel
    result = prepare(x, p, config.model_copy(update={"start": x.index[10], "end": x.index[30]}))
    assert len(result.factor) == 20 and len(result.history) == 30
    assert result.bar == pd.Timedelta(1, "D")
    result = prepare(x.drop(x.index[20]), p.drop(p.index[20]), config)
    assert result.bar is None
    for kwargs in [
        {"start": pd.Timestamp("2030-01-01", tz="UTC")},
        {
            "start": pd.Timestamp("2030-01-01", tz="UTC"),
            "end": pd.Timestamp("2030-02-01", tz="UTC"),
        },
    ]:
        with pytest.raises(ValueError):
            prepare(x, p, config.model_copy(update=kwargs))
    index = pd.date_range("2024-10-26", periods=4, freq="D", tz="Europe/Berlin")
    assert utc_index(index, "test").equals(index.tz_convert("UTC").rename("timestamp"))
    naive = pd.date_range("2024-01-01", periods=3).as_unit("us")
    assert utc_index(naive, "test").dtype == pd.DatetimeTZDtype("ns", "UTC")


def test_group_labels_static_point_in_time_text_and_missing(panel):
    x, p = panel
    grid, assets = p.index, p.columns
    static = clean_groups(
        {assets[0]: "b", assets[1]: 2, assets[2]: "2", "unpriced": "x"}, grid, assets
    )
    assert static.names == ("2", "b")  # sorted text; the unpriced asset's label is ignored
    assert static.codes.shape == (len(grid), len(assets))
    assert static.codes[0].tolist() == [1, 0, 0, -1, -1]
    frame = pd.DataFrame("a", index=p.index[::-1], columns=assets)  # any row order
    frame.iloc[0, 1] = np.nan
    frame.loc[p.index[5], assets[2]] = None
    dynamic = clean_groups(frame, grid, assets)
    assert dynamic.names == ("a",)
    assert dynamic.codes[-1, 1] == -1 and dynamic.codes[5, 2] == -1
    assert (dynamic.codes == 0).sum() == len(grid) * len(assets) - 2


@pytest.mark.parametrize(
    ("groups", "error", "match"),
    [
        ([("a", 1)], TypeError, "mapping or Series"),
        ("sector", TypeError, "mapping or Series"),
        ({"nobody": "a"}, ValueError, "none of the priced assets"),
        (pd.Series(["a", "b"], index=["asset0", "asset0"]), ValueError, "more than once"),
        ({"asset0": ""}, ValueError, "empty text"),
        (
            pd.Series("a", index=pd.MultiIndex.from_tuples([("2024-01-01", "asset0")])),
            ValueError,
            "unstack",
        ),
    ],
    ids=["list", "text", "no-priced-asset", "repeated-asset", "empty-label", "long-series"],
)
def test_group_label_errors(panel, groups, error, match):
    _, p = panel
    with pytest.raises(error, match=match):
        clean_groups(groups, p.index, p.columns)


def test_point_in_time_group_errors(panel):
    _, p = panel
    frame = pd.DataFrame("a", index=p.index, columns=p.columns)
    for bad, error, match in [
        (frame.iloc[1:], ValueError, "no row for 1 of the 100 bars"),
        (pd.concat([frame, frame.iloc[:1]]), ValueError, "duplicate timestamps"),
        (pd.concat([frame, frame.iloc[:, :1]], axis=1), ValueError, "duplicate asset"),
        (frame.reset_index(drop=True), TypeError, "DatetimeIndex"),
        (frame.set_axis(["x"] * 5, axis=1), ValueError, "none of the priced assets|duplicate"),
    ]:
        with pytest.raises(error, match=match):
            clean_groups(bad, p.index, p.columns)


def test_regime_labels_and_errors(panel):
    _, p = panel
    regimes = pd.Series(["up"] * 50 + [None] * 10 + ["down"] * 40, index=p.index.tz_localize(None))
    labels = clean_regimes(regimes, p.index)  # naive timestamps are UTC
    assert labels.names == ("down", "up")
    assert labels.codes.tolist() == [1] * 50 + [-1] * 10 + [0] * 40
    for bad, error, match in [
        (regimes.to_frame(), TypeError, "Series of labels"),
        (regimes.reset_index(drop=True), TypeError, "DatetimeIndex"),
        (regimes.iloc[:-1], ValueError, "no row for 1 of the 100 bars"),
        (pd.concat([regimes, regimes.iloc[:1]]), ValueError, "duplicate timestamps"),
        (pd.Series(np.nan, index=p.index), ValueError, "no label at any bar"),
        (regimes.where(regimes.isna(), ""), ValueError, "empty text"),
    ]:
        with pytest.raises(error, match=match):
            clean_regimes(bad, p.index)


def test_evaluate_checks_groups_and_regimes_before_computing(panel, config, monkeypatch):
    import alphatonic.evaluation as evaluation

    def refuse(*args, **kwargs):
        raise AssertionError("computed before the labels were checked")

    monkeypatch.setattr(evaluation, "cross_sectional_ic", refuse)
    x, p = panel
    with pytest.raises(ValueError, match="no row for"):
        evaluate(x, p, config, regimes=pd.Series("a", index=p.index[1:]))
    with pytest.raises(TypeError, match="mapping or Series"):
        evaluate(x, p, config, groups=["a"])
    # Only the bars of the window need labels.
    window = config.model_copy(update={"start": p.index[10], "end": p.index[20]})
    with pytest.raises(AssertionError, match="computed before"):
        evaluate(x, p, window, regimes=pd.Series("a", index=p.index[10:20]))
