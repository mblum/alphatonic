import re

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from alphatonic.inputs import clean_cash_flows, clean_factor, clean_prices, prepare, utc_index


def test_wide_long_level_order_and_unsorted_factor_equivalent(panel, config):
    x, p = panel
    expected = prepare(x, p, config)
    for factor in [x.iloc[::-1], x.stack(), x.stack().swaplevel()]:
        actual = prepare(factor, p, config)
        assert_frame_equal(actual.factor, expected.factor)
        assert_frame_equal(actual.prices, expected.prices)
    assert_frame_equal(x, panel[0])


def _cash_flows_against(prices):
    return lambda flows: clean_cash_flows(flows, prices)


@pytest.mark.parametrize("name", ["prices", "factor", "cash_flows"])
def test_invalid_shape_and_labels(name, panel):
    clean = {
        "prices": clean_prices,
        "factor": clean_factor,
        "cash_flows": _cash_flows_against(panel[1]),
    }[name]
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


def _flows(panel, value=0.0):
    return panel[1] * 0 + value


def test_cash_flows_reject_infinite_values_and_missing_assets_and_ignore_extra_ones(panel):
    x, p = panel
    flows = _flows(panel)
    flows.iloc[3, 2] = np.inf
    with pytest.raises(ValueError, match="finite.*NaN for an unknown cash flow and 0 for none"):
        clean_cash_flows(flows, p)
    with pytest.raises(ValueError, match="no column for 2 priced assets: asset1, asset3") as error:
        clean_cash_flows(_flows(panel).drop(columns=["asset1", "asset3"]), p)
    assert "unknown, not zero" in str(error.value)
    assert "cash_flows.reindex(columns=prices.columns, fill_value=0)" in str(error.value)
    extra = _flows(panel, 0.001).assign(other=1.0)[["other", *reversed(p.columns)]]
    cleaned = clean_cash_flows(extra, p)
    assert list(cleaned) == list(p) and (cleaned == 0.001).all().all()


def test_cash_flows_on_rows_between_prices_are_refused_unless_empty_or_outside(panel, config):
    x, p = panel
    flows = _flows(panel)
    between = pd.DataFrame(0.001, index=[p.index[10] + pd.Timedelta(8, "h")], columns=p.columns)
    with pytest.raises(ValueError, match="1 timestamps that are not rows of prices.*add up"):
        prepare(x, p, config, pd.concat([flows, between]).sort_index())
    # A row of NaN between prices, and rows before the first price or at or after the end,
    # belong to no bar of the evaluation.
    outside = pd.DataFrame(
        0.001,
        index=[p.index[0] - pd.Timedelta(1, "D"), p.index[-1] + pd.Timedelta(1, "D")],
        columns=p.columns,
    )
    padded = pd.concat([flows, between * np.nan, outside]).sort_index()
    aligned = prepare(x, p, config, padded).cash_flows
    assert aligned.index.equals(p.index) and (aligned == 0).all().all()
    bounded = config.model_copy(update={"end": p.index[50]})
    late = pd.concat([flows, between.set_axis([p.index[60] + pd.Timedelta(8, "h")])]).sort_index()
    assert len(prepare(x, p, bounded, late).cash_flows) == 50


@pytest.mark.parametrize("excess", [0.0, 0.5])
def test_cash_flows_refuse_a_total_return_of_minus_100_percent_or_less(panel, config, excess):
    x, p = panel
    flows = _flows(panel)
    ratio = p.iloc[7, 1] / p.iloc[6, 1]
    flows.iloc[7, 1] = -ratio - excess  # wipes out the long's position, or more
    stamp = re.escape(str(p.index[7]))
    with pytest.raises(ValueError, match=f"asset1 at {stamp} .*-100% or less.*-0.0001"):
        prepare(x, p, config, flows)
    # Where the previous price is missing, the bar has no return and its cash flow is unused.
    gap = p.copy()
    gap.iloc[6, 1] = np.nan
    assert prepare(x, gap, config, flows).cash_flows.iloc[7, 1] == flows.iloc[7, 1]


def test_unknown_cash_flows_on_priced_bars_of_the_window_warn_and_align_as_nan(panel, config):
    x, p = panel
    flows = _flows(panel)
    flows.iloc[40, 0] = np.nan
    p = p.copy()
    p.iloc[30, 3] = np.nan  # the bars ending at rows 30 and 31 of asset3 have no return
    flows.iloc[30, 3] = np.nan  # so their unknown cash flows are not counted
    flows = flows.drop(index=p.index[[20, 21]])  # two missing rows of five assets
    with pytest.warns(UserWarning, match=r"unknown \(NaN\) on 11 of 493 priced bars") as caught:
        aligned = prepare(x, p, config, flows).cash_flows
    assert len(caught) == 1
    assert aligned.loc[p.index[[20, 21]]].isna().all().all() and np.isnan(aligned.iloc[40, 0])
    # Before the window, an unknown cash flow affects only the volatility estimate: no warning.
    late = config.model_copy(update={"start": p.index[45]})
    assert prepare(x, p, late, flows).cash_flows.iloc[:45].isna().any().any()


def test_cash_flows_timestamps_are_utc_like_prices(panel, config):
    x, p = panel
    naive = _flows(panel, 0.001).tz_convert(None)
    aligned = prepare(x, p, config, naive).cash_flows
    assert aligned.index.equals(p.index) and (aligned == 0.001).all().all()
    berlin = _flows(panel, 0.001).tz_convert("Europe/Berlin")
    assert prepare(x, p, config, berlin).cash_flows.equals(aligned)
