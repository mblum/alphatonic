import json
from html.parser import HTMLParser

import pandas as pd
import pytest

from alphatonic import ReportOptions, Study
from alphatonic.report.board import render_board


class Page(HTMLParser):
    def __init__(self, text):
        super().__init__()
        self.external = []
        self.capture = False
        self.payload = ""
        self.scripts = 0
        self.feed(text)

    def handle_starttag(self, tag, attrs):
        values = dict(attrs)
        if tag in ["script", "link"] and ("src" in values or "href" in values):
            self.external.append(values)
        if tag == "script":
            self.scripts += 1
            self.capture = values.get("id") == "chart-data"

    def handle_data(self, data):
        if self.capture:
            self.payload += data

    def handle_endtag(self, tag):
        if tag == "script":
            self.capture = False


def test_report_offline_strict_payload_escapes_custom_text_and_chart_kinds(result):
    attack = '</script><script>alert("x")</script>'
    page = result.render_tearsheet(
        title=attack, subtitle=attack, context={attack: attack}, footer=[attack], eyebrow=attack
    )
    parsed = Page(page)
    assert parsed.external == []
    assert attack not in page and "&lt;/script&gt;" in page
    specs = json.loads(parsed.payload)
    assert specs and {s["kind"] for s in specs.values()} == {
        "lines",
        "heatmap",
        "bars",
        "rolling",
        "intervals",
    }
    assert "\\u003c" in parsed.payload or attack not in parsed.payload
    for spec in specs.values():
        json.dumps(spec, allow_nan=False)
    assert result.config.horizons[0] in result.ic().columns


def test_report_legacy_missing_analyses_and_empty_rejection(result, tmp_path):
    result.persistence = None
    result.time_series = None
    assert "chart-data" in result.render_tearsheet(options=ReportOptions(min_periods=1))
    path = result.tearsheet(tmp_path / "nested" / "report.html")
    assert path.is_file()
    result.periods = result.periods.iloc[:0]
    with pytest.raises(ValueError):
        result.render_tearsheet()


def test_all_unavailable_report_keeps_nulls(result):
    result.periods[["spearman", "pearson"]] = float("nan")
    result.periods["status"] = "constant_signal"
    page = Page(result.render_tearsheet())
    specs = json.loads(page.payload)
    lines = [s for s in specs.values() if s["kind"] == "lines" and "panels" in s]
    assert any(
        panel.get("empty") == "No valid cross-sectional observations"
        for spec in lines
        for panel in spec["panels"]
    )


class Board(HTMLParser):
    """The headings of the list's columns and how many trials it lists."""

    def __init__(self, text):
        super().__init__()
        self.headings = []
        self.trials = 0
        self.scripts = []
        self.column = False
        self.feed(text)

    def handle_starttag(self, tag, attrs):
        values = dict(attrs)
        self.column = self.column or (tag == "th" and values.get("scope") == "col")
        if tag == "tr" and "trial" in (values.get("class") or "").split():
            self.trials += 1
        if tag == "script":
            self.scripts.append(values)

    def handle_data(self, data):
        if self.column and self.lasttag in ("a", "span") and data.strip():
            self.headings.append(data.strip())
            self.column = False


def test_board_overview_views_horizon_search_and_escaping(panel, config, tmp_path):
    study = Study(tmp_path)
    one = config.model_copy(update={"horizons": (1,)})
    study.evaluate(*panel, one, signal="trend", parameters={"length": 5, "scale": "atr"})
    study.evaluate(
        *panel,
        config,
        signal="trend",
        parameters={"length": 20, "scale": "atr"},
        note="neighbour <b>",
    )
    overview = ["Rank IC", "z", "p × trials", "Rank IC", "p × trials", "Cosine", "p × trials"]

    page = render_board(study)
    parsed = Board(page)
    assert parsed.headings == ["Signal", *overview, "Trials"] and parsed.trials == 2
    assert all("src" not in script for script in parsed.scripts)
    assert "neighbour &lt;b&gt;" in page and "neighbour <b>" not in page
    # A row is one line: the parameters are only in its details, with those that vary in bold.
    assert 'class="varied" title="Differs between the trials of trend"><dt>length</dt>' in page
    assert "<div><dt>scale</dt><dd>atr</dd></div>" in page and 'class="parameters"' not in page

    # The data are in a row's details, so no view shows them as columns, and `data` is no group.
    assert Board(render_board(study, show="data")).headings == ["Signal"]
    assert Board(render_board(study, show="")).headings == ["Signal"]
    everything = Board(render_board(study, show="cs,ts,cosine,testing"))
    assert len(everything.headings) == 19 and "Window" not in everything.headings
    assert ">Data</a>" not in page and "show=cosine%2Ccs%2Ctesting%2Cts" in page
    # A data column the list is sorted by is still shown, so the order is never unexplained.
    assert "Assets ▲" in Board(render_board(study, sort="assets", order="asc")).headings
    # A column the list is sorted by joins the overview, so the order is never unexplained.
    assert Board(render_board(study, sort="cs_p")).headings[:4] == ["Signal", "Rank IC", "z", "p ▲"]

    later = render_board(study, horizon=3)
    assert Board(later).trials == 1 and "1 more was not evaluated at this horizon" in later
    assert Board(render_board(study, horizon=3, rows="all")).trials == 2
    assert Board(render_board(study, search="LENGTH=20 neighbour")).trials == 1
    absent = render_board(study, search="absent")
    assert Board(absent).trials == 0 and "Clear the filter" in absent


def test_board_filters_by_bar_length_and_offers_it_only_when_lengths_differ(
    panel, config, tmp_path
):
    study = Study(tmp_path)
    study.evaluate(*panel, config, signal="daily")
    assert 'name="bar"' not in render_board(study)

    hours = pd.date_range("2024-01-01", periods=len(panel[0]), freq="h", tz="UTC", name="timestamp")
    study.evaluate(*(frame.set_axis(hours) for frame in panel), config, signal="hourly")
    page = render_board(study)
    assert Board(page).trials == 2
    assert page.index(">1h bars</option>") < page.index(">1d bars</option>")
    # Rows say their bar length while both are listed, and stop once the filter leaves one.
    assert 'title="Length of a bar">1h<' in page and 'title="Length of a bar">1d<' in page
    hourly = render_board(study, bar="1h", sort="cs_z")
    assert Board(hourly).trials == 1 and "Length of a bar" not in hourly
    assert "1 trial with 1h bars" in hourly and "bar=1h" in hourly
    unknown = render_board(study, bar="7min")
    assert Board(unknown).trials == 0 and "No trial with 7min bars" in unknown


def test_board_gives_each_interval_a_column_of_its_own_outside_the_overview(
    panel, config, tmp_path
):
    study = Study(tmp_path)
    study.evaluate(*panel, config, signal="momentum")
    trial = study.to_dict()["trials"][0]
    assert "95% interval" not in render_board(study)
    page = render_board(study, show="cs,ts,cosine,testing")
    row = page[page.index('<tr class="trial') : page.index('class="more"')]
    cells = [cell.split(">", 1)[1].split("</td>")[0] for cell in row.split("<td")[1:]]
    # The expected text comes from the stored record, not from the board's own formatting code.
    cs = f"[{trial['cs_ci_lower']:.3f}, {trial['cs_ci_upper']:.3f}]"
    assert cells[1] == cs and cells[0].endswith(f"{trial['cs_ic']:.4f}</span>")
    # The fixture turns the bootstrap off, so the time-series intervals are undefined, not zero.
    assert trial["ts_ci_lower"] is None and cells[6] == cells[11] == "–"
    assert "<span>95% interval</span>" in page and "sort=cs_ci" not in page
    assert 'title="Newey–West 95% interval of the rank IC"' in page
    assert "Signal" in render_board(study, sort="cs_ci")


@pytest.mark.parametrize(
    ("cs", "ts", "benchmark", "line"),
    [
        (
            "return",
            "vol_scaled",
            None,
            "Cross-section: forward return · time series: vol-scaled return "
            "(EWMA volatility, span 60 bars)",
        ),
        (
            "return",
            "residual",
            "BTC",
            "Cross-section: forward return · time series: residual return "
            "(beta to BTC, EWMA span 120 bars)",
        ),
        (
            "residual_vol_scaled",
            "vol_scaled",
            None,
            "Cross-section: vol-scaled residual return · time series: vol-scaled return "
            "(EWMA volatility, span 60 bars; beta to the benchmark, EWMA span 120 bars)",
        ),
    ],
)
def test_return_targets_line_names_the_benchmark_and_the_spans(cs, ts, benchmark, line):
    from alphatonic import EvaluationConfig
    from alphatonic.report import _targets

    config = EvaluationConfig(target=cs, time_series={"target": ts})
    assert _targets(config, benchmark) == line


def test_tearsheet_of_a_residual_evaluation_shows_the_escaped_benchmark(panel, config):
    from alphatonic import evaluate

    factor, prices = panel
    options = config.time_series.model_copy(update={"target": "residual_vol_scaled"})
    config = config.model_copy(
        update={"beta_span": 30, "beta_min_bars": 10, "time_series": options}
    )
    result = evaluate(factor, prices, config, benchmark=prices["asset1"].rename("<BTC>"))
    page = result.render_tearsheet()
    assert "beta to &lt;BTC&gt;, EWMA span 30 bars" in page and "<BTC>" not in page
    assert (
        "volatility-scaled residual return, in σ of the residual&#39;s horizon volatility" in page
    )
