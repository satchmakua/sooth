"""Offline tests for the backtest: the as-of date, date-limited headlines, the target that
forecasts without posting, and how resolved questions are picked. No network, no keys."""

import asyncio
import json
import types
from datetime import UTC, date, datetime

import pytest
import yaml

import main
from evals import forecast, resolved

RSS = """<?xml version="1.0"?><rss><channel>
<item><title>Before the cutoff</title><pubDate>Tue, 28 Jul 2026 09:00:00 GMT</pubDate><source>A</source></item>
<item><title>On the cutoff day</title><pubDate>Sat, 01 Aug 2026 01:00:00 GMT</pubDate><source>B</source></item>
<item><title>After the cutoff</title><pubDate>Mon, 10 Aug 2026 12:00:00 GMT</pubDate><source>C</source></item>
<item><title>No date at all</title><source>D</source></item>
</channel></rss>"""


def fake_get(monkeypatch, body=RSS):
    urls = []

    def get(url, **kwargs):
        urls.append(url)
        return types.SimpleNamespace(content=body.encode())

    monkeypatch.setattr(main.requests, "get", get)
    return urls


# --- the as-of date ---


def test_forecast_date_is_today_without_an_as_of_day():
    assert main.forecast_date() == datetime.now().strftime("%Y-%m-%d")


def test_forecast_date_is_the_as_of_day_while_one_is_set():
    token = main.AS_OF.set(date(2026, 8, 1))
    try:
        assert main.forecast_date() == "2026-08-01"
    finally:
        main.AS_OF.reset(token)
    assert main.forecast_date() == datetime.now().strftime("%Y-%m-%d")


def test_headlines_before_a_day_ask_for_it_and_drop_later_ones(monkeypatch):
    urls = fake_get(monkeypatch)
    lines = main._headlines("moderna fda", before=date(2026, 8, 1))
    assert "before%3A2026-08-01" in urls[0]
    assert lines == ["2026-07-28 | A | Before the cutoff"]


def test_headlines_without_a_day_keep_everything(monkeypatch):
    urls = fake_get(monkeypatch)
    lines = main._headlines("moderna fda")
    assert "before" not in urls[0]
    assert len(lines) == 4


def test_news_research_limits_every_search_to_the_as_of_day(monkeypatch):
    seen = []

    def headlines(query, limit=8, before=None):
        seen.append(before)
        return ["2026-07-28 | A | Before the cutoff"]

    class QueryWriter:
        async def invoke(self, prompt):
            return "first query\nsecond query"

    monkeypatch.setattr(main, "_headlines", headlines)
    question = types.SimpleNamespace(question_text="Will it pass?", resolution_criteria="If it passes.")

    async def run():
        main.AS_OF.set(date(2026, 8, 1))
        return await main.news_research(question, QueryWriter())

    text = asyncio.run(run())
    assert seen == [date(2026, 8, 1), date(2026, 8, 1)]
    assert "published before 2026-08-01" in text


# --- the backtest target ---


def test_forecast_one_forecasts_as_of_the_day_and_never_posts(monkeypatch):
    seen = {}

    async def fake_forecast(self, question):
        seen["as_of"] = main.AS_OF.get()
        seen["publish"] = self.publish_reports_to_metaculus
        seen["question"] = question
        return types.SimpleNamespace(
            prediction=0.58,
            explanation="*Forecaster 1*: 78.0%\n*Forecaster 2*: 58.0%\n*Forecaster 3*: 40.0%",
        )

    monkeypatch.setattr(main.FallTemplateBot2026, "forecast_question", fake_forecast)
    item = {"post_id": 41234, "question_id": 40999, "url": "https://www.metaculus.com/questions/41234/",
            "question": "Will the bill pass?", "background": "b", "resolution_criteria": "r",
            "fine_print": "f", "as_of": date(2026, 8, 1)}
    out = asyncio.run(forecast.forecast_one(item))

    assert out == {"probability": 0.58, "forecasts": [0.78, 0.58, 0.4], "as_of": "2026-08-01"}
    assert seen["as_of"] == date(2026, 8, 1)
    assert seen["publish"] is False
    assert seen["question"].question_text == "Will the bill pass?"
    assert seen["question"].resolution_string is None  # the bot never sees the outcome
    assert main.AS_OF.get() is None  # and the live bot's date is back afterwards


# --- picking resolved questions ---


def fake_question(closed="2026-08-20T12:00:00", resolved_at="2026-09-01T00:00:00", outcome="yes",
                  actual_close=None, forecasters=50, cp=0.31):
    when = lambda text: datetime.fromisoformat(text).replace(tzinfo=UTC)  # noqa: E731
    inner = {"actual_close_time": actual_close + "Z"} if actual_close else {}
    return types.SimpleNamespace(
        id_of_post=41234, id_of_question=40999, page_url="https://www.metaculus.com/questions/41234/",
        question_text="Will the bill pass?", background_info="b", resolution_criteria="r",
        fine_print="f", resolution_string=outcome, num_forecasters=forecasters,
        close_time=when(closed) if closed else None,
        actual_resolution_time=when(resolved_at) if resolved_at else None,
        community_prediction_at_access_time=cp,
        api_json={"question": inner},
    )


AFTER = date(2026, 7, 1)


def test_a_question_is_forecast_as_of_the_day_it_closed_against_the_latest_community():
    pick = resolved.choose(fake_question(), AFTER)
    assert pick["as_of"] == "2026-08-20"
    assert pick["closed"] == "2026-08-20T12:00:00+00:00"
    assert pick["outcome"] == "yes"
    assert pick["community"] == 0.31
    assert pick["post_id"] == 41234


def test_the_actual_close_time_wins_over_the_scheduled_one():
    q = fake_question(closed="2026-12-31T00:00:00", actual_close="2026-08-03T09:00:00")
    assert resolved.closed_at(q) == datetime(2026, 8, 3, 9, tzinfo=UTC)
    assert resolved.choose(q, AFTER)["as_of"] == "2026-08-03"


def test_a_question_that_resolved_early_closed_when_it_resolved():
    q = fake_question(closed="2026-12-31T00:00:00", resolved_at="2026-09-01T06:00:00")
    assert resolved.closed_at(q) == datetime(2026, 9, 1, 6, tzinfo=UTC)
    assert resolved.choose(q, AFTER)["as_of"] == "2026-09-01"


@pytest.mark.parametrize("kwargs", [
    {"outcome": "annulled"},
    {"outcome": "ambiguous"},
    {"resolved_at": "2026-06-30T00:00:00"},           # resolved before the start date
    {"forecasters": 5},
    {"cp": None},
])
def test_questions_that_cant_be_backtested_fairly_are_skipped(kwargs):
    assert resolved.choose(fake_question(**kwargs), AFTER) is None


@pytest.mark.parametrize("kwargs, reason", [
    ({"outcome": None}, resolved.MISSING_FIELDS),
    ({"closed": None}, resolved.MISSING_FIELDS),
    ({"resolved_at": None}, resolved.MISSING_FIELDS),
    ({"outcome": "annulled"}, resolved.NOT_YES_OR_NO),
    ({"resolved_at": "2026-06-30T00:00:00"}, resolved.TOO_EARLY),
    ({"forecasters": 5}, resolved.FEW_FORECASTERS),
    ({"cp": None}, resolved.NO_COMMUNITY),
    ({}, None),
])
def test_why_a_question_is_skipped(kwargs, reason):
    assert resolved.why_not(fake_question(**kwargs), AFTER) == reason


@pytest.mark.parametrize("before, reason", [
    (date(2026, 9, 1), resolved.TOO_LATE),  # it resolved on Sep 1
    (date(2026, 9, 2), None),
])
def test_an_end_date_leaves_out_questions_resolved_since(before, reason):
    assert resolved.why_not(fake_question(), AFTER, before) == reason


def test_pick_fetches_a_questions_page_when_the_list_leaves_fields_out(monkeypatch, tmp_path, caplog):
    from_list = fake_question(outcome=None, cp=None)
    page = fake_question(outcome="no", cp=0.0731)

    class Client:
        fetched = []

        def get_question_by_post_id(self, post_id):
            self.fetched.append(post_id)
            return page

    async def candidates(client, after, pool):
        return [from_list]

    monkeypatch.setattr(resolved, "_client", Client)
    monkeypatch.setattr(resolved, "_candidates", candidates)
    out, suite = tmp_path / "questions.json", tmp_path / "suite.yaml"
    with caplog.at_level("INFO", logger="evals.resolved"):
        assert resolved.pick(1, AFTER, 10, out, suite) == 0
    assert Client.fetched == [41234]
    saved = json.loads(out.read_text(encoding="utf-8"))
    assert saved["project"] == resolved.BENCHMARK_PROJECT
    assert [p["post_id"] for p in saved["picks"]] == [41234]
    assert yaml.safe_load(suite.read_text(encoding="utf-8"))["tasks"][0]["id"] == "q41234"
    # The log is public: it names no outcome, community forecast or question text.
    assert "Will the bill pass?" not in caplog.text
    assert "0.0731" not in caplog.text
    assert "'no'" not in caplog.text and "=no" not in caplog.text


def test_the_pick_stops_and_says_why_when_no_page_has_an_outcome(monkeypatch, tmp_path, caplog):
    class Client:
        def get_question_by_post_id(self, post_id):
            return fake_question(outcome=None, cp=None)

    async def candidates(client, after, pool):
        return [fake_question(outcome=None, cp=None) for _ in range(8)]

    monkeypatch.setattr(resolved, "_client", Client)
    monkeypatch.setattr(resolved, "_candidates", candidates)
    with caplog.at_level("INFO", logger="evals.resolved"):
        assert resolved.pick(5, AFTER, 10, tmp_path / "q.json", None) == 1
    assert "Bot Benchmarking access" in caplog.text
    assert "fetching 5 question pages" in caplog.text


def test_a_task_gives_the_bot_the_question_and_the_grader_the_outcome():
    q = fake_question(outcome="no")
    task = resolved.task_for(resolved.choose(q, AFTER), q)
    assert task["id"] == "q41234"
    assert task["input"]["question"] == "Will the bill pass?"
    assert task["input"]["as_of"] == "2026-08-20"
    assert "outcome" not in json.dumps(task["input"])
    assert task["graders"] == [{"type": "probability", "outcome": "no", "reference": 0.31}]


def test_the_suite_names_the_target_and_reads_back(tmp_path):
    q = fake_question()
    path = tmp_path / "suite.yaml"
    resolved.write_suite([resolved.task_for(resolved.choose(q, AFTER), q)], path)
    suite = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert suite["name"] == "sooth-resolved"
    assert suite["models"] == ["python:evals.forecast:forecast_one"]
    assert suite["tasks"][0]["input"]["as_of"] == "2026-08-20"


def test_baseline_from_a_finished_run(tmp_path):
    run = tmp_path / "run-20261129-120000.json"
    run.write_text(json.dumps({"summary": [{
        "suite": "sooth-resolved", "model": "python:evals.forecast:forecast_one",
        "pass_rate": 1.0, "mean_judge": None, "brier": 0.1812}], "results": []}))
    out = tmp_path / "baseline.json"
    assert resolved.baseline(str(tmp_path / "run-*.json"), out) == 0
    assert json.loads(out.read_text()) == {
        "sooth-resolved::python:evals.forecast:forecast_one":
            {"pass_rate": 1.0, "mean_judge": None, "brier": 0.1812}}


def test_the_forecasts_csv_has_one_row_per_question(tmp_path):
    scored = {
        "prompt": json.dumps({"post_id": 41234, "url": "https://www.metaculus.com/questions/41234/",
                              "as_of": "2026-07-08"}),
        "output": json.dumps({"probability": 0.58, "forecasts": [0.78, 0.58, 0.4]}),
        "grades": [{"grader": "probability", "passed": True, "detail": "...", "metrics": {
            "p": 0.58, "outcome": 1, "brier": 0.1764, "log": -0.5447,
            "ref_p": 0.31, "ref_brier": 0.4761, "ref_log": -1.1712}}],
        "error": None,
    }
    crashed = {"prompt": json.dumps({"post_id": 41235, "as_of": "2026-07-09"}), "output": "",
               "grades": [], "error": "every model is out of daily requests"}
    run = tmp_path / "run-1.json"
    run.write_text(json.dumps({"summary": [], "results": [scored, crashed]}))
    csv_path = tmp_path / "forecasts.csv"
    assert resolved.baseline(str(run), tmp_path / "b.json", csv_path) == 0

    import csv
    rows = list(csv.DictReader(csv_path.open(encoding="utf-8")))
    assert rows[0]["post_id"] == "41234"
    assert rows[0]["outcome"] == "yes"
    assert rows[0]["sooth"] == "0.58"
    assert rows[0]["community"] == "0.31"
    assert rows[0]["forecasts"] == "0.78 0.58 0.4"
    assert rows[0]["brier"] == "0.1764"
    assert rows[1]["error"] == "every model is out of daily requests"
    assert rows[1]["brier"] == ""


def test_backtest_calls_go_only_to_providers_that_dont_train(monkeypatch):
    monkeypatch.delenv("SOOTH_NO_DATA_COLLECTION", raising=False)
    assert main.openrouter_routing("openrouter/google/gemma-4-31b-it") is None
    monkeypatch.setenv("SOOTH_NO_DATA_COLLECTION", "1")
    assert main.openrouter_routing("openrouter/google/gemma-4-31b-it") == {
        "provider": {"data_collection": "deny"}}
    assert main.openrouter_routing("gemini/gemini-3.8-flash") is None
