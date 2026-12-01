"""Offline tests for the backtest: the as-of date, date-limited headlines, the target that
forecasts without posting, and how resolved questions are picked. No network, no keys."""

import asyncio
import json
import types
from datetime import date, datetime, timedelta, timezone

import pytest
import yaml

import main
from evals import forecast, resolved

UTC = timezone.utc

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


def fake_question(opened="2026-07-01T12:00:00", resolved_at="2026-09-01T00:00:00", outcome="yes",
                  closed=None, forecasters=50, cp=0.31, cp_error=None):
    seen = []

    def get_cp_at_time(when):
        seen.append(when)
        if cp_error:
            raise cp_error
        return cp

    q = types.SimpleNamespace(
        id_of_post=41234, id_of_question=40999, page_url="https://www.metaculus.com/questions/41234/",
        question_text="Will the bill pass?", background_info="b", resolution_criteria="r",
        fine_print="f", resolution_string=outcome, num_forecasters=forecasters,
        open_time=datetime.fromisoformat(opened).replace(tzinfo=UTC),
        actual_resolution_time=datetime.fromisoformat(resolved_at).replace(tzinfo=UTC),
        close_time=datetime.fromisoformat(closed).replace(tzinfo=UTC) if closed else None,
        get_cp_at_time=get_cp_at_time,
    )
    q.cp_times = seen
    return q


AFTER = date(2026, 7, 1)


def test_a_question_is_forecast_a_week_after_it_opened_against_that_days_community():
    q = fake_question()
    pick = resolved.choose(q, AFTER)
    assert pick["as_of"] == "2026-07-08"
    assert set(q.cp_times) == {datetime(2026, 7, 8, tzinfo=UTC)}  # the start of the as-of day
    assert pick["outcome"] == "yes"
    assert pick["community"] == 0.31
    assert pick["post_id"] == 41234


@pytest.mark.parametrize("kwargs", [
    {"outcome": "annulled"},
    {"outcome": "ambiguous"},
    {"resolved_at": "2026-06-30T00:00:00"},           # resolved before the start date
    {"resolved_at": "2026-07-09T12:00:00"},           # under two days after the as-of day
    {"closed": "2026-07-05T00:00:00"},                # closed before the as-of day
    {"forecasters": 5},
    {"cp": None},
    {"cp_error": KeyError("history")},
])
def test_questions_that_cant_be_backtested_fairly_are_skipped(kwargs):
    assert resolved.choose(fake_question(**kwargs), AFTER) is None


@pytest.mark.parametrize("kwargs, reason", [
    ({"outcome": None}, resolved.MISSING_FIELDS),
    ({"outcome": "annulled"}, resolved.NOT_YES_OR_NO),
    ({"resolved_at": "2026-06-30T00:00:00"}, resolved.TOO_EARLY),
    ({"resolved_at": "2026-07-09T12:00:00"}, resolved.TOO_SOON),
    ({"closed": "2026-07-05T00:00:00"}, resolved.CLOSED),
    ({"forecasters": 5}, resolved.FEW_FORECASTERS),
    ({"cp": None}, resolved.NO_COMMUNITY),
    ({}, None),
])
def test_why_a_question_is_skipped(kwargs, reason):
    assert resolved.why_not(fake_question(**kwargs), AFTER) == reason


def test_pick_fetches_a_questions_page_when_the_list_leaves_fields_out(monkeypatch, tmp_path):
    from_list = fake_question(outcome=None, cp_error=KeyError("history"))
    page = fake_question()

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
    assert resolved.pick(1, AFTER, 10, out, suite) == 0
    assert Client.fetched == [41234]
    picks = json.loads(out.read_text(encoding="utf-8"))["picks"]
    assert [p["post_id"] for p in picks] == [41234]
    assert yaml.safe_load(suite.read_text(encoding="utf-8"))["tasks"][0]["id"] == "q41234"


def test_a_task_gives_the_bot_the_question_and_the_grader_the_outcome():
    q = fake_question(outcome="no")
    task = resolved.task_for(resolved.choose(q, AFTER), q)
    assert task["id"] == "q41234"
    assert task["input"]["question"] == "Will the bill pass?"
    assert task["input"]["as_of"] == "2026-07-08"
    assert "outcome" not in json.dumps(task["input"])
    assert task["graders"] == [{"type": "probability", "outcome": "no", "reference": 0.31}]


def test_the_suite_names_the_target_and_reads_back(tmp_path):
    q = fake_question()
    path = tmp_path / "suite.yaml"
    resolved.write_suite([resolved.task_for(resolved.choose(q, AFTER), q)], path)
    suite = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert suite["name"] == "sooth-resolved"
    assert suite["models"] == ["python:evals.forecast:forecast_one"]
    assert suite["tasks"][0]["input"]["as_of"] == "2026-07-08"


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


def test_as_of_day_is_seven_days_on():
    assert resolved.as_of_day(datetime(2026, 7, 30, 23, 0, tzinfo=UTC)) == date(2026, 8, 6)
    assert resolved.LEAD == timedelta(days=7)
