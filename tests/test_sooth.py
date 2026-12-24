"""Offline tests for what Sooth adds to the template bot: model rotation and pacing, the
daily-cap fallback, and the free headline research. No network calls and no keys."""

import asyncio
import time
import types

import pytest

import main

GAP_VARS = ("SOOTH_OPENROUTER_GAP", "SOOTH_FORECAST_GAP", "SOOTH_PARSER_GAP")


@pytest.fixture(autouse=True)
def fresh_pacing_state(monkeypatch):
    """Each test starts with no pacing history and no gaps, unless it sets one."""
    main.PacedLlm._locks.clear()
    main.PacedLlm._last_call.clear()
    main.PacedLlm._spent_today.clear()
    for var in GAP_VARS:
        monkeypatch.setenv(var, "0")
    yield


def fake_backend(monkeypatch, behavior):
    """Swap the network call under PacedLlm for behavior(model), which returns or raises."""
    calls = []

    async def fake(self, prompt):
        model = self.litellm_kwargs["model"]
        calls.append(model)
        return behavior(model)

    monkeypatch.setattr(main.GeneralLlm, "_call_litellm", fake)
    return calls


# --- rotation and pacing ---


def test_rotates_through_models(monkeypatch):
    calls = fake_backend(monkeypatch, lambda m: "ok")
    llm = main.PacedLlm(["gemini/a", "gemini/b", "gemini/c"])

    async def run():
        for _ in range(4):
            await llm._call_litellm("q")

    asyncio.run(run())
    assert calls == ["gemini/a", "gemini/b", "gemini/c", "gemini/a"]


def test_each_call_carries_its_own_models_routing(monkeypatch):
    monkeypatch.setenv("SOOTH_NO_DATA_COLLECTION", "1")
    seen = []

    async def fake(self, prompt):
        seen.append((self.litellm_kwargs["model"], self.litellm_kwargs.get("extra_body")))
        return "ok"

    monkeypatch.setattr(main.GeneralLlm, "_call_litellm", fake)
    llm = main.PacedLlm(["openrouter/x/paid", "gemini/a"])

    async def run():
        await llm._call_litellm("q")
        await llm._call_litellm("q")

    asyncio.run(run())
    assert seen == [("openrouter/x/paid", {"provider": {"data_collection": "deny"}}),
                    ("gemini/a", None)]


def test_spaces_calls_within_a_pacing_group(monkeypatch):
    monkeypatch.setenv("SOOTH_OPENROUTER_GAP", "0.2")
    calls = fake_backend(monkeypatch, lambda m: "ok")
    llm = main.PacedLlm(["openrouter/x/one:free", "openrouter/x/two:free"])

    async def run():
        start = time.monotonic()
        await asyncio.gather(*(llm._call_litellm("q") for _ in range(3)))
        return time.monotonic() - start

    elapsed = asyncio.run(run())
    assert len(calls) == 3
    assert elapsed >= 0.38  # three calls share one group, 0.2 s apart


def test_pacing_groups_and_default_gaps(monkeypatch):
    for var in GAP_VARS:
        monkeypatch.delenv(var, raising=False)
    assert main.pace_for("openrouter/nvidia/nemotron:free") == ("openrouter-free", 3.5)
    assert main.pace_for("gemini/gemini-3.8-flash") == ("gemini/gemini-3.8-flash", 13.0)
    assert main.pace_for("gemini/gemini-3.5-flash-lite") == ("gemini/gemini-3.5-flash-lite", 7.0)


# --- daily caps ---


def test_daily_cap_switches_to_the_next_model(monkeypatch):
    def behavior(model):
        if model == "gemini/a":
            raise RuntimeError('RateLimitError {"quotaId": "GenerateRequestsPerDayPerProjectPerModel-FreeTier"}')
        return f"answer from {model}"

    calls = fake_backend(monkeypatch, behavior)
    llm = main.PacedLlm(["gemini/a", "gemini/b"])
    first = asyncio.run(llm._call_litellm("q1"))
    second = asyncio.run(llm._call_litellm("q2"))
    assert first == second == "answer from gemini/b"
    assert calls == ["gemini/a", "gemini/b", "gemini/b"]
    assert "gemini/a" in main.PacedLlm._spent_today


def test_openrouter_cap_retires_every_free_model_at_once(monkeypatch):
    def behavior(model):
        if model.endswith(":free"):
            raise RuntimeError("Rate limit exceeded: free-models-per-day")
        return "gemini answer"

    calls = fake_backend(monkeypatch, behavior)
    llm = main.PacedLlm(["openrouter/x/one:free", "openrouter/x/two:free", "gemini/a"])
    assert asyncio.run(llm._call_litellm("q")) == "gemini answer"
    assert calls == ["openrouter/x/one:free", "gemini/a"]


def test_all_models_spent_raises_a_quota_error(monkeypatch):
    fake_backend(monkeypatch, lambda m: "ok")
    main.PacedLlm._spent_today.add("gemini/a")
    llm = main.PacedLlm(["gemini/a"])
    with pytest.raises(main.DailyQuotaSpent) as caught:
        asyncio.run(llm._call_litellm("q"))
    assert main.is_daily_quota_error(caught.value)


class Unavailable(Exception):
    def __init__(self, status_code):
        super().__init__(f"HTTP {status_code}")
        self.status_code = status_code


@pytest.mark.parametrize("status", [404, 429, 503])
def test_forecasts_at_once_all_get_past_an_unavailable_model(monkeypatch, status):
    def behavior(model):
        if model == "gemini/b":
            raise Unavailable(status)
        return "ok"

    calls = fake_backend(monkeypatch, behavior)
    llm = main.PacedLlm(["gemini/a", "gemini/b", "gemini/c"])

    async def run():
        return await asyncio.gather(*(llm._call_litellm("q") for _ in range(6)))

    assert asyncio.run(run()) == ["ok"] * 6
    assert calls.count("gemini/b") <= 6
    assert not main.PacedLlm._spent_today


def test_a_call_tries_each_model_once_then_raises_the_real_error(monkeypatch):
    def behavior(model):
        if model == "gemini/c":
            raise RuntimeError("GenerateRequestsPerDayPerProjectPerModel-FreeTier")
        raise Unavailable(503)

    calls = fake_backend(monkeypatch, behavior)
    with pytest.raises(Unavailable):
        asyncio.run(main.PacedLlm(["gemini/a", "gemini/b", "gemini/c"])._call_litellm("q"))
    assert sorted(calls) == ["gemini/a", "gemini/b", "gemini/c"]


def test_other_errors_are_not_swallowed(monkeypatch):
    def behavior(model):
        raise ValueError("bad request")

    fake_backend(monkeypatch, behavior)
    llm = main.PacedLlm(["gemini/a", "gemini/b"])
    with pytest.raises(ValueError):
        asyncio.run(llm._call_litellm("q"))
    assert not main.PacedLlm._spent_today


def test_per_minute_limits_are_not_daily_caps():
    assert main.is_daily_quota_error(RuntimeError("GenerateRequestsPerDayPerProjectPerModel-FreeTier"))
    assert main.is_daily_quota_error(RuntimeError("Rate limit exceeded: free-models-per-day"))
    assert not main.is_daily_quota_error(RuntimeError("GenerateRequestsPerMinutePerProjectPerModel-FreeTier"))


def test_only_quota_errors():
    quota = RuntimeError("wrapped: ... PerDay ...")
    other = ValueError("bad parse")
    assert main.only_quota_errors(["report", quota])
    assert not main.only_quota_errors(["report", quota, other])
    assert not main.only_quota_errors(["report"])


# --- model selection ---


def test_model_lists_follow_the_keys(monkeypatch):
    openrouter, gemini = ["openrouter/a:free"], ["gemini/b"]
    monkeypatch.delenv("SOOTH_FORECAST_MODELS", raising=False)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.setenv("GEMINI_API_KEY", "x")
    assert main._model_list("SOOTH_FORECAST_MODELS", openrouter, gemini) == ["gemini/b"]
    monkeypatch.setenv("OPENROUTER_API_KEY", "y")
    assert main._model_list("SOOTH_FORECAST_MODELS", openrouter, gemini) == ["openrouter/a:free", "gemini/b"]
    monkeypatch.setenv("SOOTH_FORECAST_MODELS", "custom/one, custom/two")
    assert main._model_list("SOOTH_FORECAST_MODELS", openrouter, gemini) == ["custom/one", "custom/two"]


# --- headline research ---

RSS = b"""<?xml version="1.0"?><rss><channel>
<item><title>Older headline - Wire</title><pubDate>Mon, 23 Nov 2026 10:00:00 GMT</pubDate><source url="https://wire.example">Wire</source></item>
<item><title>Newer headline - Daily</title><pubDate>Thu, 26 Nov 2026 18:30:00 GMT</pubDate><source url="https://daily.example">Daily</source></item>
<item><title>Undated headline</title><source url="https://x.example">X</source></item>
</channel></rss>"""


def test_headlines_newest_first(monkeypatch):
    monkeypatch.setattr(main.requests, "get", lambda *a, **k: types.SimpleNamespace(content=RSS))
    assert main._headlines("anything") == [
        "2026-11-26 | Daily | Newer headline - Daily",
        "2026-11-23 | Wire | Older headline - Wire",
        "? | X | Undated headline",
    ]


def test_headlines_survive_a_network_error(monkeypatch):
    def offline(*a, **k):
        raise main.requests.ConnectionError("offline")

    monkeypatch.setattr(main.requests, "get", offline)
    assert main._headlines("anything") == []


class QueryWriter:
    def __init__(self, reply=None, error=None):
        self.reply, self.error = reply, error

    async def invoke(self, prompt):
        if self.error:
            raise self.error
        return self.reply


QUESTION = types.SimpleNamespace(question_text="Will unemployment reach 4.5%?", resolution_criteria="BLS release")


def test_news_research_searches_each_query(monkeypatch):
    monkeypatch.setattr(main, "_headlines", lambda q, limit=8: [f"2026-11-26 | Src | about {q}"])
    text = asyncio.run(main.news_research(QUESTION, QueryWriter("unemployment rate\n- BLS jobs report\n")))
    assert "Search: unemployment rate" in text
    assert "about BLS jobs report" in text


def test_news_research_falls_back_to_the_question(monkeypatch):
    monkeypatch.setattr(main, "_headlines", lambda q, limit=8: [])
    text = asyncio.run(main.news_research(QUESTION, QueryWriter(error=RuntimeError("model down"))))
    assert "Search: Will unemployment reach 4.5%?" in text
    assert "(no results)" in text


@pytest.mark.parametrize(
    ("env", "expected"),
    [
        ({}, "news-search"),
        ({"ASKNEWS_API_KEY": "k"}, "asknews/news-summaries"),
        ({"ASKNEWS_CLIENT_ID": "i", "ASKNEWS_SECRET": "s"}, "asknews/news-summaries"),
        ({"ASKNEWS_CLIENT_ID": "i"}, "news-search"),
    ],
)
def test_research_switches_to_asknews_with_either_kind_of_key(monkeypatch, env, expected):
    for name in ("ASKNEWS_API_KEY", "ASKNEWS_CLIENT_ID", "ASKNEWS_SECRET", "SOOTH_RESEARCHER"):
        monkeypatch.delenv(name, raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    assert main.build_llms()["researcher"] == expected


def test_asknews_failure_falls_back_to_headlines_for_the_rest_of_the_run(monkeypatch):
    calls = []

    class QuotaSpent:
        async def call_preconfigured_version(self, preset, prompt):
            calls.append(preset)
            raise RuntimeError("monthly call limit reached")

    async def headlines(question, query_llm):
        return "headlines"

    monkeypatch.setattr(main, "_asknews_down", False)
    monkeypatch.setattr(main, "AskNewsSearcher", QuotaSpent)
    monkeypatch.setattr(main, "news_research", headlines)
    for _ in range(2):
        text = asyncio.run(main.asknews_or_headlines("asknews/news-summaries", "p", QUESTION, None))
        assert text == "headlines"
    assert calls == ["asknews/news-summaries"]


def test_asknews_research_is_used_while_it_works(monkeypatch):
    class Works:
        async def call_preconfigured_version(self, preset, prompt):
            return "asknews summary"

    monkeypatch.setattr(main, "_asknews_down", False)
    monkeypatch.setattr(main, "AskNewsSearcher", Works)
    text = asyncio.run(main.asknews_or_headlines("asknews/news-summaries", "p", QUESTION, None))
    assert text == "asknews summary"


# --- a second look at forecasts that call the question settled ---

REFUSAL = ValueError("<<REQUESTED TYPE WAS NOT FOUND IN TEXT>>")


def binary_forecast(monkeypatch, *parses):
    """One yes/no forecast on fakes. Each parse is a probability to read or an error to raise."""
    prompts, rules, replies = [], [], list(parses)

    class Forecaster:
        async def invoke(self, prompt):
            prompts.append(prompt)
            return "Reasoning. Probability: 97%"

    async def parse(text, kind, additional_instructions, **_):
        rules.append(additional_instructions)
        reply = replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return main.BinaryPrediction(prediction_in_decimal=reply)

    monkeypatch.setattr(main, "structure_output", parse)
    bot = main.FallTemplateBot2026(llms={"default": "m", "summarizer": "m", "researcher": "None",
                                         "parser": "m"})
    monkeypatch.setattr(bot, "get_llm", lambda *_: Forecaster())
    question = main.BinaryQuestion(question_text="Will the bill pass?", page_url="u",
                                   resolution_criteria="Signed into law by Dec 31.")

    def run():
        return asyncio.run(bot._run_forecast_on_binary(question, "2026-12-01 | Src | Bill passes"))

    return run, prompts, rules


def test_an_ordinary_forecast_takes_one_look_with_the_plain_prompt(monkeypatch):
    run, prompts, rules = binary_forecast(monkeypatch, 0.4)
    assert run().prediction_value == 0.4
    assert len(prompts) == 1
    assert "this question is still open" not in prompts[0]
    assert "DO NOT return a parsed output" in rules[0]


def test_a_forecast_that_calls_the_question_settled_gets_a_second_look(monkeypatch):
    run, prompts, rules = binary_forecast(monkeypatch, REFUSAL, 0.8)
    assert run().prediction_value == 0.8
    assert len(prompts) == 2
    assert "(e) If any news seems to settle the question" in prompts[1]
    assert "check it against every part of the criteria" in prompts[1]
    assert "Return the final probability it gives" in rules[1]
    assert "DO NOT return a parsed output" not in rules[1]


@pytest.mark.parametrize("reply, declined", [
    ("<<REQUESTED TYPE WAS NOT FOUND IN TEXT>>", True),
    ("The answer is not explicitly given in the text.", True),
    ("<<ANSWER NOT EXPLICITLY GIVEN>>", True),
    ('{"prediction_in_decimal": ', False),
])
def test_only_the_parsers_own_reply_counts_as_declining(reply, declined):
    error = ValueError(f"No JSON found in the text. Response was: ```{reply}```. "
                       "Input was: ```Skip fields that are not explicitly given```")
    assert main.parser_declined(error) is declined


def test_other_parsing_errors_get_no_second_look(monkeypatch):
    run, prompts, _ = binary_forecast(monkeypatch, RuntimeError("model down"), 0.8)
    with pytest.raises(RuntimeError, match="model down"):
        run()
    assert len(prompts) == 1


def test_a_second_refusal_is_an_error_not_a_third_look(monkeypatch):
    run, prompts, _ = binary_forecast(monkeypatch, REFUSAL, REFUSAL)
    with pytest.raises(ValueError, match="NOT FOUND"):
        run()
    assert len(prompts) == 2
