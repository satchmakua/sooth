"""Sooth: a forecasting bot for the Metaculus FutureEval tournaments that runs on free models.

It is the Metaculus template bot plus free-model rotation and pacing (`PacedLlm`), handling
for the free tiers' daily caps, and free news research from Google News headlines. The
README lists the run modes and the settings.
"""

import argparse
import asyncio
import contextvars
import logging
import os
import re
import time
import xml.etree.ElementTree as ET
from datetime import UTC, date, datetime
from email.utils import parsedate_to_datetime
from typing import TYPE_CHECKING, Any, Literal
from urllib.parse import quote_plus

import dotenv
import requests

# Runtime helpers (env validation, banners, dependency-warning suppression).
from bot_helpers import (
    check_environment,
    print_run_summary_banner,
    print_startup_banner,
    silence_noisy_dependencies,
)

silence_noisy_dependencies()

from forecasting_tools import (  # noqa: E402 - after silence_noisy_dependencies(), on purpose
    AskNewsSearcher,
    BinaryPrediction,
    BinaryQuestion,
    ConditionalPrediction,
    ConditionalQuestion,
    DatePercentile,
    DateQuestion,
    ForecastBot,
    GeneralLlm,
    MetaculusClient,
    MetaculusQuestion,
    MultipleChoiceQuestion,
    NumericDistribution,
    NumericQuestion,
    Percentile,
    PredictedOptionList,
    PredictionAffirmed,
    PredictionTypes,
    ReasonedPrediction,
    SmartSearcher,
    clean_indents,
    structure_output,
)

if TYPE_CHECKING:
    from forecasting_tools.ai_models.general_llm import ModelInputType
    from litellm import ModelResponse

dotenv.load_dotenv()
logger = logging.getLogger(__name__)

# Models. The free Gemini tier allows about 5 requests a minute per model, so forecasts
# rotate across several models (each has its own allowance, and the mix makes a small
# ensemble) and every call waits its turn. Override with comma-separated lists in
# SOOTH_FORECAST_MODELS / SOOTH_PARSER_MODELS, and the gaps with SOOTH_*_GAP (seconds).
GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
SEARCH_MODEL = os.getenv("SOOTH_SEARCH_MODEL", "gemini-3.5-flash")

# OpenRouter's free models share one allowance per account: about 20 requests a minute, and
# 1,000 a day once the account has bought $10 of credits. Gemini's free tier allows 20 a day
# and 5 a minute per model. With an OpenRouter key the bot leads with OpenRouter's strongest
# free models and keeps Gemini as spare capacity; without one it runs on Gemini alone.
OPENROUTER_FORECASTERS = [
    "openrouter/nvidia/nemotron-3-ultra-550b-a55b:free",
    "openrouter/google/gemma-4-31b-it:free",
    "openrouter/nvidia/nemotron-3.5-super-vl:free",
]
OPENROUTER_PARSERS = [
    "openrouter/google/gemma-4-26b-a4b-it:free",
    "openrouter/nvidia/nemotron-3.5-lightning:free",
]
GEMINI_FORECASTERS = ["gemini/gemini-3.8-flash", "gemini/gemini-3.6-flash", "gemini/gemini-3.7-flash"]
GEMINI_PARSERS = ["gemini/gemini-3.5-flash-lite", "gemini/gemini-3.1-flash-lite"]


def _model_list(env_name: str, openrouter: list[str], gemini: list[str]) -> list[str]:
    override = [m.strip() for m in os.getenv(env_name, "").split(",") if m.strip()]
    if override:
        return override
    models = []
    if os.getenv("OPENROUTER_API_KEY"):
        models += openrouter
    if os.getenv("GEMINI_API_KEY"):
        models += gemini
    return models or gemini


FORECAST_MODELS = _model_list("SOOTH_FORECAST_MODELS", OPENROUTER_FORECASTERS, GEMINI_FORECASTERS)
PARSER_MODELS = _model_list("SOOTH_PARSER_MODELS", OPENROUTER_PARSERS, GEMINI_PARSERS)
FORECASTS_PER_QUESTION = int(os.getenv("SOOTH_FORECASTS_PER_QUESTION", "3"))
FORECAST_MODEL = FORECAST_MODELS[0]
PARSER_MODEL = PARSER_MODELS[0]


def pace_for(model: str) -> tuple[str, float]:
    """The pacing group a model's calls share, and the seconds to leave between them.

    Free OpenRouter models share one account-wide group; each Gemini model is its own group.

    Args:
        model: The model id.

    Returns:
        The group and the gap in seconds; the gaps come from the `SOOTH_*_GAP` settings.
    """
    if model.startswith("openrouter/") and model.endswith(":free"):
        return "openrouter-free", float(os.getenv("SOOTH_OPENROUTER_GAP", "3.5"))
    if model.startswith("gemini/") and "lite" in model:
        return model, float(os.getenv("SOOTH_PARSER_GAP", "7"))
    if model.startswith("gemini/"):
        return model, float(os.getenv("SOOTH_FORECAST_GAP", "13"))
    return model, 0.5


def openrouter_routing(model: str) -> dict[str, Any] | None:
    """The OpenRouter routing a call to the model needs, or None for the default routing.

    With SOOTH_NO_DATA_COLLECTION=1, every OpenRouter call goes only to providers that
    neither store prompts nor train on them. The backtest sets it: the benchmark questions
    may only go to model providers that don't train on them.

    Args:
        model: The model id.

    Returns:
        The `extra_body` for the call, or None.
    """
    if os.getenv("SOOTH_NO_DATA_COLLECTION") == "1" and model.startswith("openrouter/"):
        return {"provider": {"data_collection": "deny"}}
    return None


def asknews_ready() -> bool:
    """Whether AskNews credentials are set, in either form AskNews issues.

    New accounts get one API key (`ASKNEWS_API_KEY`); older ones have an OAuth client id and
    secret (`ASKNEWS_CLIENT_ID` and `ASKNEWS_SECRET`). forecasting-tools accepts both.

    Returns:
        True when the API key, or both halves of the OAuth pair, are set.
    """
    oauth = bool(os.getenv("ASKNEWS_CLIENT_ID") and os.getenv("ASKNEWS_SECRET"))
    return oauth or bool(os.getenv("ASKNEWS_API_KEY"))


def build_llms() -> dict[str, Any]:
    """The bot's models: paced forecasters, paced parsers, and free headline research.

    AskNews (free for registered tournament bots) replaces the headlines once its keys exist.

    Returns:
        The models by role: default, summarizer, researcher and parser.
    """
    researcher = os.getenv("SOOTH_RESEARCHER") or (
        "asknews/news-summaries" if asknews_ready() else "news-search")
    return {
        "default": PacedLlm(FORECAST_MODELS, timeout=240, allowed_tries=4),
        "summarizer": PacedLlm(PARSER_MODELS, timeout=120, allowed_tries=4),
        "researcher": researcher,
        "parser": PacedLlm(PARSER_MODELS, timeout=120, allowed_tries=4),
    }


class PacedLlm(GeneralLlm):
    """A GeneralLlm that rotates through several models and spaces out calls.

    Calls are spaced per pacing group (see pace_for), and the spacing is shared by every
    instance, so the forecaster, the parser, and the summarizer together stay inside each
    provider's free allowance. A model whose daily allowance runs out is skipped for the
    rest of the run, and the rotation moves on to the next one. A call whose model is
    unavailable moves on to one it hasn't tried yet, so one dead model costs no forecast.

    Args:
        models: The models to rotate through, in order.
        **kwargs: Passed on to GeneralLlm: the timeout, the allowed tries and the rest.
    """

    _locks: dict[tuple[int, str], asyncio.Lock] = {}
    _last_call: dict[str, float] = {}
    _spent_today: set[str] = set()  # pacing groups out of daily requests during this run

    def __init__(self, models: list[str], **kwargs: Any) -> None:
        super().__init__(model=models[0], **kwargs)
        self._models = list(models)
        self._turn = 0

    async def _call_litellm(self, prompt: "ModelInputType") -> "ModelResponse":
        tried = 0
        unavailable: dict[str, Exception] = {}  # models that failed this call, and how
        while True:
            live = [m for m in self._models
                    if pace_for(m)[0] not in PacedLlm._spent_today and m not in unavailable]
            if not live and unavailable:
                raise list(unavailable.values())[-1]
            if not live:
                raise DailyQuotaSpent(f"every model in {self._models} is out of daily requests")
            model = live[self._turn % len(live)]
            self._turn += 1
            group, gap = pace_for(model)
            lock = PacedLlm._locks.setdefault((id(asyncio.get_running_loop()), group), asyncio.Lock())
            async with lock:
                wait = PacedLlm._last_call.get(group, 0.0) + gap - time.monotonic()
                if wait > 0:
                    await asyncio.sleep(wait)
                PacedLlm._last_call[group] = time.monotonic()
            self.litellm_kwargs["model"] = model
            routing = openrouter_routing(model)
            if routing is None:
                self.litellm_kwargs.pop("extra_body", None)
            else:
                self.litellm_kwargs["extra_body"] = routing
            try:
                return await super()._call_litellm(prompt)
            except Exception as exc:
                tried += 1
                if is_daily_quota_error(exc) and tried <= len(self._models):
                    logger.warning(f"{model} is out of daily requests; switching models")
                    PacedLlm._spent_today.add(group)
                    continue
                if is_unavailable_error(exc):
                    logger.warning(f"{model} is unavailable ({type(exc).__name__}); trying another")
                    unavailable[model] = exc
                    continue
                raise


class DailyQuotaSpent(RuntimeError):
    """Every model the bot can use has hit its daily request cap."""


def is_daily_quota_error(exc: BaseException) -> bool:
    """Whether an error means a model's daily request allowance is spent.

    Args:
        exc: The error.

    Returns:
        Whether it is a DailyQuotaSpent, or a provider error naming a per-day limit.
    """
    text = str(exc)
    return (isinstance(exc, DailyQuotaSpent) or "PerDay" in text or "per day" in text.lower()
            or "free-models-per-day" in text)


def is_unavailable_error(exc: BaseException) -> bool:
    """Whether an error means a model can't answer right now, though another one might.

    Args:
        exc: The error.

    Returns:
        Whether its HTTP status says the model is gone, rate-limited or failing.
    """
    return getattr(exc, "status_code", None) in {404, 429, 500, 502, 503, 504}


def only_quota_errors(reports: list[Any]) -> bool:
    """True when a run had failures and every one came from running out of daily requests.

    Such a run isn't broken; the next run after the reset picks the questions back up.

    Args:
        reports: The run's results: forecast reports, and the errors of questions that failed.

    Returns:
        Whether there was a failure, and every failure was a daily-cap one.
    """
    errors = [r for r in reports if isinstance(r, BaseException)]
    return bool(errors) and all(is_daily_quota_error(e) or "PerDay" in repr(e)
                                or "free-models-per-day" in repr(e) for e in errors)


def _gemini_search_sync(prompt: str) -> str:
    key = os.getenv("GEMINI_API_KEY")
    if not key:
        logger.warning("GEMINI_API_KEY is not set; skipping search research")
        return ""
    body: dict[str, Any] = {
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "tools": [{"google_search": {}}],
        "generationConfig": {"maxOutputTokens": 6000},
    }
    for attempt in range(4):
        try:
            resp = requests.post(GEMINI_URL.format(model=SEARCH_MODEL), headers={"x-goog-api-key": key},
                                 json=body, timeout=180)
        except requests.RequestException as exc:
            logger.warning(f"search request failed ({exc}); retrying")
            time.sleep(5 * (attempt + 1))
            continue
        if resp.status_code in (429, 500, 502, 503, 504):
            logger.warning(f"search got HTTP {resp.status_code}; retrying")
            time.sleep(10 * (attempt + 1))
            continue
        if resp.status_code != 200:
            logger.warning(f"search failed: HTTP {resp.status_code} {resp.text[:300]}")
            return ""
        candidates = resp.json().get("candidates") or []
        if not candidates:
            return ""
        cand = candidates[0]
        text = "".join(p.get("text", "") for p in cand.get("content", {}).get("parts", []) if not p.get("thought"))
        chunks = (cand.get("groundingMetadata") or {}).get("groundingChunks") or []
        sources = []
        for c in chunks:
            web = c.get("web") or {}
            if web.get("uri") and web.get("title"):
                sources.append(f"- {web['title']}: {web['uri']}")
        if sources:
            text += "\n\nSources searched:\n" + "\n".join(sources[:12])
        return text
    return ""


async def gemini_search_research(prompt: str) -> str:
    """Research a question with Gemini plus live Google Search results (needs a paid Gemini tier).

    Args:
        prompt: The research prompt.

    Returns:
        The research and the sources searched; empty if no key is set or the search fails.
    """
    today = datetime.now(UTC).strftime("%Y-%m-%d")
    full = (f"Today is {today}. Search the web for the most recent, relevant information, "
            f"then write the rundown.\n\n{prompt}")
    return await asyncio.to_thread(_gemini_search_sync, full)


NEWS_RSS = "https://news.google.com/rss/search?q={q}&hl=en-US&gl=US&ceid=US:en"

# A backtest forecasts a resolved question as if it were an earlier day. While AS_OF holds
# that date, news research returns only headlines published before it, and the prompts'
# "today" is that date. Unset (the live bot), both use the real date.
AS_OF: contextvars.ContextVar[date | None] = contextvars.ContextVar("AS_OF", default=None)


def forecast_date() -> str:
    """The date the prompts call today: the real one, or a backtest's as-of date.

    Returns:
        The date, as YYYY-MM-DD.
    """
    as_of = AS_OF.get()
    return as_of.isoformat() if as_of else datetime.now().strftime("%Y-%m-%d")


def _headlines(query: str, limit: int = 8, before: date | None = None) -> list[str]:
    """Recent Google News headlines for a query, newest first, as 'date | source | title' lines.

    With `before`, the search asks Google News for articles published before that day, and
    any that come back dated on or after it, or with no date, are dropped.

    Args:
        query: The search.
        limit: The most headlines to return.
        before: The day headlines must be published before; None for any day.

    Returns:
        The headlines; empty if the search fails.
    """
    search = f"{query} before:{before.isoformat()}" if before else query
    try:
        resp = requests.get(NEWS_RSS.format(q=quote_plus(search)), timeout=30,
                            headers={"user-agent": "Mozilla/5.0 (compatible; sooth-forecaster)"})
        root = ET.fromstring(resp.content)
    except (requests.RequestException, ET.ParseError) as exc:
        logger.warning(f"news search failed for {query!r}: {exc}")
        return []
    rows = []
    for item in root.iter("item"):
        title = (item.findtext("title") or "").strip()
        when = (item.findtext("pubDate") or "").strip()
        try:
            stamp = parsedate_to_datetime(when)
        except (TypeError, ValueError):
            stamp = None
        if before and (stamp is None or stamp.date() >= before):
            continue
        source = item.find("source")
        src = source.text.strip() if source is not None and source.text else ""
        if title:
            rows.append((stamp, f"{stamp:%Y-%m-%d} | {src} | {title}" if stamp else f"? | {src} | {title}"))
    rows.sort(key=lambda r: r[0] or datetime.min.replace(tzinfo=UTC), reverse=True)
    return [line for _, line in rows[:limit]]


async def news_research(question: MetaculusQuestion, query_llm: GeneralLlm) -> str:
    """Free research: have a small model write search queries, then pull recent headlines for each.

    Args:
        question: The question.
        query_llm: The model that writes the search queries.

    Returns:
        The headlines for each query, as research text.
    """
    ask = clean_indents(
        f"""
        Write 3 short Google News search queries (2 to 6 words each) that would surface the newest
        facts needed to forecast this question. One query per line, no numbering, no quotes.

        Question: {question.question_text}
        Resolution criteria: {question.resolution_criteria}
        """
    )
    try:
        raw = await query_llm.invoke(ask)
        queries = [q.strip(" -•\"'") for q in raw.splitlines() if q.strip()][:3]
    except Exception as exc:  # fall back to the question text itself
        logger.warning(f"query writing failed: {exc}")
        queries = []
    queries = queries or [question.question_text[:120]]
    as_of = AS_OF.get()
    limit: dict[str, Any] = {"before": as_of} if as_of else {}
    results = await asyncio.gather(*(asyncio.to_thread(_headlines, q, **limit) for q in queries))
    if as_of:
        parts = [f"Recent news headlines (published before {as_of.isoformat()}; "
                 "date | source | headline):"]
    else:
        today = datetime.now(UTC).strftime("%Y-%m-%d")
        parts = [f"Recent news headlines (pulled {today}; date | source | headline):"]
    for q, lines in zip(queries, results):
        parts.append(f"\nSearch: {q}\n" + ("\n".join(lines) if lines else "(no results)"))
    return "\n".join(parts)


_asknews_down = False
"""Set when an AskNews call fails, so the rest of the run goes straight to headlines."""


async def asknews_or_headlines(
    preset: str, prompt: str, question: MetaculusQuestion, query_llm: GeneralLlm
) -> str:
    """Research through AskNews, falling back to free headlines when AskNews fails.

    The free AskNews plan allows 1,000 calls a month, and each question costs about six
    (one for the latest news, five for the archive), so a busy month can run out. A failure
    then costs the question its AskNews research, not its forecast, and the rest of the run
    skips AskNews.

    Args:
        preset: The AskNews preset, such as `asknews/news-summaries`.
        prompt: The research prompt.
        question: The question, for the headline fallback.
        query_llm: The model that writes headline search queries.

    Returns:
        AskNews's research, or headlines when AskNews isn't available.
    """
    global _asknews_down
    if not _asknews_down:
        try:
            return await AskNewsSearcher().call_preconfigured_version(preset, prompt)
        except Exception as exc:
            _asknews_down = True
            logger.warning(f"AskNews failed, using headlines for the rest of the run: {exc}")
    return await news_research(question, query_llm)


SETTLED_STEP = (
    "(e) If any news seems to settle the question: which parts of the resolution criteria it "
    "shows are met, and which it doesn't."
)
"""The second look's extra step before the answer."""

HEADLINE_CAUTION = (
    "You also remember that this question is still open. A headline saying that something has "
    "happened can be early, mistaken, about a different event, or short of what the resolution "
    "criteria ask for. So you check it against every part of the criteria (who, what, how much, "
    "by when, according to which source) and leave real probability for each part it doesn't "
    "confirm. You never treat the question as already resolved."
)
"""Said in the second look, because models took a headline as settling an open question."""

SETTLED_FORECAST_PARSING = (
    "- The question is still open, so the text is a forecast even where it calls the outcome "
    "known, settled or nearly certain. Return the final probability it gives. Only if it gives "
    "no final probability, indicate that the answer is not explicitly given in the text."
)
"""Tells the second look's parser to keep near-certain forecasts, which the guard drops."""

_ECHOED_PROMPT = re.compile(r"Input was: ```.*?```", re.DOTALL)
_DECLINED = re.compile(r"NOT FOUND IN TEXT|not explicitly given", re.IGNORECASE)


def parser_declined(exc: Exception) -> bool:
    """Whether a parsing error means the parser declined the forecast, as the guard asks.

    Args:
        exc: The error. Its text quotes the parser's reply, then the start of the prompt.

    Returns:
        True when a reply says that no answer was found or given.
    """
    return _DECLINED.search(_ECHOED_PROMPT.sub("", str(exc))) is not None


class FallTemplateBot2026(ForecastBot):
    """
    This is the template bot for the Fall 2026 FutureEval Bot Tournament.
    This is a copy of what is used by Metaculus to run the Metac Bots in our benchmark, provided as a template for new bot makers.
    This template is given as-is, and is use-at-your-own-risk.
    We have covered most test cases in forecasting-tools it may be worth double checking key components locally.
    So far our track record has been 1 mentionable bug per season (affecting forecasts for 1-2% of total questions)

    This bot is identical to SummerTemplateBot2026.

    The main entry point of this bot is `bot.forecast_on_tournament(tournament_id)` in the parent class.
    See the script at the bottom of the file for more details on how to run the bot.
    Ignoring the finer details, the general flow is:
    - Load questions from Metaculus
    - For each question
        - Execute run_research a number of times equal to research_reports_per_question
        - Execute respective run_forecast function `predictions_per_research_report * research_reports_per_question` times
        - Aggregate the predictions
        - Submit prediction (if publish_reports_to_metaculus is True)
    - Return a list of ForecastReport objects

    Alternatively, you can use the MetaculusClient to make a custom filter of questions to forecast on
    and forecast them with `bot.forecast_questions(questions)`

    Only the research and forecast functions need to be implemented in ForecastBot subclasses,
    though you may want to override other ForecastBot functions.
    In this example, you can change the prompts to be whatever you want since,
    structure_output uses an LLM to intelligently reformat the output into the needed structure.

    By default (i.e. 'tournament' mode), when you run this script, it will forecast on any open questions in the
    primary bot tournament and MiniBench. If you want to forecast on only one or the other, you can remove one
    of them from the 'tournament' mode code at the bottom of the file.

    You can experiment with what models work best with your bot by using the `llms` parameter when initializing the bot.
    You can initialize the bot with any number of models. For example,
    ```python
    my_bot = MyBot(
        ...
        llms={  # choose your model names or GeneralLlm llms here, otherwise defaults will be chosen for you
            "default": GeneralLlm(
                model="openrouter/openai/gpt-4o", # "anthropic/claude-sonnet-4-20250514", etc (see docs for litellm)
                temperature=0.3,
                timeout=40,
                allowed_tries=2,
            ),
            "summarizer": "openai/gpt-4o-mini",
            "researcher": "asknews/news-summaries",
            "parser": "openai/gpt-4o-mini",
        },
    )
    ```

    Then you can access the model in custom functions like this:
    ```python
    research_strategy = self.get_llm("researcher", "model_name")
    if research_strategy == "asknews/news-summaries":
        ...
    # OR
    summarizer = await self.get_llm("summarizer", "llm").invoke(prompt)
    # OR
    reasoning = await self.get_llm("default", "llm").invoke(prompt)
    ```

    If you end up having trouble with rate limits and want to try a more sophisticated rate limiter try:
    ```python
    from forecasting_tools import RefreshingBucketRateLimiter
    rate_limiter = RefreshingBucketRateLimiter(
        capacity=2,
        refresh_rate=1,
    ) # Allows 1 request per second on average with a burst of 2 requests initially. Set this as a class variable
    await self.rate_limiter.wait_till_able_to_acquire_resources(1) # 1 because it's consuming 1 request (use more if you are adding a token limit)
    ```
    Additionally OpenRouter has large rate limits immediately on account creation
    """  # noqa: D205, D212, D415 - the template's own docstring, kept as upstream wrote it

    _max_concurrent_questions = (
        1  # Set this to whatever works for your search-provider/ai-model rate limits
    )
    _concurrency_limiter = asyncio.Semaphore(_max_concurrent_questions)
    # One parsing pass per forecast instead of two, to stretch the free daily request caps.
    _structure_output_validation_samples = 1

    ##################################### RESEARCH #####################################

    async def run_research(self, question: MetaculusQuestion) -> str:
        """Research a question with the configured researcher.

        That is a model, AskNews, a smart searcher, Gemini search, or the free news headlines.

        Args:
            question: The question.

        Returns:
            The research; empty when research is off.
        """
        async with self._concurrency_limiter:
            research = ""
            researcher = self.get_llm("researcher")

            prompt = self._get_research_prompt(question, researcher)

            if isinstance(researcher, GeneralLlm):
                research = await researcher.invoke(prompt)
            elif (
                researcher == "asknews/news-summaries"
                or researcher == "asknews/deep-research/low-depth"
                or researcher == "asknews/deep-research/medium-depth"
                or researcher == "asknews/deep-research/high-depth"
            ):
                research = await asknews_or_headlines(
                    researcher, prompt, question, self.get_llm("summarizer", "llm")
                )
            elif researcher.startswith("smart-searcher"):
                model_name = researcher.removeprefix("smart-searcher/")
                searcher = SmartSearcher(
                    model=model_name,
                    temperature=0,
                    num_searches_to_run=2,
                    num_sites_per_search=10,
                    use_advanced_filters=False,
                )
                research = await searcher.invoke(prompt)
            elif researcher == "gemini-search":
                research = await gemini_search_research(prompt)
            elif researcher == "news-search":
                research = await news_research(question, self.get_llm("summarizer", "llm"))
            elif not researcher or researcher == "None" or researcher == "no_research":
                research = ""
            else:
                research = await self.get_llm("researcher", "llm").invoke(prompt)
            logger.info(f"Found Research for URL {question.page_url}:\n{research}")
            return research

    @staticmethod
    def _get_research_prompt(
        question: MetaculusQuestion, researcher: str | GeneralLlm
    ) -> str:
        if GeneralLlm.to_model_name(researcher) == "asknews/news-summaries":
            return question.question_text

        prompt = clean_indents(
            f"""
            You are an assistant to a superforecaster.
            The superforecaster will give you a question they intend to forecast on.
            To be a great assistant, you generate a concise but detailed rundown of the most relevant news, including if the question would resolve Yes or No based on current information.
            You do not produce forecasts yourself.

            Question:
            {question.question_text}

            This question's outcome will be determined by the specific criteria below:
            {question.resolution_criteria}

            {question.fine_print}
            """
        )
        return prompt

    ##################################### BINARY QUESTIONS #####################################

    async def _run_forecast_on_binary(
        self, question: BinaryQuestion, research: str
    ) -> ReasonedPrediction[float]:
        """Forecast a yes/no question, with a second look when the first calls it settled.

        The template's parser declines a forecast whose reasoning treats the question as
        already decided. That forecast is then made again, with a prompt that checks the news
        against each part of the resolution criteria, and its final probability is kept.

        Args:
            question: The question.
            research: The research text.

        Returns:
            The probability and the reasoning behind it.

        Raises:
            Exception: Whatever else goes wrong in the first look, unchanged.
        """
        try:
            return await self._binary_prompt_to_forecast(
                question, self._binary_prompt(question, research))
        except Exception as exc:
            if not parser_declined(exc):
                raise
            logger.info(f"Second look for URL {question.page_url}: the first called it settled")
        return await self._binary_prompt_to_forecast(
            question, self._binary_prompt(question, research, second_look=True),
            keep_settled=True)

    def _binary_prompt(
        self, question: BinaryQuestion, research: str, second_look: bool = False
    ) -> str:
        """The yes/no prompt.

        Args:
            question: The question.
            research: The research text.
            second_look: Whether to add the check of the news against the criteria.

        Returns:
            The prompt.
        """
        indent = "\n            "
        settled_step = indent + SETTLED_STEP if second_look else ""
        caution = indent + HEADLINE_CAUTION if second_look else ""
        return clean_indents(
            f"""
            You are a professional forecaster interviewing for a job.

            Your interview question is:
            {question.question_text}

            Question background:
            {question.background_info}


            This question's outcome will be determined by the specific criteria below. These criteria have not yet been satisfied:
            {question.resolution_criteria}

            {question.fine_print}


            Your research assistant says:
            {research}

            Today is {forecast_date()}.

            Before answering you write:
            (a) The time left until the outcome to the question is known.
            (b) The status quo outcome if nothing changed.
            (c) A brief description of a scenario that results in a No outcome.
            (d) A brief description of a scenario that results in a Yes outcome.{settled_step}

            You write your rationale remembering that good forecasters put extra weight on the status quo outcome since the world changes slowly most of the time.{caution}
            {self._get_conditional_disclaimer_if_necessary(question)}

            The last thing you write is your final answer as: "Probability: ZZ%", 0-100
            """
        )

    async def _binary_prompt_to_forecast(
        self,
        question: BinaryQuestion,
        prompt: str,
        keep_settled: bool = False,
    ) -> ReasonedPrediction[float]:
        """Ask the forecaster, then read its final probability.

        Args:
            question: The question.
            prompt: The forecaster's prompt.
            keep_settled: Whether to keep a forecast that calls the question settled; if not,
                the parser declines it and this raises.

        Returns:
            The probability, held between 1% and 99%, and the reasoning.
        """
        reasoning = await self.get_llm("default", "llm").invoke(prompt)
        logger.info(f"Reasoning for URL {question.page_url}: {reasoning}")
        parsing_instructions = clean_indents(
            f"""
            The text given to you is trying to give a probability forecast for a binary question.
            {SETTLED_FORECAST_PARSING if keep_settled else self._create_resolved_question_parsing_message()}
            """
        )
        binary_prediction: BinaryPrediction = await structure_output(
            reasoning,
            BinaryPrediction,
            model=self.get_llm("parser", "llm"),
            num_validation_samples=self._structure_output_validation_samples,
            additional_instructions=parsing_instructions,
        )
        decimal_pred = max(0.01, min(0.99, binary_prediction.prediction_in_decimal))

        logger.info(
            f"Forecasted URL {question.page_url} with prediction: {decimal_pred}."
        )
        return ReasonedPrediction(prediction_value=decimal_pred, reasoning=reasoning)

    ##################################### MULTIPLE CHOICE QUESTIONS #####################################

    async def _run_forecast_on_multiple_choice(
        self, question: MultipleChoiceQuestion, research: str
    ) -> ReasonedPrediction[PredictedOptionList]:
        prompt = clean_indents(
            f"""
            You are a professional forecaster interviewing for a job.

            Your interview question is:
            {question.question_text}

            The options are: {question.options}


            Background:
            {question.background_info}

            {question.resolution_criteria}

            {question.fine_print}


            Your research assistant says:
            {research}

            Today is {forecast_date()}.

            Before answering you write:
            (a) The time left until the outcome to the question is known.
            (b) The status quo outcome if nothing changed.
            (c) A description of a scenario that results in an unexpected outcome.

            {self._get_conditional_disclaimer_if_necessary(question)}
            You write your rationale remembering that (1) good forecasters put extra weight on the status quo outcome since the world changes slowly most of the time, and (2) good forecasters leave some moderate probability on most options to account for unexpected outcomes.

            The last thing you write is your final probabilities for the N options in this order {question.options} as:
            Option_A: Probability_A
            Option_B: Probability_B
            ...
            Option_N: Probability_N
            """
        )
        return await self._multiple_choice_prompt_to_forecast(question, prompt)

    async def _multiple_choice_prompt_to_forecast(
        self,
        question: MultipleChoiceQuestion,
        prompt: str,
    ) -> ReasonedPrediction[PredictedOptionList]:
        parsing_instructions = clean_indents(
            f"""
            Make sure that all option names are one of the following:
            {question.options}

            The text you are parsing may prepend these options with some variation of "Option" which you should remove if not part of the option names I just gave you.
            Additionally, you may sometimes need to parse a 0% probability. Please do not skip options with 0% but rather make it an entry in your final list with 0% probability.
            {self._create_resolved_question_parsing_message()}
            """
        )
        reasoning = await self.get_llm("default", "llm").invoke(prompt)
        logger.info(f"Reasoning for URL {question.page_url}: {reasoning}")
        predicted_option_list: PredictedOptionList = await structure_output(
            text_to_structure=reasoning,
            output_type=PredictedOptionList,
            model=self.get_llm("parser", "llm"),
            num_validation_samples=self._structure_output_validation_samples,
            additional_instructions=parsing_instructions,
        )

        logger.info(
            f"Forecasted URL {question.page_url} with prediction: {predicted_option_list}."
        )
        return ReasonedPrediction(
            prediction_value=predicted_option_list, reasoning=reasoning
        )

    ##################################### NUMERIC QUESTIONS #####################################

    async def _run_forecast_on_numeric(
        self, question: NumericQuestion, research: str
    ) -> ReasonedPrediction[NumericDistribution]:
        upper_bound_message, lower_bound_message = (
            self._create_upper_and_lower_bound_messages(question)
        )
        prompt = clean_indents(
            f"""
            You are a professional forecaster interviewing for a job.

            Your interview question is:
            {question.question_text}

            Background:
            {question.background_info}

            {question.resolution_criteria}

            {question.fine_print}

            Units for answer: {question.unit_of_measure if question.unit_of_measure else "Not stated (please infer this)"}

            Your research assistant says:
            {research}

            Today is {forecast_date()}.

            {lower_bound_message}
            {upper_bound_message}

            Formatting Instructions:
            - Please notice the units requested and give your answer in these units (e.g. whether you represent a number as 1,000,000 or 1 million).
            - Never use scientific notation.
            - Always start with a smaller number (more negative if negative) and then increase from there. The value for percentile 10 should always be less than the value for percentile 20, and so on.

            Before answering you write:
            (a) The time left until the outcome to the question is known.
            (b) The outcome if nothing changed.
            (c) The outcome if the current trend continued.
            (d) The expectations of experts and markets.
            (e) A brief description of an unexpected scenario that results in a low outcome.
            (f) A brief description of an unexpected scenario that results in a high outcome.

            {self._get_conditional_disclaimer_if_necessary(question)}
            You remind yourself that good forecasters are humble and set wide 90/10 confidence intervals to account for unknown unknowns.

            The last thing you write is your final answer as:
            "
            Percentile 10: XX (lowest number value)
            Percentile 20: XX
            Percentile 40: XX
            Percentile 60: XX
            Percentile 80: XX
            Percentile 90: XX (highest number value)
            "
            """
        )
        return await self._numeric_prompt_to_forecast(question, prompt)

    async def _numeric_prompt_to_forecast(
        self,
        question: NumericQuestion,
        prompt: str,
    ) -> ReasonedPrediction[NumericDistribution]:
        reasoning = await self.get_llm("default", "llm").invoke(prompt)
        logger.info(f"Reasoning for URL {question.page_url}: {reasoning}")
        parsing_instructions = clean_indents(
            f"""
            The text given to you is trying to give a forecast distribution for a numeric question.
            - This text is trying to answer the numeric question: "{question.question_text}".
            {self._create_single_distribution_parsing_message(question)}
            {self._create_resolved_question_parsing_message()}
            - When parsing the text, please make sure to give the values (the ones assigned to percentiles) in terms of the correct units.
            - The units for the forecast are: {question.unit_of_measure}
            - Your work will be shown publicly with these units stated verbatim after the numbers your parse.
            - As an example, someone else guessed that the answer will be between {question.lower_bound} {question.unit_of_measure} and {question.upper_bound} {question.unit_of_measure}, so the numbers parsed from an answer like this would be verbatim "{question.lower_bound}" and "{question.upper_bound}".
            - If the answer doesn't give the answer in the correct units, you should parse it in the right units. For instance if the answer gives numbers as $500,000,000 and units are "B $" then you should parse the answer as 0.5 (since $500,000,000 is $0.5 billion).
            - If percentiles are not explicitly given (e.g. only a single value is given) please don't return a parsed output, but rather indicate that the answer is not explicitly given in the text.
            - Turn any values that are in scientific notation into regular numbers.
            """
        )
        percentile_list: list[Percentile] = await structure_output(
            reasoning,
            list[Percentile],
            model=self.get_llm("parser", "llm"),
            additional_instructions=parsing_instructions,
            num_validation_samples=self._structure_output_validation_samples,
        )
        prediction = NumericDistribution.from_question(percentile_list, question)
        logger.info(
            f"Forecasted URL {question.page_url} with prediction: {prediction.declared_percentiles}."
        )
        return ReasonedPrediction(prediction_value=prediction, reasoning=reasoning)

    ##################################### DATE QUESTIONS #####################################

    async def _run_forecast_on_date(
        self, question: DateQuestion, research: str
    ) -> ReasonedPrediction[NumericDistribution]:
        upper_bound_message, lower_bound_message = (
            self._create_upper_and_lower_bound_messages(question)
        )
        prompt = clean_indents(
            f"""
            You are a professional forecaster interviewing for a job.

            Your interview question is:
            {question.question_text}

            Background:
            {question.background_info}

            {question.resolution_criteria}

            {question.fine_print}

            Your research assistant says:
            {research}

            Today is {forecast_date()}.

            {lower_bound_message}
            {upper_bound_message}

            Formatting Instructions:
            - This is a date question, and as such, the answer must be expressed in terms of dates.
            - The dates must be written in the format of YYYY-MM-DD. If hours matter, please append the date with the hour in UTC and military time: YYYY-MM-DDTHH:MM:SSZ. No other formatting is allowed.
            - Always start with a lower date chronologically and then increase from there.
            - Do NOT forget this. The dates must be written in chronological order starting at the earliest time at percentile 10 and increasing from there.

            Before answering you write:
            (a) The time left until the outcome to the question is known.
            (b) The outcome if nothing changed.
            (c) The outcome if the current trend continued.
            (d) The expectations of experts and markets.
            (e) A brief description of an unexpected scenario that results in a low outcome.
            (f) A brief description of an unexpected scenario that results in a high outcome.

            {self._get_conditional_disclaimer_if_necessary(question)}
            You remind yourself that good forecasters are humble and set wide 90/10 confidence intervals to account for unknown unknowns.

            The last thing you write is your final answer as:
            "
            Percentile 10: YYYY-MM-DD (oldest date)
            Percentile 20: YYYY-MM-DD
            Percentile 40: YYYY-MM-DD
            Percentile 60: YYYY-MM-DD
            Percentile 80: YYYY-MM-DD
            Percentile 90: YYYY-MM-DD (newest date)
            "
            """
        )
        forecast = await self._date_prompt_to_forecast(question, prompt)
        return forecast

    async def _date_prompt_to_forecast(
        self,
        question: DateQuestion,
        prompt: str,
    ) -> ReasonedPrediction[NumericDistribution]:
        reasoning = await self.get_llm("default", "llm").invoke(prompt)
        logger.info(f"Reasoning for URL {question.page_url}: {reasoning}")
        parsing_instructions = clean_indents(
            f"""
            The text given to you is trying to give a forecast distribution for a date question.
            - This text is trying to answer the question: "{question.question_text}".
            {self._create_single_distribution_parsing_message(question)}
            {self._create_resolved_question_parsing_message()}
            - As an example, someone else guessed that the answer will be between {question.lower_bound} and {question.upper_bound}, so the numbers parsed from an answer like this would be verbatim "{question.lower_bound}" and "{question.upper_bound}".
            - The output is given as dates/times please format it into a valid datetime parsable string. Assume midnight UTC if no hour is given.
            - If percentiles are not explicitly given (e.g. only a single value is given) please don't return a parsed output, but rather indicate that the answer is not explicitly given in the text.
            """
        )
        date_percentile_list: list[DatePercentile] = await structure_output(
            reasoning,
            list[DatePercentile],
            model=self.get_llm("parser", "llm"),
            additional_instructions=parsing_instructions,
            num_validation_samples=self._structure_output_validation_samples,
        )

        percentile_list = [
            Percentile(
                percentile=percentile.percentile,
                value=percentile.value.timestamp(),
            )
            for percentile in date_percentile_list
        ]
        prediction = NumericDistribution.from_question(percentile_list, question)
        logger.info(
            f"Forecasted URL {question.page_url} with prediction: {prediction.declared_percentiles}."
        )
        return ReasonedPrediction(prediction_value=prediction, reasoning=reasoning)

    def _create_resolved_question_parsing_message(self) -> str:
        return "- If the text concludes that the question has already resolved *in the past* (i.e. it treats the question as decided rather than something to forecast), please DO NOT return a parsed output, even if a final forecast is also given. Instead indicate that the answer is not explicitly given in the text.\n"

    def _create_single_distribution_parsing_message(
        self, question: NumericQuestion | DateQuestion
    ) -> str:
        message = (
            "- The text may contain multiple percentile distributions (e.g. forecasts for several related questions/entities, or intermediate drafts before a final answer). You must return exactly ONE distribution: the single final distribution that answers the question stated above.\n"
            "- Never merge or concatenate percentile lists that refer to different entities, options, or scenarios. Each percentile should appear at most once in your output.\n"
            "- If there are multiple final distributions and you cannot tell which one answers the question stated above, do not guess or combine them. Instead indicate that the answer is not explicitly given in the text."
        )
        if question.group_question_option is not None:
            message += (
                f'\n- This question is specifically about "{question.group_question_option}" (one subquestion within a group of related questions). '
                f'If the text gives distributions for multiple subjects, return only the distribution for "{question.group_question_option}".'
            )
        return message

    def _create_upper_and_lower_bound_messages(
        self, question: NumericQuestion | DateQuestion
    ) -> tuple[str, str]:
        upper_bound_number: float | str  # a date question's bounds are ISO dates
        lower_bound_number: float | str
        if isinstance(question, NumericQuestion):
            if question.nominal_upper_bound is not None:
                upper_bound_number = question.nominal_upper_bound
            else:
                upper_bound_number = question.upper_bound
            if question.nominal_lower_bound is not None:
                lower_bound_number = question.nominal_lower_bound
            else:
                lower_bound_number = question.lower_bound
            unit_of_measure = question.unit_of_measure
        elif isinstance(question, DateQuestion):
            upper_bound_number = question.upper_bound.date().isoformat()
            lower_bound_number = question.lower_bound.date().isoformat()
            unit_of_measure = ""
        else:
            raise ValueError()

        if question.open_upper_bound:
            upper_bound_message = f"The question creator thinks the number is likely not higher than {upper_bound_number} {unit_of_measure}."
        else:
            upper_bound_message = f"The outcome can not be higher than {upper_bound_number} {unit_of_measure}."

        if question.open_lower_bound:
            lower_bound_message = f"The question creator thinks the number is likely not lower than {lower_bound_number} {unit_of_measure}."
        else:
            lower_bound_message = f"The outcome can not be lower than {lower_bound_number} {unit_of_measure}."
        return upper_bound_message, lower_bound_message

    ##################################### CONDITIONAL QUESTIONS #####################################

    async def _run_forecast_on_conditional(
        self, question: ConditionalQuestion, research: str
    ) -> ReasonedPrediction[ConditionalPrediction]:
        parent_info, full_research = await self._get_question_prediction_info(
            question.parent, research, "parent"
        )
        child_info, full_research = await self._get_question_prediction_info(
            question.child, research, "child"
        )
        yes_info, full_research = await self._get_question_prediction_info(
            question.question_yes, full_research, "yes"
        )
        no_info, full_research = await self._get_question_prediction_info(
            question.question_no, full_research, "no"
        )
        full_reasoning = clean_indents(
            f"""
            ## Parent Question Reasoning
            {parent_info.reasoning}
            ## Child Question Reasoning
            {child_info.reasoning}
            ## Yes Question Reasoning
            {yes_info.reasoning}
            ## No Question Reasoning
            {no_info.reasoning}
        """
        )
        full_prediction = ConditionalPrediction(
            parent=parent_info.prediction_value,  # type: ignore
            child=child_info.prediction_value,  # type: ignore
            prediction_yes=yes_info.prediction_value,  # type: ignore
            prediction_no=no_info.prediction_value,  # type: ignore
        )
        return ReasonedPrediction(
            reasoning=full_reasoning, prediction_value=full_prediction
        )

    async def _get_question_prediction_info(
        self, question: MetaculusQuestion, research: str, question_type: str
    ) -> tuple[ReasonedPrediction[PredictionTypes | PredictionAffirmed], str]:
        from forecasting_tools.data_models.data_organizer import DataOrganizer

        previous_forecasts = question.previous_forecasts
        if (
            question_type in ["parent", "child"]
            and previous_forecasts
            and question_type not in self.force_reforecast_in_conditional
        ):
            # TODO: add option to not affirm current parent/child forecasts, create new forecast
            previous_forecast = previous_forecasts[-1]
            current_utc_time = datetime.now(UTC)
            if (
                previous_forecast.timestamp_end is None
                or previous_forecast.timestamp_end > current_utc_time
            ):
                pretty_value = DataOrganizer.get_readable_prediction(previous_forecast)  # type: ignore
                prediction = ReasonedPrediction(
                    prediction_value=PredictionAffirmed(),
                    reasoning=f"Already existing forecast reaffirmed at {pretty_value}.",
                )
                return (prediction, research)  # type: ignore
        info = await self._make_prediction(question, research)
        full_research = self._add_reasoning_to_research(research, info, question_type)
        return info, full_research  # type: ignore

    def _add_reasoning_to_research(
        self,
        research: str,
        reasoning: ReasonedPrediction[PredictionTypes],
        question_type: str,
    ) -> str:
        from forecasting_tools.data_models.data_organizer import DataOrganizer

        question_type = question_type.title()
        return clean_indents(
            f"""
            {research}
            ---
            ## {question_type} Question Information
            You have previously forecasted the {question_type} Question to the value: {DataOrganizer.get_readable_prediction(reasoning.prediction_value)}
            This is relevant information for your current forecast, but it is NOT your current forecast, but previous forecasting information that is relevant to your current forecast.
            The reasoning for the {question_type} Question was as such:
            ```
            {reasoning.reasoning}
            ```
            This is absolutely essential: do NOT use this reasoning to re-forecast the {question_type} question.
            """
        )

    def _get_conditional_disclaimer_if_necessary(
        self, question: MetaculusQuestion
    ) -> str:
        if question.conditional_type not in ["yes", "no"]:
            return ""
        return clean_indents(
            """
            As you are given a conditional question with a parent and child, you are to only forecast the **CHILD** question, given the parent question's resolution.
            You never re-forecast the parent question under any circumstances, but you use probabilistic reasoning, strongly considering the parent question's resolution, to forecast the child question.
            """
        )


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )

    parser = argparse.ArgumentParser(description="Run the template forecasting bot")
    parser.add_argument(
        "--mode",
        type=str,
        choices=["tournament", "metaculus_cup", "test_questions"],
        default="tournament",
        help="What to forecast on (default: tournament)",
    )
    args = parser.parse_args()
    run_mode: Literal["tournament", "metaculus_cup", "test_questions"] = args.mode

    check_environment(strict=True)
    publish_to_metaculus = True
    print_startup_banner(run_mode, will_publish=publish_to_metaculus)

    # Configure the bot. The `llms=` block below is commented out to use
    # Three forecasts per question, each from the next forecast model in the rotation.
    template_bot = FallTemplateBot2026(
        research_reports_per_question=1,
        predictions_per_research_report=FORECASTS_PER_QUESTION,
        use_research_summary_to_forecast=False,
        publish_reports_to_metaculus=publish_to_metaculus,
        folder_to_save_reports_to=None,
        skip_previously_forecasted_questions=True,
        extra_metadata_in_explanation=True,
        llms=build_llms(),
    )

    # Per-mode tournament URL shown in the summary banner footer. These
    # piggyback on the forecasting_tools SDK constants and need updating
    # whenever those rotate seasons.
    TOURNAMENT_URLS = {
        "tournament": "https://www.metaculus.com/tournament/fall-futureeval-2026/",
        "metaculus_cup": "https://www.metaculus.com/tournament/metaculus-cup-fall-2026/",
        "test_questions": "https://www.metaculus.com/tournament/bot-testing-area/",
    }

    # Dispatch on mode. Each branch produces a list of ForecastReport (or
    # exceptions, since return_exceptions=True) which then flows into the
    # summary printers below.
    client = MetaculusClient()
    if run_mode == "tournament":
        seasonal_tournament_reports = asyncio.run(
            template_bot.forecast_on_tournament(
                client.CURRENT_AI_COMPETITION_ID, return_exceptions=True
            )
        )
        minibench_reports = asyncio.run(
            template_bot.forecast_on_tournament(
                client.CURRENT_MINIBENCH_ID, return_exceptions=True
            )
        )
        forecast_reports = seasonal_tournament_reports + minibench_reports
    elif run_mode == "metaculus_cup":
        # The Metaculus Cup may be uninitialized near the start of a season
        # (Jan/May/Sep). MetaculusClient.ACX_2025_TOURNAMENT = 32564 and
        # MetaculusClient.AI_2027_TOURNAMENT_ID = "ai-2027" are also valid
        # targets here.
        template_bot.skip_previously_forecasted_questions = False
        forecast_reports = asyncio.run(
            template_bot.forecast_on_tournament(
                client.CURRENT_METACULUS_CUP_ID, return_exceptions=True
            )
        )
    elif run_mode == "test_questions":
        # The bot-testing-area tournament contains all question types and is
        # the recommended target for smoke-testing your bot.
        # https://www.metaculus.com/tournament/bot-testing-area/
        template_bot.skip_previously_forecasted_questions = False
        forecast_reports = asyncio.run(
            template_bot.forecast_on_tournament(
                "bot-testing-area", return_exceptions=True
            )
        )

    try:
        template_bot.log_report_summary(forecast_reports)
    except RuntimeError:
        if not only_quota_errors(forecast_reports):
            raise
        skipped = sum(isinstance(r, BaseException) for r in forecast_reports)
        logger.warning(f"{skipped} questions skipped: daily model requests are used up until the reset")
    print_run_summary_banner(
        forecast_reports,
        will_publish=publish_to_metaculus,
        tournament_url=TOURNAMENT_URLS.get(run_mode),
    )
