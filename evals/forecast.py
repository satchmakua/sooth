"""Forecast a resolved question as of an earlier day, without posting: the backtest target.

gatecheck calls `forecast_one` once per task of the suite that `evals/resolved.py` writes,
as the target `python:evals.forecast:forecast_one`. Everything after the question is the
live bot's: the same research, prompts, models, rotation and combining. Two things differ:

- **The date.** News research only returns headlines published before the task's `as_of`
  day, and the prompts give that day as today.
- **Nothing is posted.** The bot runs with publishing off.
"""

import re
from datetime import date
from typing import Any

from forecasting_tools import BinaryQuestion

import main

# Each forecast in the report's explanation, e.g. "*Forecaster 2*: 58.0%".
_FORECASTER = re.compile(r"\*Forecaster \d+\*:\s*([0-9.]+)%")


def question_from(item: dict[str, Any]) -> BinaryQuestion:
    """The bot's view of a question: its text and criteria, nothing about its outcome.

    Args:
        item: The task's input: the question's text, ids, URL and background.

    Returns:
        The question.
    """
    return BinaryQuestion(
        question_text=item["question"],
        id_of_post=item.get("post_id"),
        id_of_question=item.get("question_id"),
        page_url=item.get("url"),
        background_info=item.get("background"),
        resolution_criteria=item.get("resolution_criteria"),
        fine_print=item.get("fine_print"),
        already_forecasted=False,
    )


def make_bot() -> main.FallTemplateBot2026:
    """The live bot's settings, with publishing off.

    Returns:
        The bot.
    """
    return main.FallTemplateBot2026(
        research_reports_per_question=1,
        predictions_per_research_report=main.FORECASTS_PER_QUESTION,
        use_research_summary_to_forecast=False,
        publish_reports_to_metaculus=False,
        folder_to_save_reports_to=None,
        skip_previously_forecasted_questions=False,
        extra_metadata_in_explanation=True,
        llms=main.build_llms(),
    )


async def forecast_one(item: dict[str, Any]) -> dict[str, Any]:
    """Sooth's combined forecast for one question, as of the task's `as_of` day.

    Returns the probability gatecheck scores, plus each model's own forecast, so ways of
    combining them can be compared later without asking the models again.

    Args:
        item: The task's input, with its `as_of` day.

    Returns:
        The probability, each model's forecast, and the as-of day.
    """
    as_of = date.fromisoformat(str(item["as_of"]))
    token = main.AS_OF.set(as_of)
    try:
        report = await make_bot().forecast_question(question_from(item))
    finally:
        main.AS_OF.reset(token)
    return {
        "probability": report.prediction,
        "forecasts": [round(float(p) / 100, 4) for p in _FORECASTER.findall(report.explanation)],
        "as_of": as_of.isoformat(),
    }
