# 3. Backtest through gatecheck, on paid copies of the models

- **Status:** Partly replaced by [ADR 0004](0004-backtest-on-the-bot-benchmarking-list.md)
- **Date:** 2026-11-29

## Context

A tournament question takes weeks or months to resolve, so the live record says little about
the bot's accuracy until well into a season, and nothing about whether a change helped.
Questions that have already resolved can answer both, if the bot forecasts them knowing
only what it could have known at the time. Three things stand in the way. The bot's news
search returns today's headlines. The prompts say what today is. And the free model
allowance is shared with the live bot, which needs it for tournament questions that close a
few hours after opening.

## Decision

- **Questions.** `evals/resolved.py` picks yes/no questions that resolved after
  Jul 1, 2026, most recently resolved first. Each is forecast as of the day a week after it
  opened. It must still have been open that day, resolved at least two days later, had 20 or
  more forecasters, and have the community's forecast for that day, which is the reference to
  beat.
- **Only earlier news.** While `main.AS_OF` holds the as-of day, news research adds
  `before:YYYY-MM-DD` to every Google News search and drops anything dated on or after that
  day, or not dated at all. A check on four topics found the operator does drop later
  articles, with one straggler dated on the cutoff day itself, which the second filter
  catches. The prompts give the as-of day as today. Gemini's search can't be limited by
  date, so the backtest never uses it.
- **The same bot, not posting.** `evals/forecast.py` runs `main.py`'s bot, with the same
  research, prompts, rotation and combining, and with publishing off.
- **Paid copies of the models.** The backtest runs the live bot's three OpenRouter forecast
  models and two parsers through paid copies of the same models (ERNIE 5.5 Flash has no
  paid copy, so its free version stays). The Gemini spares are left out. That keeps the free
  allowance and Gemini's daily caps for the live bot. OpenRouter's 1,000 free requests a day
  depend on credits ever bought, not on the balance, so spending some of it doesn't lower
  the free allowance.
- **gatecheck scores it.** The picks become a gatecheck suite whose target is
  `python:evals.forecast:forecast_one`, graded by the `probability` grader: Brier and log
  scores with bootstrap intervals, the community's beside them, and the paired difference.
  The first full run is saved as the baseline in `evals/baseline.json`.

## Consequences

- A score in about an hour, for a dollar or two, without waiting for the tournament.
- It flatters the bot. A model may know an outcome from its training data, and the question
  text is the current version. It's a fair way to compare one version of the bot with
  another, not a forecast of the leaderboard.
- It measures the OpenRouter half of the rotation. The live bot also rotates through Gemini
  models when they have requests left, and a paid copy may be served by a different provider
  than the free one.
- Model answers vary from run to run, so two runs are compared with their intervals, not by
  the last digit.
- The picks file stores ids, outcomes and community forecasts, not question text, so the
  repo doesn't republish Metaculus's questions; each run fetches the text again.
