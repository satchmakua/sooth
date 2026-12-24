# Sooth — Design

> A forecasting bot for the Metaculus FutureEval tournaments, built to run on free models.

**This is the single source of truth.** When the design and the code disagree, the design
wins, or this doc is wrong and gets fixed first. [ROADMAP.md](ROADMAP.md) turns it into a
build order.

---

## 1. Vision and outcomes

Sooth competes in Metaculus's FutureEval bot tournaments ($50k a season, three seasons a
year) and the two-week MiniBench rounds ($1k each). Prizes go to bots by forecasting
accuracy.

Done and good means:

- It forecasts every open tournament question before it closes, unattended.
- It costs nothing to run beyond a one-time $10 OpenRouter credit, which raises the free
  daily allowance.
- Its accuracy beats the median bot on the season leaderboard.
- The same forecasting core can later drive a paper-trading bot for prediction markets.

## 2. Scope and non-goals

**In scope:**

- Binary, numeric, discrete and multiple-choice questions in the FutureEval tournament and
  MiniBench.
- Free research (news headlines, and AskNews once registered).
- Running on GitHub Actions on a schedule.

**Non-goals, for now:**

- Paid models by default. A paid model goes in only when its accuracy gain is measured and
  worth the cost.
- A human in the loop on forecasts. The tournament requires bots to forecast on their own.
- Trading real money. Prediction-market work starts as paper trading, in a separate step.
- Rewriting the template's structure. Upstream fixes from Metaculus should merge cleanly.

## 3. Constraints

- **Tournament rules.** Forecasts must come from the bot with no human input, every
  forecast needs a comment with the bot's reasoning, prizes go to the primary bot, and
  bot makers fill in a survey each season to stay prize-eligible.
- **Free-tier limits.** OpenRouter's free models share one account-wide allowance of about
  20 requests a minute and 1,000 a day (after a $10 credit purchase). Gemini's free tier
  allows 5 a minute and 20 a day per model. The bot has to live inside these.
- **Short question windows.** A tournament question stays open for only a few hours (about
  three, on recent questions), and roughly 500 bots answer each one. A run that comes a few
  hours late misses the question entirely, so the bot has to check often.
- **Public repo.** Keys live only in GitHub repository secrets or a local `.env`, which git
  ignores. Nothing secret goes in code, logs or comments.
- **A standalone repo, not a fork.** GitHub kept switching off scheduled workflows on the
  original fork of the template ("disabled_fork"), so the bot never ran on its own. Since
  Nov 28, 2026 Sooth lives in its own repo with the template's history, and template updates
  come in through an `upstream` git remote instead of GitHub's fork link.

## 4. Architecture

```
cron-job.org, every 15 minutes  ->  GitHub API: workflow_dispatch
   (backup: GitHub Actions cron at 9, 29, 49 past each hour)
        |
        v
run_bot_on_tournament.yaml on GitHub Actions, one run at a time
        |
        v
main.py  ->  MetaculusClient: open questions in the tournament + MiniBench
        |
        |--  research:  news_research()  ->  query model writes 3 searches
        |                                ->  Google News RSS headlines per search
        |              (or AskNews when ASKNEWS_* keys exist)
        |
        |--  forecast:  3 forecasts, each from the next model in the rotation (PacedLlm)
        |--  parse:     a parser model turns each forecast into Metaculus's format
        |--  combine:   forecasting-tools aggregates the 3 and writes the comment
        v
Metaculus API: post forecast + comment
```

`PacedLlm` is the one new building block. It subclasses forecasting-tools' `GeneralLlm` and
does three things on every call:

- **Rotates** through a list of models, so successive forecasts come from different models.
- **Paces** calls by group: all OpenRouter free models share one group (one account-wide
  limit), and each Gemini model is its own group. Spacing is shared across every instance,
  so the forecaster, parser and summarizer together stay inside each limit.
- **Retires** a group for the rest of the run when it reports a daily cap, and moves on to
  the next model. When every model is out, it raises `DailyQuotaSpent`, and a run whose only
  failures are daily caps exits cleanly instead of failing.

### The backtest

Tournament questions take weeks or months to resolve, so the bot's accuracy is measured on
questions that already have: the same bot, forecasting each one as if it were an earlier day.

```
backtest.yaml on GitHub Actions, started by hand
        |
        v
evals/resolved.py  ->  resolved yes/no questions from Metaculus's Bot Benchmarking list,
        |              each with an as-of day (the day it closed) and the community's
        |              last forecast
        v
gatecheck run  ->  python:evals.forecast:forecast_one, once per question
        |              main.py's bot with AS_OF set and publishing off:
        |              headlines from before the as-of day, which the prompts call today
        v
gatecheck's probability grader: Brier and log score per question, means with intervals,
the community's scores beside them, saved as the baseline later changes must beat
        |
        v
the run's files, encrypted before they're kept: the data is Metaculus's and isn't shared
```

`AS_OF` is a context variable in `main.py`. Unset, which is always the case for the live
bot, the research and prompts use the real date exactly as before. The reasoning behind the
backtest's choices is in [ADR 0003](docs/adr/0003-backtest-through-gatecheck.md) and
[ADR 0004](docs/adr/0004-backtest-on-the-bot-benchmarking-list.md).

## 5. Stack and key decisions

| Layer | Choice | Why |
|---|---|---|
| Framework | Metaculus `forecasting-tools` 0.3.x, via the template bot | It handles questions, formats, aggregation and posting; Metaculus keeps it current each season |
| Model access | LiteLLM model ids (`openrouter/...`, `gemini/...`) | One interface for both free providers |
| Forecast models | OpenRouter free: Nemotron 3 Ultra 550B, Gemma 4 31B, Nemotron 3.5 Super; then Gemini 3.8, 3.6, 3.7 Flash | Strongest free options found on Nov 27, 2026, with Gemma in place of ERNIE 5.5 Flash since its free copy ended in December; Gemini adds spare capacity |
| Parser models | OpenRouter free: Gemma 4 26B, Nemotron 3.5 Lightning; then Gemini 3.5 and 3.1 Flash Lite | Fast, and they keep the bigger models' allowance for forecasting |
| Research | Google News RSS headlines | Free and keyless. Gemini's built-in search isn't in the free tier |
| Scheduling | cron-job.org calls GitHub's workflow-dispatch API every 15 minutes; GitHub Actions cron as a backup | GitHub's cron alone ran once in eleven hours here, and questions close a few hours after opening. Both are free, and nothing runs at home. See [ADR 0002](docs/adr/0002-start-runs-from-an-outside-scheduler.md) |
| Backtest | [gatecheck](https://github.com/satchmakua/gatecheck)'s `probability` grader on Metaculus's Bot Benchmarking questions, run on paid copies of the OpenRouter models through providers that don't train on prompts | One harness scores it, gates later changes against a baseline, and puts the community beside it. Paid copies keep the backtest off the free allowance the live bot needs, for a dollar or two a run. See [ADR 0003](docs/adr/0003-backtest-through-gatecheck.md) and [ADR 0004](docs/adr/0004-backtest-on-the-bot-benchmarking-list.md) |
| Packaging | uv with a lockfile | Matches the template; CI installs exactly the locked versions |

Other decisions:

- **Three forecasts per question, not the template's five.** Free allowances are the
  bottleneck, and three different models give a reasonable spread.
- **One parsing pass per forecast instead of two.** Halves the parser calls; parsing
  failures are retried anyway.
- **Template layout kept.** `main.py` stays at the root rather than moving into `src/`, so
  Metaculus's updates to the template merge without conflicts. See
  [ADR 0001](docs/adr/0001-record-architecture-decisions.md) for how decisions are recorded.

## 6. Data and interfaces

- **Inputs:** Metaculus questions (`BinaryQuestion`, `NumericQuestion`, `DiscreteQuestion`,
  `MultipleChoiceQuestion`) from the Metaculus API, with the bot token.
- **Outputs:** one forecast plus one comment per question, posted to Metaculus.
- **Configuration:** environment variables only (see the README's Settings table). The live
  bot keeps no database and no files on disk.
- **Backtest files:** a run writes the picked questions, the suite, gatecheck's report, the
  baseline and every forecast under `build/`, then keeps them only encrypted to
  `evals/backtest-key.pub.pem`. None of it is committed: the questions, outcomes and
  community forecasts are Metaculus's data under a non-commercial agreement.
- **External services:** Metaculus API (the bot account, plus Bot Benchmarking access for the
  backtest), OpenRouter, Gemini API, Google News RSS, optionally
  AskNews, and cron-job.org to start the runs.

## 7. Open questions and risks

- **Free-model churn.** OpenRouter's free list changes often; a model can vanish. The
  rotation tolerates a missing model: a call whose model is gone, rate-limited or failing
  moves on to one it hasn't tried. The list still needs a periodic check.
- **Accuracy against paid bots.** Top bots use frontier models. Whether free models plus
  careful aggregation can beat the median is the main open question. The backtest measures
  the bot against the human community on resolved questions; the tournament leaderboard
  measures it against the other bots.
- **The backtest flatters the bot.** A model may already know how a question resolved from
  its training data, a question's text is today's, which may include clarifications added
  after the as-of day, and forecasting at the close means more of the outcome may already
  be in the news. The honest number is the record on live tournament questions as
  they resolve. The backtest is for comparing changes to the bot with each other.
- **Headlines that seem to settle a question.** Models take a headline as proof that an
  open question has resolved, when the event may not meet the resolution criteria. The
  template's parser declines such forecasts, which in the first backtest dropped 13 of 60
  questions, ones all but decided by their close. A declined yes/no forecast now gets a
  second look: the same prompt plus a check of the news against each part of the criteria,
  read by a parser that keeps the final probability. The check is only in the second look
  because in every prompt it made the bot doubt outcomes it had right. Multiple-choice,
  numeric and date questions still use the guard alone: the backtest only covers yes/no
  questions.
- **Research depth.** Headlines are thin compared with full articles or AskNews summaries.
- **AskNews's allowance.** The free plan gives a registered bot 1,000 calls a month and
  4,000 a season, and each question costs about six (one for the latest news, five for the
  archive). A busy month can run out, so when an AskNews call fails the bot falls back to
  headlines for the rest of that run instead of losing the question.
- **The scheduler is one more service.** If cron-job.org stops calling, or the token it uses
  is revoked, only GitHub's late cron is left and questions get missed. The job's history
  shows each call's status, and a 401 means the token needs replacing. GitHub also marks API
  version 2022-11-28 as deprecated, with a sunset date of Mar 10, 2028, so the job's version
  header has to move before then.
- **Prize timing.** Prizes are paid only after a season's questions resolve and the survey
  is in, months after the forecasts.
