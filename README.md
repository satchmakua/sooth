# Sooth

> A forecasting bot for the Metaculus FutureEval tournaments, built to run on free models.

Sooth reads each open tournament question, pulls recent news on it, asks three different
language models for a forecast, and posts the combined answer to Metaculus with its
reasoning. It runs on GitHub Actions every 15 minutes, so nothing has to stay switched on.

I built it on Metaculus's [template bot](https://github.com/Metaculus/metac-bot-template)
and changed the parts that cost money. The template expects paid model and search keys.
Sooth runs on free model allowances (OpenRouter's free models, with Google's Gemini free
tier as backup) and researches from Google News headlines, so it can compete for prize
money without a running bill.

**Status:** live since Nov 27, 2026 in the Fall 2026 FutureEval bot tournament and the
two-week MiniBench rounds. It passed a full test run on Metaculus's practice questions
(10 of 10 forecast, no errors), and its first backtest on Metaculus's Bot Benchmarking
questions on Dec 4, 2026. See [ROADMAP.md](ROADMAP.md) for what's next.

---

## How it works

![The four steps of a Sooth run: find questions, research, forecast, post](docs/pipeline.svg)

1. **Find questions.** Every 15 minutes it asks Metaculus for open questions in the current
   tournament and MiniBench that it hasn't answered yet. A tournament question stays open
   for only a few hours, so the checks have to be frequent.
2. **Research.** A small model writes three search queries, and the bot pulls the newest
   Google News headlines for each. With AskNews keys set it uses AskNews instead, which
   Metaculus gives registered bots for free.
3. **Forecast.** Three forecasts per question, each from the next model in a rotation. The
   rotation spreads the work across several free allowances, and the mix of models works
   as a small ensemble.
4. **Post.** The forecasts are combined and posted with a comment explaining the reasoning,
   which the tournament requires.

Free tiers have tight limits: OpenRouter allows about 20 requests a minute and 1,000 a day
across its free models, and Gemini's free tier allows 20 a day per model. So every call
waits its turn, and a model that runs out for the day drops out of the rotation. If every
model is out, the run stops cleanly and the next run after the reset picks up where it left
off. The details are in [DESIGN.md](DESIGN.md).

## Run it

**Prerequisites:** Python 3.11 to 3.13, [uv](https://docs.astral.sh/uv/), a Metaculus bot
token, and at least one model key (`OPENROUTER_API_KEY` or `GEMINI_API_KEY`).

```bash
uv sync
```

```bash
cp .env.template .env
```

Fill in `.env`, then:

```bash
uv run python main.py --mode test_questions
```

That forecasts Metaculus's practice questions, which don't count toward any score. To run
it in the cloud instead, add `METACULUS_TOKEN`, `OPENROUTER_API_KEY` and `GEMINI_API_KEY`
as repository secrets on GitHub, turn on the workflows under **Actions**, and set up the
schedule below.

### Schedule

GitHub's built-in schedule is best-effort: on this repo it started the tournament workflow
once in its first eleven hours. So a free [cron-job.org](https://cron-job.org) job starts
the workflow through GitHub's API every 15 minutes, and the workflow's own `schedule:` stays
on as a backup.

| Setting | Value |
|---|---|
| URL | `https://api.github.com/repos/OWNER/REPO/actions/workflows/run_bot_on_tournament.yaml/dispatches` |
| Method and body | `POST` with `{"ref":"main"}` |
| Headers | `Accept: application/vnd.github+json`, `X-GitHub-Api-Version: 2022-11-28`, `Content-Type: application/json` |
| Login | HTTP basic auth: a GitHub username, and as the password a fine-grained token for this repo only, with Actions read and write |
| Schedule | Every 15 minutes |

A test call returns `204 No Content`, and the run shows up under **Actions** as a
`workflow_dispatch` run. Only one run goes at a time, and questions already answered are
skipped, so the extra runs are cheap.

### Commands

| Command | What it does |
|---|---|
| `uv run python main.py` | Forecast new questions in the current tournament and MiniBench, and post them |
| `uv run python main.py --mode test_questions` | Forecast the practice questions |
| `uv run python main.py --mode metaculus_cup` | Forecast the Metaculus Cup (no prizes for bots; useful for comparison) |
| `uv run pytest` | Run the offline tests (no keys or network needed) |
| `uv run ruff check .` | Lint, docstrings included (Google style) |
| `uv run pydoclint main.py evals` | Check the docstrings against the signatures |
| `uv run mypy` | Type-check the bot and the evals (strict) |

### Settings

| Variable | Default | What it changes |
|---|---|---|
| `SOOTH_FORECAST_MODELS` | OpenRouter free models, then Gemini | Comma-separated forecast models, in rotation order |
| `SOOTH_PARSER_MODELS` | OpenRouter free helpers, then Gemini lite | Models that turn forecasts into Metaculus's formats |
| `SOOTH_FORECASTS_PER_QUESTION` | `3` | Forecasts combined per question |
| `SOOTH_RESEARCHER` | AskNews if `ASKNEWS_API_KEY` (or the older `ASKNEWS_CLIENT_ID` and `ASKNEWS_SECRET` pair) is set, otherwise headlines | Research source |
| `SOOTH_OPENROUTER_GAP`, `SOOTH_FORECAST_GAP`, `SOOTH_PARSER_GAP` | `3.5`, `13`, `7` seconds | Spacing between calls |

## Backtest

Tournament questions take months to resolve, so the bot is also scored on questions that
already have: Metaculus's Bot Benchmarking list, used under a non-commercial data agreement
with Metaculus. It forecasts each one as of the day the question closed, reading only
headlines published before that day, and never posts.
[gatecheck](https://github.com/satchmakua/gatecheck) scores each forecast against the
outcome with the Brier score (0 is perfect, 0.25 is always saying 50%) and the log score,
beside the community's last forecast before the close.

```bash
gh workflow run backtest.yaml -f count=60       # about 15 minutes, a dollar or two
gh workflow run backtest.yaml -f before=2026-12-01   # only questions resolved by then
evals/unseal.sh RUN_ID path/to/backtest-key.pem # download a run's results and open them
```

The run uses paid copies of the bot's OpenRouter models, so it leaves the free daily
allowance to the live bot, and only providers that don't train on prompts. The questions and
outcomes are Metaculus's and aren't shared, so the run logs only counts, and its results
come back encrypted as the `backtest` artifact. A model may already know some outcomes from
training, so this score flatters the bot a little; it's for comparing versions of the bot.
The reasoning is in [ADR 0003](docs/adr/0003-backtest-through-gatecheck.md) and
[ADR 0004](docs/adr/0004-backtest-on-the-bot-benchmarking-list.md).

## Project docs

| Doc | What's in it |
|---|---|
| [DESIGN.md](DESIGN.md) | How Sooth works and why it's built this way |
| [ROADMAP.md](ROADMAP.md) | What's done and what's next |
| [docs/metaculus-template-guide.md](docs/metaculus-template-guide.md) | Metaculus's original guide to the template, including GitHub setup screenshots |
| [docs/adr/](docs/adr/) | Architecture decision records |

## Tech stack

Python 3.11 · Metaculus [forecasting-tools](https://github.com/Metaculus/forecasting-tools) ·
LiteLLM · OpenRouter and Gemini free tiers · uv · GitHub Actions · cron-job.org · gatecheck

## License

None yet. The Metaculus template this builds on doesn't publish a license, so I haven't
put one over the combined code.
