# 4. Backtest on Metaculus's Bot Benchmarking list, and keep its data private

- **Status:** Accepted
- **Date:** 2026-12-03

Replaces the "Questions" and "Paid copies of the models" parts of
[ADR 0003](0003-backtest-through-gatecheck.md), and its note on the picks file. The rest of
ADR 0003 stands.

## Context

ADR 0003's pick read resolved questions from Metaculus's API and took the community's
forecast from a week after each question opened. The API doesn't allow that. Every account
starts in a restricted tier: a question's text is hidden once it closes, its outcome is
hidden unless the account forecast it, and the community forecast's history is never
returned. Metaculus's terms also forbid evaluating a model on its data without written
permission.

Metaculus offers bot developers a Bot Benchmarking tier: about 250 resolved questions
(project 32979) with their text, outcome and the community's latest forecast before they
resolved. Access comes with a non-commercial data agreement, signed Dec 3, 2026. It allows
benchmarking a bot against the community. It doesn't allow sharing the data with anyone.
The only AI services that may see it are ones that don't train on it. Any published result
goes to Metaculus for review first, and credits Metaculus as the source.

## Decision

- **Questions.** `evals/resolved.py` picks yes/no questions from project 32979 that
  resolved after Jul 1, 2026, most recently resolved first, with 20 or more forecasters. The
  bot account's own token reads them once Metaculus turns on its access.
- **As of the day it closed.** Each question is forecast as of the day it stopped taking
  forecasts: its actual close time, or else its scheduled one, and never later than its
  resolution. The reference to beat is the community's latest forecast, which can't change
  after the close. So the bot and the community see the same world, except that the bot's
  headlines stop at the start of that day. The week-after-opening rule and its two-day
  margin are gone.
- **Nothing public holds the data.** The repo is public, and so are its Actions logs and
  artifacts. The picks, the suite, gatecheck's report and the forecasts are written under
  `build/` and never committed. The pick logs only counts, dates and whether fields are
  present, and gatecheck's own output goes to a file. Before the run's files are kept, they
  are encrypted with a fresh AES key, which is itself encrypted to
  `evals/backtest-key.pub.pem`. Only the private half, which stays off GitHub, opens them
  (`evals/unseal.sh`).
- **Providers that don't train.** With `SOOTH_NO_DATA_COLLECTION=1`, which the backtest
  sets, every OpenRouter call asks for providers that neither store prompts nor train on
  them (`provider.data_collection = "deny"`). Free endpoints are left out for the same
  reason, so ERNIE 5.5 Flash, which has only a free copy, is replaced by Gemma 4 31B.
- **Results go out only after Metaculus's review.** Scores stay out of tracked files until
  Metaculus has reviewed the text that will carry them.

## Consequences

- The backtest can run, for the same dollar or two.
- About 250 resolved questions in all, and fewer after the start date, so later runs reuse
  much of the same set. That suits comparing versions of the bot, which is the point.
- Forecasting at the close is a later as-of day than before, so more of the outcome may
  already be in the news. The community has that news too, so the comparison stays fair,
  but the scores look better than a forecast made weeks out would.
- The forecasters are no longer the live bot's exact three: one is a stand-in.
- Reading a run takes the private key, and a lost key means rerunning.
- Gating later changes in CI against recorded runs (R2) can't keep those runs in this repo.
