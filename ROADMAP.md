# ROADMAP — Sooth

The milestone checklist.

**Rules of the road:**

- Each milestone is an independently runnable slice, testable end to end.
- Every milestone ends with explicit **Test** steps: what to do and what should happen.
- A box gets checked only after its Test passes.

---

## Phase 0 — Live on free models

- [x] **M0 — The bot forecasts and posts.** Template bot running on free models (OpenRouter
  free tier plus Gemini as backup), with paced calls, a model rotation, free headline
  research, and a clean stop when daily caps run out. Runs on GitHub Actions.
  **Test:** run the Test Bot workflow → every practice question in `bot-testing-area` gets a
  forecast and a comment, with no errors. Passed Nov 27, 2026: 10 of 10.

- [x] **M1 — Tests and CI.** Offline tests for rotation, pacing, the daily-cap fallback and
  headline research; a CI workflow runs them on every push.
  **Test:** `uv run pytest` → all green locally; the CI workflow passes on GitHub. Passed
  Nov 28, 2026: 14 of 14, locally and in CI.

## Phase 1 — Measure and improve accuracy

- [x] **M2 — Calibration check on resolved questions.** A script that runs the bot (without
  posting) on questions that have already resolved, and reports Brier and log scores next
  to the Metaculus community forecast.
  **Test:** run the script on 30+ resolved questions → it prints a score table and saves
  the forecasts it made. Passed Dec 4, 2026: 60 questions from Metaculus's Bot
  Benchmarking list, 47 scored beside the community, forecasts saved. The other 13 were
  questions all but decided by their close: the template's parser declines a forecast that
  reads as already resolved, so too few of their forecasts parsed. The scores stay private
  until Metaculus has reviewed them, as the data agreement requires.

- [ ] **M3 — AskNews research.** Register for the free AskNews allowance and use it when its
  keys are set.
  **Test:** a practice-question run shows AskNews summaries in the research section of the
  comment; the M2 score is the same or better.

- [ ] **M4 — Better combining.** Tune how the three forecasts are combined (median, trimmed
  mean, extremizing) using M2's data.
  **Test:** the M2 score improves on the same question set.

## Phase 2 — Reuse the forecaster

- [ ] **M5 — A record nobody can edit.** Write every forecast, with its time and reasoning, to
  a tamper-evident log, so the track record can be shown without anyone having to trust me.
  **Test:** a run writes its forecasts to the log, and the log verifies offline.

- [ ] **M6 — Prediction-market paper trading.** Point the same forecaster at Kalshi's demo
  exchange, which uses fake money, and compare its prices with the market's.
  **Test:** a demo run records forecasts beside market prices and places only demo orders.

---

## Real use (added 2026-11-28)

From here on, Sooth gets put to work on real workloads before it gets new features. A
milestone in this section is done when three things hold. The tool runs on a real workload
on a schedule, not in a demo script. Nothing load-bearing is mocked: recorded fixtures are
fine only when a live run made them and can remake them. And a result from that use is
published here. It's part of one plan across my tools. Shared plumbing comes first: gatecheck
on httpx with a public API, `kinescope.patch()`, whole applications as gatecheck targets, and
probability and command graders. Then Sooth, my forecasting bot, and Countercheck, my
store-chatbot checker, become the first hosts.

This is how M2, M4 and M5 get built, plus two steps of their own.

- [ ] **R1 — M2 through gatecheck.** `evals/resolved.py` pulls 60 resolved binary questions
  from Metaculus's Bot Benchmarking list into a gatecheck suite scored with Brier and log
  score, with the community forecast as a reference. Only 34 of the list's usable questions
  resolved after Jul 1, 2026, so the run takes the 60 most recent (resolved after
  Jan 16, 2026). Research for a backtest question only uses sources
  that can exclude later news: Google News with `before:`, or AskNews's historical search.
  Gemini's search can't be limited, so backtests never use it. The models' training data may
  still know an outcome, so R4's live record is the honest number. Backtests run on their
  own small paid credit, so they never use up the free quota the live bot depends on.
- [ ] **R2 — M4 gated.** Combiners compared on R1's recorded runs. Combiner and parsing
  changes are gated offline in CI on every push. Prompt changes go through a manual live
  job with a call cap, and that run becomes the new offline baseline.
- [ ] **R3 — Every tournament run recorded.** Runs record under Kinescope and upload each
  bundle encrypted, because this repo is public and bundles hold news text.
  **Test:** a real run's bundle replays offline to the same forecasts.
- [ ] **R4 — The live track record.** Every resolved tournament question Sooth forecast is
  scored the same way as R1.
  **Test:** 30 of Sooth's own questions resolved and scored.
- [ ] **R5 — The rotation under faults.** A Manifold suite over 429s, daily caps, every
  model out, empty news and unparseable answers, in combination, run in CI.
- [ ] **R6 — M5 on Weft.** Each posted forecast goes into a Weft journal through Wyrd's
  Python SDK, published with the repo and verified offline with `wyrd journal verify`.

---

**North star:** beat the median bot on the season leaderboard while spending nothing on
models.
