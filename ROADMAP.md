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

- [ ] **M2 — Calibration check on resolved questions.** A script that runs the bot (without
  posting) on questions that have already resolved, and reports Brier and log scores next
  to the Metaculus community forecast.
  **Test:** run the script on 30+ resolved questions → it prints a score table and saves
  the forecasts it made.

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

**North star:** beat the median bot on the season leaderboard while spending nothing on
models.
