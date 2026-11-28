# 2. Start runs from an outside scheduler

- **Status:** Accepted
- **Date:** 2026-11-28

## Context

Tournament questions stay open for only a few hours (about three, on recent questions), so
the bot has to check for new ones often. The template schedules its tournament workflow
with GitHub Actions cron every 20 minutes, but GitHub runs scheduled workflows on a
best-effort basis. On the original fork they never ran at all ("disabled_fork"). On the
standalone repo, the cron set to 9, 29 and 49 past each hour started the workflow once in
its first eleven hours. Every tournament run up to then found no open questions.

## Decision

A free cron-job.org job calls GitHub's workflow-dispatch API
(`POST /repos/{owner}/{repo}/actions/workflows/run_bot_on_tournament.yaml/dispatches`, body
`{"ref":"main"}`) every 15 minutes. It signs in with HTTP basic auth, using a fine-grained
token limited to this repo with Actions read and write. The workflow keeps its own cron as
a backup. Its concurrency group already queues a run that starts while another is going,
and the bot skips questions it has answered, so runs from both triggers don't double up.

## Consequences

- A new question gets a forecast within about 15 minutes of opening, with nothing running
  at home.
- One more outside service and one more token to keep alive. A revoked token shows up as
  401s in the job's history, and the job needs a new one.
- GitHub marks API version 2022-11-28 as deprecated (sunset Mar 10, 2028), so the job's
  version header has to move to a newer version before then.
- Nothing in the repo depends on cron-job.org; any scheduler that can send the same request
  can replace it.
