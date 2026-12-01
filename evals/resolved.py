"""Pick resolved Metaculus questions for Sooth's backtest, and write them as a gatecheck suite.

    python -m evals.resolved pick  --count 60 --out evals/questions.json --suite build/sooth-resolved.yaml
    python -m evals.resolved suite --questions evals/questions.json --out build/sooth-resolved.yaml
    python -m evals.resolved baseline --run build/results/run-*.json --out evals/baseline.json \
        --forecasts evals/forecasts.csv

`pick` chooses yes/no questions that resolved after a start date, most recently resolved
first. Each gets an as-of day a week after it opened: Sooth forecasts it as of that day,
and its news research only sees headlines published before it. A question qualifies when
it was still open on its as-of day, resolved at least two days later, had 20 or more
forecasters, and has the community's forecast for that day, which the suite carries as the
reference to beat. The picks file keeps each question's outcome and community forecast,
but not its text, which stays on Metaculus: `suite` fetches the text again for each run.

`baseline` saves a finished run's scores in the form `gatecheck gate` compares against, and
optionally every question's forecasts and scores as a CSV.

`pick` and `suite` need METACULUS_DATA_TOKEN, a personal Metaculus account's API token. A
bot account's token can't see outcomes of questions the bot didn't forecast, or the
community's forecasts. The token is only used to read questions.
"""

from __future__ import annotations

import argparse
import asyncio
import glob
import json
import logging
import sys
from collections import Counter
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import yaml

if TYPE_CHECKING:
    from forecasting_tools import BinaryQuestion, MetaculusClient

SUITE = "sooth-resolved"
TARGET = "python:evals.forecast:forecast_one"
LEAD = timedelta(days=7)       # the as-of day comes a week after the question opened
MARGIN = timedelta(days=2)     # and the outcome must still be at least two days away then
MIN_FORECASTERS = 20

logger = logging.getLogger("evals.resolved")


def as_of_day(opened: datetime) -> date:
    """The day a question is forecast as of: a week after it opened.

    Args:
        opened: When it opened.

    Returns:
        The day.
    """
    return (opened + LEAD).date()


def _midnight(day: date) -> datetime:
    return datetime(day.year, day.month, day.day, tzinfo=UTC)


# Reasons a question can't be backtested. The first two can come from a list view that
# leaves fields out, so the question's own page is fetched before it's ruled out for them.
MISSING_FIELDS = "the outcome, open time or resolution time is missing"
NO_COMMUNITY = "no community forecast on the as-of day"
NOT_YES_OR_NO = "resolved as neither yes nor no"
TOO_EARLY = "resolved before the start date"
TOO_SOON = "resolved within two days of the as-of day"
CLOSED = "closed to forecasts before the as-of day"
FEW_FORECASTERS = "fewer than 20 forecasters"


def why_not(question: BinaryQuestion, after: date) -> str | None:
    """Why a resolved question can't be backtested fairly, or None when it can.

    `question` is a forecasting-tools BinaryQuestion whose API JSON holds the community
    forecast's history.

    Args:
        question: The question.
        after: The start date; the question must resolve after it.

    Returns:
        The reason, or None.
    """
    outcome = question.resolution_string
    opened, resolved = question.open_time, question.actual_resolution_time
    if outcome is None or opened is None or resolved is None:
        return MISSING_FIELDS
    if outcome not in ("yes", "no"):
        return NOT_YES_OR_NO  # annulled or ambiguous
    if resolved.date() <= after:
        return TOO_EARLY
    start = _midnight(as_of_day(opened))
    if start + MARGIN > resolved:
        return TOO_SOON
    if question.close_time is not None and start >= question.close_time:
        return CLOSED
    if (question.num_forecasters or 0) < MIN_FORECASTERS:
        return FEW_FORECASTERS
    try:
        community = question.get_cp_at_time(start)
    except (KeyError, TypeError, ValueError, AttributeError):
        community = None
    if community is None:
        return NO_COMMUNITY
    return None


def choose(question: BinaryQuestion, after: date) -> dict[str, Any] | None:
    """The pick for a resolved question, or None when it can't be backtested fairly.

    Args:
        question: The question.
        after: The start date.

    Returns:
        Its ids, URL, title, dates, outcome and community forecast; or None.
    """
    if why_not(question, after) is not None:
        return None
    # why_not() has checked that both times and the community forecast are there.
    opened, resolved = (
        cast(datetime, question.open_time), cast(datetime, question.actual_resolution_time))
    day = as_of_day(opened)
    community = cast(float, question.get_cp_at_time(_midnight(day)))
    return {
        "post_id": question.id_of_post,
        "question_id": question.id_of_question,
        "url": question.page_url or f"https://www.metaculus.com/questions/{question.id_of_post}/",
        "title": question.question_text,
        "opened": opened.isoformat(),
        "as_of": day.isoformat(),
        "resolved": resolved.isoformat(),
        "outcome": question.resolution_string,
        "community": round(float(community), 4),
    }


def task_for(pick: dict[str, Any], question: BinaryQuestion) -> dict[str, Any]:
    """One gatecheck task: the question as the bot sees it, graded against its outcome.

    Args:
        pick: The pick.
        question: The question, fetched again for its text.

    Returns:
        The task.
    """
    return {
        "id": f"q{pick['post_id']}",
        "input": {
            "post_id": pick["post_id"],
            "question_id": pick["question_id"],
            "url": pick["url"],
            "question": question.question_text,
            "background": question.background_info,
            "resolution_criteria": question.resolution_criteria,
            "fine_print": question.fine_print,
            "as_of": pick["as_of"],
        },
        "graders": [{"type": "probability", "outcome": pick["outcome"],
                     "reference": pick["community"]}],
    }


def write_suite(tasks: list[dict[str, Any]], path: Path) -> None:
    """Write the gatecheck suite for the tasks, as YAML.

    Args:
        tasks: The tasks.
        path: Where to write it.
    """
    suite = {
        "name": SUITE,
        "description": ("Resolved Metaculus questions, each forecast as of a week after it "
                        "opened, scored against the outcome beside the community's forecast."),
        "models": [TARGET],
        "tasks": tasks,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(suite, sort_keys=False, allow_unicode=True, width=100),
                    encoding="utf-8")


def _client() -> MetaculusClient:
    """A Metaculus client for reading resolved questions.

    A bot account's token only sees the outcome and text of questions that bot forecast,
    and not the community's forecasts, so picking needs a personal account's token in
    METACULUS_DATA_TOKEN. It's only ever used to read. Without it, METACULUS_TOKEN is used.

    Returns:
        The client.
    """
    import os

    from forecasting_tools import MetaculusClient

    return MetaculusClient(token=os.getenv("METACULUS_DATA_TOKEN") or None)


def _describe(q: BinaryQuestion) -> str:
    return (f"post {q.id_of_post}: resolution={q.resolution_string!r} opened={q.open_time} "
            f"resolved={q.actual_resolution_time} closes={q.close_time} "
            f"forecasters={q.num_forecasters}")


def _raw_fields(q: BinaryQuestion) -> str:
    """What the API sent about a question's status and outcome, to see what's missing.

    Args:
        q: The question.

    Returns:
        The fields, on one line.
    """
    post = q.api_json or {}
    inner = post.get("question") or {}
    wanted = ("resol", "status", "outcome", "result", "reveal")

    def pick(d: dict[str, Any]) -> dict[str, str]:
        return {k: str(v)[:80] for k, v in d.items() if any(w in k for w in wanted)}

    return (f"post fields {pick(post)}; question fields {pick(inner)}; "
            f"question keys {sorted(inner)}")


# After this many question pages in a row still lack an outcome, the pick stops: the API is
# leaving the field out for everything, and fetching the rest would only repeat it.
GIVE_UP_AFTER = 5


async def _candidates(client: MetaculusClient, after: date, pool: int) -> list[BinaryQuestion]:
    from forecasting_tools import ApiFilter

    api_filter = ApiFilter(
        allowed_statuses=["resolved"],
        allowed_types=["binary"],
        group_question_mode="exclude",
        num_forecasters_gte=MIN_FORECASTERS,
        scheduled_resolve_time_gt=_midnight(after),
        is_in_main_feed=True,
    )
    found = await client.get_questions_matching_filter(
        api_filter, num_questions=pool, error_if_question_target_missed=False)
    # The filter asks for binary questions only.
    return [cast("BinaryQuestion", q) for q in found if q.actual_resolution_time is not None]


def pick(count: int, after: date, pool: int, out: Path, suite: Path | None) -> int:
    """Pick resolved questions to backtest, most recently resolved first, and save them.

    A question whose list entry lacks its outcome or community forecast is fetched again in
    full before it's ruled out; after five such pages in a row without an outcome, the pick
    stops.

    Args:
        count: How many to pick.
        after: Only questions resolved after this day qualify.
        pool: How many candidates to look through.
        out: Where to write the picks.
        suite: Where to also write the gatecheck suite; None for no suite.

    Returns:
        The exit status: 0, or 1 when nothing qualified.
    """
    client = _client()
    candidates = asyncio.run(_candidates(client, after, pool))
    candidates.sort(key=lambda q: cast(datetime, q.actual_resolution_time), reverse=True)
    logger.info(f"{len(candidates)} resolved binary questions to consider")
    if candidates:
        logger.info(f"first in the list: {_describe(candidates[0])}")
    picks: list[dict[str, Any]]
    tasks: list[dict[str, Any]]
    skipped: Counter[str]
    picks, tasks, skipped, fetched, missing_in_a_row = [], [], Counter(), 0, 0
    for question in candidates:
        if len(picks) == count:
            break
        full, reason = question, why_not(question, after)
        if reason in (MISSING_FIELDS, NO_COMMUNITY):
            # The list view can leave these out; the question's own page has them.
            try:
                full = cast("BinaryQuestion", client.get_question_by_post_id(
                    cast(int, question.id_of_post)))
            except Exception as exc:  # one bad post shouldn't end the pick
                logger.warning(f"post {question.id_of_post}: {exc}")
                skipped["its page couldn't be fetched"] += 1
                continue
            fetched += 1
            if fetched == 1:
                logger.info(f"first page fetched: {_describe(full)}")
            reason = why_not(full, after)
            missing_in_a_row = missing_in_a_row + 1 if reason == MISSING_FIELDS else 0
            if missing_in_a_row == GIVE_UP_AFTER:
                logger.error(f"{GIVE_UP_AFTER} question pages in a row have no outcome; "
                             "stopping. A bot account's token only sees outcomes of questions "
                             "the bot forecast: set METACULUS_DATA_TOKEN to a personal "
                             f"account's token. {_raw_fields(full)}")
                skipped[cast(str, reason)] += 1  # MISSING_FIELDS
                break
        if reason:
            skipped[reason] += 1
            continue
        chosen = cast(dict[str, Any], choose(full, after))  # why_not was None just above
        picks.append(chosen)
        tasks.append(task_for(chosen, full))
    logger.info(f"picked {len(picks)}, after fetching {fetched} question pages")
    for reason, n in skipped.most_common():
        logger.info(f"  skipped {n}: {reason}")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"after": after.isoformat(), "lead_days": LEAD.days,
                               "picks": picks}, indent=2) + "\n", encoding="utf-8")
    if suite is not None:
        write_suite(tasks, suite)
    if len(picks) < count:
        logger.warning(f"only {len(picks)} of the {count} asked for qualified; "
                       "a larger --pool or an earlier --after finds more")
    return 0 if picks else 1


def suite_from(questions: Path, out: Path, limit: int | None) -> int:
    """Write the gatecheck suite for picked questions, fetching each one's text again.

    Args:
        questions: The picks file.
        out: Where to write the suite.
        limit: How many picks to use; None for all.

    Returns:
        The exit status, 0.
    """
    picks = json.loads(questions.read_text(encoding="utf-8"))["picks"][:limit]
    client = _client()
    tasks = []
    for p in picks:
        tasks.append(task_for(p, cast("BinaryQuestion", client.get_question_by_post_id(p["post_id"]))))
    write_suite(tasks, out)
    logger.info(f"wrote {len(tasks)} tasks -> {out}")
    return 0


FORECAST_COLUMNS = ["post_id", "url", "as_of", "outcome", "community", "sooth", "forecasts",
                    "brier", "community_brier", "error"]


def forecast_rows(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """One row per question from a run's results: what Sooth said, what happened, the scores.

    Args:
        results: The run report's results.

    Returns:
        The rows.
    """
    rows = []
    for r in results:
        item = json.loads(r.get("prompt") or "{}")
        grade: dict[str, Any] = next(
            (g for g in r.get("grades", []) if g.get("grader") == "probability"), {})
        m = grade.get("metrics") or {}
        try:
            forecasts = json.loads(r.get("output") or "{}").get("forecasts", [])
        except (ValueError, AttributeError):
            forecasts = []
        rows.append({
            "post_id": item.get("post_id"),
            "url": item.get("url"),
            "as_of": item.get("as_of"),
            "outcome": {1: "yes", 0: "no"}.get(cast(int, m.get("outcome")), ""),
            "community": m.get("ref_p", ""),
            "sooth": m.get("p", ""),
            "forecasts": " ".join(str(f) for f in forecasts),
            "brier": round(m["brier"], 4) if "brier" in m else "",
            "community_brier": round(m["ref_brier"], 4) if "ref_brier" in m else "",
            "error": r.get("error") or ("" if m else grade.get("detail", "")),
        })
    return rows


def _latest(run: str) -> Path | None:
    paths = sorted(glob.glob(run))
    return Path(paths[-1]) if paths else None


def baseline(run: str, out: Path, forecasts: Path | None = None) -> int:
    """A gatecheck baseline from a finished run's JSON report, without running it again.

    With `forecasts`, also writes every question's forecast and scores there as CSV.

    Args:
        run: The run report, or a pattern whose newest match is used.
        out: Where to write the baseline.
        forecasts: Where to write the CSV; None for none.

    Returns:
        The exit status: 0, or 1 when no report matches.
    """
    path = _latest(run)
    if path is None:
        logger.error(f"no run report matches {run}")
        return 1
    report = json.loads(path.read_text(encoding="utf-8"))
    snap = {}
    for row in report["summary"]:
        entry = {"pass_rate": row["pass_rate"], "mean_judge": row["mean_judge"]}
        if row.get("brier") is not None:
            entry["brier"] = row["brier"]
        snap[f"{row['suite']}::{row['model']}"] = entry
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(snap, indent=2) + "\n", encoding="utf-8")
    logger.info(f"saved baseline -> {out}")
    if forecasts is not None:
        import csv

        forecasts.parent.mkdir(parents=True, exist_ok=True)
        with open(forecasts, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=FORECAST_COLUMNS)
            writer.writeheader()
            writer.writerows(forecast_rows(report["results"]))
        logger.info(f"saved the forecasts -> {forecasts}")
    return 0


def main(argv: list[str] | None = None) -> int:
    """Run the `pick`, `suite` or `baseline` command.

    Args:
        argv: The arguments; None for `sys.argv`.

    Returns:
        The command's exit status.
    """
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    ap = argparse.ArgumentParser(prog="python -m evals.resolved", description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pick", help="choose resolved questions")
    p.add_argument("--count", type=int, default=60)
    p.add_argument("--after", default="2026-07-01", help="resolved after this day")
    p.add_argument("--pool", type=int, default=300, help="candidates to look through")
    p.add_argument("--out", default="evals/questions.json")
    p.add_argument("--suite", help="also write the gatecheck suite here")
    s = sub.add_parser("suite", help="write the suite for picked questions")
    s.add_argument("--questions", default="evals/questions.json")
    s.add_argument("--out", required=True)
    s.add_argument("--limit", type=int, default=None)
    b = sub.add_parser("baseline", help="save a run's scores as the baseline")
    b.add_argument("--run", required=True, help="the run's JSON report (a glob is fine)")
    b.add_argument("--out", default="evals/baseline.json")
    b.add_argument("--forecasts", help="also save each question's forecast and scores as CSV")
    args = ap.parse_args(argv)

    if args.cmd == "pick":
        return pick(args.count, date.fromisoformat(args.after), args.pool, Path(args.out),
                    Path(args.suite) if args.suite else None)
    if args.cmd == "suite":
        return suite_from(Path(args.questions), Path(args.out), args.limit)
    return baseline(args.run, Path(args.out), Path(args.forecasts) if args.forecasts else None)


if __name__ == "__main__":
    sys.exit(main())
