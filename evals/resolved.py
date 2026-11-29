"""Pick resolved Metaculus questions for Sooth's backtest, and write them as a gatecheck suite.

    python -m evals.resolved pick  --count 60 --out evals/questions.json --suite build/sooth-resolved.yaml
    python -m evals.resolved suite --questions evals/questions.json --out build/sooth-resolved.yaml
    python -m evals.resolved baseline --run build/results/run-*.json --out evals/baseline.json

`pick` chooses yes/no questions that resolved after a start date, most recently resolved
first. Each gets an as-of day a week after it opened: Sooth forecasts it as of that day,
and its news research only sees headlines published before it. A question qualifies when
it was still open on its as-of day, resolved at least two days later, had 20 or more
forecasters, and has the community's forecast for that day, which the suite carries as the
reference to beat. The picks file keeps each question's outcome and community forecast,
but not its text, which stays on Metaculus: `suite` fetches the text again for each run.

`baseline` saves a finished run's scores in the form `gatecheck gate` compares against.

`pick` and `suite` need METACULUS_TOKEN.
"""

import argparse
import asyncio
import glob
import json
import logging
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import yaml

SUITE = "sooth-resolved"
TARGET = "python:evals.forecast:forecast_one"
LEAD = timedelta(days=7)       # the as-of day comes a week after the question opened
MARGIN = timedelta(days=2)     # and the outcome must still be at least two days away then
MIN_FORECASTERS = 20

logger = logging.getLogger("evals.resolved")


def as_of_day(opened: datetime) -> date:
    return (opened + LEAD).date()


def _midnight(day: date) -> datetime:
    return datetime(day.year, day.month, day.day, tzinfo=timezone.utc)


def choose(question, after: date) -> dict | None:
    """The pick for a resolved question, or None when it can't be backtested fairly.

    `question` is a forecasting-tools BinaryQuestion whose API JSON holds the community
    forecast's history.
    """
    outcome = question.resolution_string
    if outcome not in ("yes", "no"):
        return None  # annulled or ambiguous
    opened, resolved = question.open_time, question.actual_resolution_time
    if opened is None or resolved is None or resolved.date() <= after:
        return None
    day = as_of_day(opened)
    start = _midnight(day)
    if start + MARGIN > resolved:
        return None  # resolved too soon after the as-of day
    if question.close_time is not None and start >= question.close_time:
        return None  # already closed to forecasts by then
    if (question.num_forecasters or 0) < MIN_FORECASTERS:
        return None
    try:
        community = question.get_cp_at_time(start)
    except (KeyError, TypeError, ValueError):
        community = None
    if community is None:
        return None
    return {
        "post_id": question.id_of_post,
        "question_id": question.id_of_question,
        "url": question.page_url or f"https://www.metaculus.com/questions/{question.id_of_post}/",
        "title": question.question_text,
        "opened": opened.isoformat(),
        "as_of": day.isoformat(),
        "resolved": resolved.isoformat(),
        "outcome": outcome,
        "community": round(float(community), 4),
    }


def task_for(pick: dict, question) -> dict:
    """One gatecheck task: the question as the bot sees it, graded against its outcome."""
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


def write_suite(tasks: list[dict], path: Path) -> None:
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


def _client():
    from forecasting_tools import MetaculusClient

    return MetaculusClient()


def _detail(client, question):
    """The question with its full community-forecast history (the list view may lack it)."""
    try:
        if question.get_cp_at_time(_midnight(as_of_day(question.open_time))) is not None:
            return question
    except (KeyError, TypeError, ValueError, AttributeError):
        pass
    return client.get_question_by_post_id(question.id_of_post)


async def _candidates(client, after: date, pool: int) -> list:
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
    return [q for q in found if q.actual_resolution_time is not None]


def pick(count: int, after: date, pool: int, out: Path, suite: Path | None) -> int:
    client = _client()
    candidates = asyncio.run(_candidates(client, after, pool))
    candidates.sort(key=lambda q: q.actual_resolution_time, reverse=True)
    logger.info(f"{len(candidates)} resolved binary questions to consider")
    picks, tasks, reasons = [], [], {"fetched": 0, "skipped": 0}
    for question in candidates:
        if len(picks) == count:
            break
        if question.resolution_string not in ("yes", "no") or question.open_time is None:
            reasons["skipped"] += 1
            continue
        try:
            full = _detail(client, question)
        except Exception as exc:  # one bad post shouldn't end the pick
            logger.warning(f"post {question.id_of_post}: {exc}")
            continue
        reasons["fetched"] += full is not question
        chosen = choose(full, after)
        if chosen is None:
            reasons["skipped"] += 1
            continue
        picks.append(chosen)
        tasks.append(task_for(chosen, full))
    logger.info(f"picked {len(picks)} ({reasons['skipped']} skipped, "
                f"{reasons['fetched']} fetched for their history)")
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
    picks = json.loads(questions.read_text(encoding="utf-8"))["picks"][:limit]
    client = _client()
    tasks = []
    for p in picks:
        tasks.append(task_for(p, client.get_question_by_post_id(p["post_id"])))
    write_suite(tasks, out)
    logger.info(f"wrote {len(tasks)} tasks -> {out}")
    return 0


def baseline(run: str, out: Path) -> int:
    """A gatecheck baseline from a finished run's JSON report, without running it again."""
    paths = sorted(glob.glob(run))
    if not paths:
        logger.error(f"no run report matches {run}")
        return 1
    summary = json.loads(Path(paths[-1]).read_text(encoding="utf-8"))["summary"]
    snap = {}
    for row in summary:
        entry = {"pass_rate": row["pass_rate"], "mean_judge": row["mean_judge"]}
        if row.get("brier") is not None:
            entry["brier"] = row["brier"]
        snap[f"{row['suite']}::{row['model']}"] = entry
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(snap, indent=2) + "\n", encoding="utf-8")
    logger.info(f"saved baseline -> {out}")
    return 0


def main(argv=None) -> int:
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
    args = ap.parse_args(argv)

    if args.cmd == "pick":
        return pick(args.count, date.fromisoformat(args.after), args.pool, Path(args.out),
                    Path(args.suite) if args.suite else None)
    if args.cmd == "suite":
        return suite_from(Path(args.questions), Path(args.out), args.limit)
    return baseline(args.run, Path(args.out))


if __name__ == "__main__":
    sys.exit(main())
