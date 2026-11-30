# Copyright Advanced Micro Devices, Inc.
#
# SPDX-License-Identifier: MIT

"""What a structural run checked, as a record rather than as prose.

Routing and behavioral both leave an artifact behind: one JSON file per run
under ``.skillscope/runs/``, holding a record per case, which is what lets a
result be rendered, aggregated, and compared against the run before it.
Structural left nothing. Its checkers returned ``list[str]`` of finished
sentences and returned ``[]`` on success, so a passing run recorded nothing at
all and a failing one recorded only prose.

The missing piece was never the file -- ``cli._write_report`` has always been
willing -- it was that the checks had no names. A check existed only as a code
path, so nothing could say which ones ran, which passed, or which never ran.
:data:`CHECKS` is that list of names, and it comes first: a report cannot say a
check did not run unless the check was nameable before the run started.

Three statuses, and the third is the one the old prose could not express:

  * ``passed`` -- the check ran and found nothing wrong.
  * ``failed`` -- the check ran and found something. This is everything the
    old `list[str]` carried, and the sentence is kept verbatim in `message`.
  * ``incomplete`` -- the check could not produce a trustworthy answer, which
    is a different thing from finding nothing. A ``SKILL.md`` that cannot be
    read leaves every other check for that skill unanswerable; an external URL
    check nobody asked for was never made. Without this status the two look
    exactly like a pass, which is the one way a green run can lie.

Deliberately absent: severity. Skillscope is a gate -- a check passes or it
does not -- and a severity scale invites arguing about the threshold instead
of fixing the finding.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import asdict, dataclass

PASSED = "passed"
FAILED = "failed"
INCOMPLETE = "incomplete"

STATUSES = (PASSED, FAILED, INCOMPLETE)

# Scopes. A check is asked once per skill, or once of the repository.
SKILL = "skill"
REPO = "repo"


@dataclass(frozen=True)
class Check:
    """One nameable structural check."""

    id: str
    scope: str
    # The bar, as a short sentence. It is what a passing record says, and the
    # label the markdown table uses, so the two cannot describe the same check
    # differently.
    title: str


@dataclass(frozen=True)
class CheckResult:
    """What one check found, for one skill or for the repository."""

    check: str
    skill: str | None
    status: str
    # The sentence the check already produced, kept word for word. A reader on
    # stderr sees exactly what they saw before this record existed.
    message: str
    file: str | None = None
    line: int | None = None


# Every check this harness makes, in the order a report lists them. Adding a
# check means adding it here first: `summarize` refuses an id it does not know,
# so a checker that invents one fails the run rather than quietly reporting an
# unnamed finding.
CHECKS: tuple[Check, ...] = (
    # -- skill folders: skillscope/structure.py --------------------------
    Check("skill.file_readable", SKILL, "SKILL.md can be read"),
    Check(
        "skill.frontmatter_present",
        SKILL,
        "SKILL.md opens with a `---` frontmatter block",
    ),
    Check("skill.frontmatter_valid", SKILL, "frontmatter parses as YAML"),
    Check("skill.frontmatter_mapping", SKILL, "frontmatter is a YAML mapping"),
    Check("skill.name_present", SKILL, "frontmatter declares a `name`"),
    Check("skill.name_length", SKILL, "`name` is within the length the format allows"),
    Check("skill.name_pattern", SKILL, "`name` is lowercase-with-hyphens"),
    Check("skill.name_not_reserved", SKILL, "`name` carries no reserved substring"),
    Check("skill.name_matches_folder", SKILL, "`name` matches the folder it is in"),
    Check("skill.description_present", SKILL, "frontmatter declares a `description`"),
    Check(
        "skill.description_length",
        SKILL,
        "`description` is within the length the format allows",
    ),
    Check("skill.body_length", SKILL, "body is within the line count the format allows"),
    Check(
        "skill.required_file_present",
        SKILL,
        "every file this repo requires of a skill is present",
    ),
    Check("skill.required_file_readable", SKILL, "every required file can be read"),
    Check(
        "skill.required_section_present",
        SKILL,
        "every required `##` section is present",
    ),
    Check(
        "skill.required_section_not_empty",
        SKILL,
        "every required `##` section has something under it",
    ),
    Check("repo.skills_found", REPO, "the skill globs matched at least one skill"),
    # -- datasets: skillscope/datasets.py --------------------------------
    Check("dataset.present", SKILL, "the skill ships the eval dataset this repo asks for"),
    Check("dataset.json_valid", SKILL, "the dataset parses as JSON"),
    Check("dataset.schema", SKILL, "the dataset matches the evaluation schema"),
    Check("dataset.case_ids_unique", REPO, "no case id is used twice in the repo"),
    Check("dataset.workspace_exists", SKILL, "every case's `workspace` names a directory"),
    Check(
        "dataset.tier0_positive",
        SKILL,
        "the dataset meets this repo's bar for triggering cases",
    ),
    Check(
        "dataset.tier0_negative",
        SKILL,
        "the dataset meets this repo's bar for non-triggering cases",
    ),
    Check("dataset.machine_plan", SKILL, "evals/machine.yml describes a runnable job"),
    Check(
        "dataset.machine_prerequisites",
        SKILL,
        "every prerequisite has a command for every platform the skill runs on",
    ),
    # -- references: skillscope/references.py ----------------------------
    Check(
        "reference.internal_target",
        SKILL,
        "every relative link resolves to a file in the repo",
    ),
    Check("reference.internal_anchor", SKILL, "every heading anchor resolves to a heading"),
    # Repo-wide: one URL is usually written in several skills, so a record
    # filed under one of them would blame it for everybody's link rot.
    Check("reference.external_url", REPO, "every external URL answered"),
)

BY_ID: dict[str, Check] = {check.id: check for check in CHECKS}

# Where a check sorts in a report. Registry order, which groups them the way
# the run makes them -- folders, then datasets, then references.
_ORDER = {check.id: index for index, check in enumerate(CHECKS)}


def failed(results: Iterable[CheckResult]) -> list[str]:
    """The messages of the failing records, which is what stderr has always shown.

    The bridge between a record and the ``list[str]`` every caller used to get.
    """
    return [result.message for result in results if result.status == FAILED]


def passed_message(check_id: str, skill: str | None) -> str:
    """What a record says when the check found nothing wrong."""
    title = BY_ID[check_id].title
    return f"{skill}: {title}." if skill else f"{title}."


def not_requested(check_id: str, why: str) -> CheckResult:
    """A repo-wide record for a check this run was never asked to make.

    One record rather than one per skill. "Nobody asked for this" is a fact
    about the run, and repeating it under every skill would bury the findings
    that are facts about a skill.
    """
    return CheckResult(
        check=check_id,
        skill=None,
        status=INCOMPLETE,
        message=f"{BY_ID[check_id].title}: not requested. {why}",
    )


def fill(
    found: Iterable[CheckResult], expected: Iterable[tuple[str, str | None]]
) -> list[CheckResult]:
    """`found`, plus a ``passed`` record for every expected pair nothing reported on.

    `expected` is the ``(check id, skill)`` pairs this run was supposed to
    cover, which only the caller knows: a dataset check applies to a skill that
    ships a dataset and not to one that does not.

    This is what lets a checker stay as it is -- emitting a record only when it
    has something to say -- while the run as a whole still accounts for every
    check it made. A pair that already carries a record is left alone, so a
    check reported ``incomplete`` is never also reported as having passed.
    """
    results = list(found)
    covered = {(result.check, result.skill) for result in results}
    for check_id, skill in expected:
        if (check_id, skill) in covered:
            continue
        covered.add((check_id, skill))
        results.append(
            CheckResult(
                check=check_id,
                skill=skill,
                status=PASSED,
                message=passed_message(check_id, skill),
            )
        )
    return results


def ordered(results: Iterable[CheckResult]) -> list[CheckResult]:
    """Records in a stable order, so two runs of the same repo diff cleanly."""
    return sorted(
        results,
        key=lambda r: (_ORDER.get(r.check, len(_ORDER)), r.skill or "", r.file or "", r.line or 0),
    )


def summarize(results: Iterable[CheckResult], meta: dict) -> dict:
    """The artifact a structural run leaves behind.

    Shaped like routing's and behavioral's: `meta`, `totals`, the per-subject
    breakdowns, and then every record.
    """
    records = ordered(results)
    unknown = sorted({r.check for r in records if r.check not in BY_ID})
    if unknown:
        # A programming error, caught here rather than shipped: a report whose
        # check ids do not match the registry cannot be compared against the
        # run before it, which is the whole point of recording ids.
        raise ValueError(f"unknown check id(s): {', '.join(unknown)}")
    bad = sorted({r.status for r in records if r.status not in STATUSES})
    if bad:
        raise ValueError(f"unknown status(es): {', '.join(bad)}")

    by_check: dict[str, dict] = {}
    for check in CHECKS:
        subset = [r for r in records if r.check == check.id]
        if not subset:
            continue
        by_check[check.id] = _counts(subset) | {"scope": check.scope, "title": check.title}

    per_skill: dict[str, dict] = {}
    for skill in sorted({r.skill for r in records if r.skill}):
        per_skill[skill] = _counts([r for r in records if r.skill == skill])

    return {
        "meta": meta,
        "totals": _counts(records)
        | {
            # How many of the named checks this run has anything to say about.
            # Reported beside the registry's size so a run that skipped a whole
            # group is visible without counting rows.
            "checks_recorded": len(by_check),
            "checks_known": len(CHECKS),
            "skills": len(per_skill),
        },
        "by_check": by_check,
        "per_skill": per_skill,
        # `cases`, the same key routing, behavioral and staleness use, so a
        # reader finds the per-item list in the same place in all four.
        #
        # What is under it is not the same thing, and the counts are not
        # comparable across modes: a graded case is one prompt put to an
        # agent, where one of these is one check against one skill, and a
        # repo of eighteen skills has four hundred of them. `totals` is
        # where that is said -- `records`, `checks_recorded`, `checks_known`
        # -- so the number a reader quotes comes from a field that names
        # what it counted.
        "cases": [asdict(record) for record in records],
    }


def _counts(records: list[CheckResult]) -> dict:
    return {
        "records": len(records),
        PASSED: sum(1 for r in records if r.status == PASSED),
        FAILED: sum(1 for r in records if r.status == FAILED),
        INCOMPLETE: sum(1 for r in records if r.status == INCOMPLETE),
    }


def render_markdown(summary: dict) -> str:
    """The step-summary half of the report."""
    totals = summary["totals"]
    meta = summary["meta"]
    verdict = "FAILED" if totals[FAILED] else "OK"
    lines = [
        # Named the way routing, behavioral and staleness name theirs. All
        # four append to the same GitHub step summary, so they read as one
        # family there -- which is worth more than the heading reading well
        # on its own.
        "## Skill structural",
        "",
        f"**{verdict} -- {totals[PASSED]}/{totals['records']} checks passed** across "
        f"{totals['skills']} skill(s), with {totals[FAILED]} failed and "
        f"{totals[INCOMPLETE]} not completed.",
        "",
        f"Repo: `{meta.get('root', '')}`  skills: "
        f"{', '.join(f'`{glob}`' for glob in meta.get('skill_globs', ()))}",
        "",
    ]

    failures = [r for r in summary["cases"] if r["status"] == FAILED]
    if failures:
        lines += [
            "### Failed",
            "",
            "| Check | Skill | Where | What |",
            "| --- | --- | --- | --- |",
        ]
        lines += [
            f"| `{_cell(r['check'])}` | {_cell(r['skill'] or '--')} | {_cell(_where(r))} "
            f"| {_cell(r['message'])} |"
            for r in failures
        ]
        lines.append("")

    # Listed, not merely counted. A check that could not be made is the thing
    # a reader would otherwise mistake for a pass, so it has to be as visible
    # as a failure is.
    unfinished = [r for r in summary["cases"] if r["status"] == INCOMPLETE]
    if unfinished:
        lines += [
            "### Not completed",
            "",
            "| Check | Skill | Why |",
            "| --- | --- | --- |",
        ]
        lines += [
            f"| `{_cell(r['check'])}` | {_cell(r['skill'] or '--')} | {_cell(r['message'])} |"
            for r in unfinished
        ]
        lines.append("")

    lines += [
        "### Every check",
        "",
        "| Check | Scope | Passed | Failed | Not completed |",
        "| --- | --- | --- | --- | --- |",
    ]
    lines += [
        f"| `{_cell(check_id)}` | {_cell(counts['scope'])} | {counts[PASSED]} | "
        f"{counts[FAILED]} | {counts[INCOMPLETE]} |"
        for check_id, counts in summary["by_check"].items()
    ]
    lines.append("")
    return "\n".join(lines)


def _where(record: dict) -> str:
    if not record["file"]:
        return "--"
    if record["line"]:
        return f"`{record['file']}:{record['line']}`"
    return f"`{record['file']}`"


def _cell(text: str) -> str:
    """One record's text, safe to put in a table cell.

    Every column goes through this, not only the message. A path or a skill
    folder may legally hold a `|` on Linux, and one unescaped pipe adds a
    column to that row alone -- GFM then truncates the row to the header's
    width and the message is the column that falls off the end, which is
    the one a reader needed.
    """
    return text.replace("|", "\\|").replace("\r", " ").replace("\n", " ")
