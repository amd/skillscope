# Copyright Advanced Micro Devices, Inc.
#
# SPDX-License-Identifier: MIT

"""Per-skill eval datasets: discovery, parsing, and structural checks.

Every skill owns one dataset at ``<skill>/evals/evals.json``, holding an
``evaluations`` array. Each evaluation is a user prompt, a yes/no answer to
"should this skill fire?", and -- when the answer is yes -- what should be
true once it has::

    {
      "id": "epyc-vllm-zentorch",
      "skill_should_trigger": true,
      "prompt": "Serve Llama 3.1 8B with zentorch."
    }

A skill may ship a second dataset in the same format at
``<skill>/evals/extended_evals.json``. It is optional, it carries no coverage
requirement of its own -- the tier-0 bar below is counted over ``evals.json``
alone -- and whether it runs at all is the caller's decision
(``extended=True`` here, ``--extended`` on the runner). It is where a product
repo keeps the prompts it wants graded in its own CI without every consumer of
its skills paying for them.

There are two graded commands to satisfy:

  * **routing** -- the skills a workflow lists are installed side by side and
    only the trigger decision is graded ("did the right skill fire, and only
    then?"). Every evaluation of a listed skill runs here.
  * **behavioral** -- just this skill is installed, the run goes to completion,
    and ``expected_behavior`` / ``unexpected_behavior`` / ``logs_contain`` /
    ``files_exist`` are graded ("once it fired, did it do the job?"). Only a
    triggering evaluation can run here, and only if it asserts something.

One prompt graded by both is the point: a routing prompt that nothing grades
is a prompt nobody maintains, and a behavioral test that re-asserts routing
with a substring match is a worse version of a check this module already
models as a field.

``staleness`` adds no third thing to write. It grades the behavioral cases
above a second time with the skill withheld, which makes it a check on this
dataset as much as on the skill: a case that passes either way is not
evidence about the skill, whether because the skill stopped mattering or
because the case was never evidence in the first place.

``skill_should_trigger: false`` makes the evaluation routing-only. No skill
loads for it, so there is no behavioral phase to hang an assertion or a staged
workspace off, and those fields are rejected rather than silently ignored:
such an evaluation is an ``id``, a ``prompt``, the flag, and maybe a ``note``.

The folder is the identity, so no evaluation names a skill;
``serving-llms-on-epyc/evals/evals.json`` is about ``serving-llms-on-epyc``
and ``skill_should_trigger`` refers to it. A prompt that should trigger a
*different* skill belongs in that skill's dataset: routing installs those
skills side by side, so it is the same assertion either way, and filing it
under the neighbour keeps ``false`` meaning "nothing fires".

Prompt categories are derived rather than declared, because the flag and the
file a prompt lives in already carry the distinction:

  * ``skill_should_trigger: true``               -> ``positive``
  * ``false`` in a skill's own dataset           -> ``near_miss`` (its owner
    wrote it precisely because it sits close to that skill)
  * an evaluation in the shared pool             -> ``unrelated`` (belongs to
    no skill's domain)

Stdlib only, apart from ``evals/machine.yml``: reading it imports PyYAML
lazily, so a module importing this one does not pay for it. A behavioral run
reads it for each skill's prerequisites, so PyYAML is a dependency.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from . import checks, config
from .checks import CheckResult

PACKAGE_DIR = Path(__file__).resolve().parent

# One dataset per skill, beside the skill it describes.
DATASET_RELPATH = Path("evals") / "evals.json"
# The optional second dataset: same format, no coverage bar, only run when the
# caller asks for it.
EXTENDED_DATASET_RELPATH = Path("evals") / "extended_evals.json"
HOOKS_RELPATH = Path("evals") / "hooks.py"
MACHINE_RELPATH = Path("evals") / "machine.yml"

# Prompts that belong to no skill's domain: ordinary programming work and
# general questions. They are the "unrelated" control group for every skill at
# once, and they are shipped with the harness rather than written per repo
# because nothing in them is specific to a product.
SHARED_NEGATIVES = PACKAGE_DIR / "data" / "negatives.json"

# What a new skill copies to start.
TEMPLATE = PACKAGE_DIR / "data" / "TEMPLATE.json"

# Tier 0, the bar every skill clears before it can ship. Cheap to meet by
# default (five prompts, no hardware, no assertions) and enforced structurally
# so a thin dataset fails without spending a single token. The numbers live on
# the config rather than here, because a repo adopting this harness over a
# catalogue that predates it needs to lower them and ratchet them back up; see
# `min_positive` on `config.Config` for why the command line is the only place
# that decision can be made.

# A dataset is one array of evaluations, and every evaluation answers the
# routing question outright rather than leaving it to be inferred.
EVALUATIONS_KEY = "evaluations"
TRIGGER_KEY = "skill_should_trigger"

# `additionalProperties: false`, by hand. A mistyped key would otherwise be
# silently dropped, quietly turning an expectation into no expectation at all.
#
# The two shapes take different fields, and the difference is not a style
# choice. An evaluation with `skill_should_trigger: false` is graded on exactly
# one thing -- that nothing fired -- and no skill is ever loaded for it, so
# there is no behavioral phase to hang an assertion or a staged workspace off.
# Those are a prompt and nothing more.
TRIGGER_CASE_KEYS = {
    "id",
    "prompt",
    TRIGGER_KEY,
    "expected_behavior",
    "unexpected_behavior",
    "logs_contain",
    "files_exist",
    "workspace",
    "note",
}
NO_TRIGGER_CASE_KEYS = {"id", "prompt", TRIGGER_KEY, "note"}

DATASET_KEYS = {EVALUATIONS_KEY, "comment"}

# JSON has no comments, so `note` is the sanctioned place for one. The runner
# ignores it; without it owners annotate fields that are not free text.
_STRING_LISTS = ("expected_behavior", "unexpected_behavior", "logs_contain", "files_exist")


@dataclass
class Case:
    """One prompt and everything that should be true after the agent sees it."""

    id: str
    prompt: str
    # The skill whose dataset this came from; None for the shared pool.
    skill: str | None
    skill_should_trigger: bool
    expected_behavior: list[str] = field(default_factory=list)
    unexpected_behavior: list[str] = field(default_factory=list)
    logs_contain: list[str] = field(default_factory=list)
    files_exist: list[str] = field(default_factory=list)
    # Directory (relative to the skill root) whose contents seed the workspace.
    workspace: str | None = None
    note: str = ""
    # Came from `evals/extended_evals.json` rather than the required dataset,
    # so it does not count towards our requirements bar and only runs when asked for.
    extended: bool = False

    @property
    def expect_skill(self) -> str | None:
        """The skill that must activate, or None when nothing should.

        Derived, never written down: the owning folder names the skill and
        `skill_should_trigger` says whether it should fire.
        """
        return self.skill if self.skill_should_trigger else None

    @property
    def category(self) -> str:
        """Reporting bucket, derived from the flag and the source file.

        Kept out of the file format on purpose: an owner who has to classify a
        prompt will eventually classify one wrong, and every input needed to
        do it correctly is already here.
        """
        if self.skill_should_trigger:
            return "positive"
        return "near_miss" if self.skill else "unrelated"

    @property
    def has_behavior(self) -> bool:
        """Whether this case grades anything beyond the routing decision."""
        return bool(
            self.expected_behavior
            or self.unexpected_behavior
            or self.logs_contain
            or self.files_exist
        )


def skill_path(skill: str) -> Path:
    """The folder holding `skill`, in the repo under test."""
    return config.active().skill_path(skill)


def dataset_path(skill: str) -> Path:
    return skill_path(skill) / DATASET_RELPATH


def extended_dataset_path(skill: str) -> Path:
    return skill_path(skill) / EXTENDED_DATASET_RELPATH


def hooks_path(skill: str) -> Path:
    return skill_path(skill) / HOOKS_RELPATH


def machine_path(skill: str) -> Path:
    return skill_path(skill) / MACHINE_RELPATH


def declared_skills() -> list[str]:
    """Every skill the repo under test declares, in or out of a routing run.

    This is the set the structural checks cover, and the set behavioral runs are
    planned over. Which of them compete in a routing run is a separate, and
    much smaller, question: see ``config.Config.routing_set``.
    """
    return sorted(config.active().skills)


def skills_with_datasets() -> list[str]:
    """Skills that ship an eval dataset (and so can be run or gated on)."""
    return [skill for skill in declared_skills() if dataset_path(skill).is_file()]


def routing_cases(
    skills: list[str] | tuple[str, ...],
    errors: list[CheckResult] | None = None,
    *,
    extended: bool = False,
) -> list[Case]:
    """Every prompt a routing run over `skills` grades.

    Their own datasets, pooled, plus the shared pool. Pooling is where the
    coverage comes from: a positive case for skill Y is an implicit negative
    for skill X, so N owners each writing about their own domain produce
    N-squared routing coverage without coordinating. A skill outside the list
    contributes nothing here, because it is not in the room -- neither to win
    a prompt of its own nor to lose one to a neighbour.
    """
    cases: list[Case] = []
    for skill in skills:
        if dataset_path(skill).is_file():
            cases.extend(load_dataset(skill, errors, extended=extended))
    cases.extend(load_shared_negatives(errors))
    return cases


def _relative(path: Path) -> str:
    """`path` as the repo sees it, for a record's ``file``.

    Absolute for the shared pool, which ships inside this package rather than
    inside the repo under test -- that is where it really is, and pretending
    otherwise would point a reader at a file their repo does not have.
    """
    try:
        return path.resolve().relative_to(config.active().root.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


# Why a dataset file was not read in full. Recorded where it is known -- in
# the parser -- because several checks are questions about the whole corpus
# and cannot be answered from part of it, and only the parser can say whether
# a part is what it got. Inferring this from "a schema complaint exists" is
# wrong in both directions: a complaint about an unknown top-level key drops
# nothing, and a file that never parsed as JSON drops everything without
# producing a per-case complaint at all.
@dataclass(frozen=True)
class UnreadFile:
    """One file this run did not get to the end of, and what that cost.

    `why` is the site's own sentence rather than a label looked up later.
    The four ways a dataset goes unread are not the same event -- a file
    that is not JSON, a top level that is not an object, an `evaluations`
    key that is not an array, and an entry the schema rejected -- and a
    record that described all of them as "an evaluation ... was dropped"
    would be false about three of them.

    `schema_unknown` is separate because only the first of those four
    leaves the schema unanswered. The other three *are* the schema's
    answer: the complaint beside this is what the check found.
    """

    source: Path
    why: str
    schema_unknown: bool = False


Unread = dict[str | None, list[UnreadFile]]


def _unread(
    seen: Unread | None,
    skill: str | None,
    source: Path,
    why: str,
    *,
    schema_unknown: bool = False,
) -> None:
    """Note that `source` was not read in full, and what that leaves unknown.

    Called only where content went unread. A file offering no evaluations at
    all -- an empty array, or no `evaluations` key -- is read in full: nought
    offered and nought parsed is the whole of it, and withdrawing a check over
    it would report a corpus as incomplete because part of it is empty.
    """
    if seen is not None:
        seen.setdefault(skill, []).append(UnreadFile(source, why, schema_unknown))


def _schema_record(skill: str | None, source: Path) -> Callable[[str], CheckResult]:
    """A factory turning one schema complaint about `source` into a record.

    The eighteen places that find a malformed evaluation are all one check
    asked of one file, so they share an id and differ only in the sentence.
    Handed down rather than rebuilt at each site, so none of them can forget
    which file it is reading.
    """
    file = _relative(source)

    def record(message: str) -> CheckResult:
        return CheckResult("dataset.schema", skill, checks.FAILED, message, file=file)

    return record


def _parse_case(
    entry: object,
    skill: str | None,
    label: str,
    errors: list[CheckResult],
    record: Callable[[str], CheckResult],
    extended: bool = False,
) -> Case | None:
    """Turn one array element into a Case, appending any problems found.

    `record` turns one of those problems into the schema record the report
    keeps. It is handed in rather than built here because the file a case came
    from, and the skill that owns it, are what the caller knows.
    """
    if not isinstance(entry, dict):
        errors.append(record(f"{label} must be an object."))
        return None

    should_trigger = entry.get(TRIGGER_KEY)
    if not isinstance(should_trigger, bool):
        errors.append(record(
            f"{label} needs `{TRIGGER_KEY}`: true if this prompt should activate "
            "the skill that owns this file, false if no skill should fire at all."
        ))
        return None

    if skill is None and should_trigger:
        errors.append(record(
            f"{label}: the shared pool belongs to no skill, so every evaluation "
            f"in it needs `{TRIGGER_KEY}: false`. A prompt that should trigger a "
            "skill belongs in that skill's dataset."
        ))
        return None

    allowed = TRIGGER_CASE_KEYS if should_trigger else NO_TRIGGER_CASE_KEYS
    unknown = set(entry) - allowed
    # Called out separately from a plain typo: these are real fields on the
    # wrong kind of evaluation, and the reason they are rejected is worth saying.
    misplaced = sorted(unknown & (TRIGGER_CASE_KEYS - NO_TRIGGER_CASE_KEYS))
    if misplaced:
        errors.append(record(
            f"{label} uses {', '.join(f'`{k}`' for k in misplaced)}, which only "
            f"apply when `{TRIGGER_KEY}` is true. An evaluation expecting nothing "
            "to fire is graded on that alone -- no skill is ever loaded for it, "
            "so there is no behavioral phase to assert anything about."
        ))
    unknown = sorted(unknown - set(misplaced))
    if unknown:
        errors.append(record(
            f"{label} has unknown key(s): {', '.join(unknown)}. "
            f"Allowed here: {', '.join(sorted(allowed))}."
        ))

    case_id = entry.get("id")
    if not isinstance(case_id, str) or not case_id.strip():
        errors.append(record(f"{label} is missing a non-empty string `id`."))
        return None
    case_id = case_id.strip()

    prompt = entry.get("prompt")
    if not isinstance(prompt, str) or not prompt.strip():
        errors.append(record(f"{label} (`{case_id}`) is missing a non-empty string `prompt`."))
        return None

    lists: dict[str, list[str]] = {}
    for key in _STRING_LISTS:
        value = entry.get(key, [])
        if not isinstance(value, list) or not all(
            isinstance(item, str) and item.strip() for item in value
        ):
            errors.append(record(
                f"{label} (`{case_id}`): `{key}` must be an array of non-empty strings."
            ))
            return None
        lists[key] = [item.strip() for item in value]

    workspace = entry.get("workspace")
    if workspace is not None and (not isinstance(workspace, str) or not workspace.strip()):
        errors.append(record(f"{label} (`{case_id}`): `workspace` must be a directory path."))
        return None

    note = entry.get("note", "")
    if not isinstance(note, str):
        errors.append(record(f"{label} (`{case_id}`): `note` must be a string."))
        return None

    return Case(
        id=case_id,
        prompt=prompt.strip(),
        skill=skill,
        skill_should_trigger=should_trigger,
        expected_behavior=lists["expected_behavior"],
        unexpected_behavior=lists["unexpected_behavior"],
        logs_contain=lists["logs_contain"],
        files_exist=lists["files_exist"],
        workspace=workspace.strip() if isinstance(workspace, str) else None,
        note=note,
        extended=extended,
    )


def _parse_cases(
    payload: object,
    skill: str | None,
    source: Path,
    errors: list[CheckResult],
    extended: bool = False,
    unread: Unread | None = None,
) -> list[Case]:
    """Turn one parsed dataset file into cases, appending any problems found.

    `unread` collects the files this did not get through, which is a different
    fact from the complaints in `errors`: a file can be complained about and
    still be read in full, and a file can be read in part without any one
    entry being named. Checks over the whole corpus -- every case's workspace,
    every id in the repo -- depend on the former, so somebody has to say which
    happened, and here is the only place that knows.
    """
    where = source.name
    record = _schema_record(skill, source)

    if not isinstance(payload, dict):
        errors.append(
            record(f"{where}: top level must be an object with an `{EVALUATIONS_KEY}` array.")
        )
        # The top level may well have held the evaluations; in this shape
        # there is no way to tell. Unlike an absent `evaluations` key, this
        # is not a file known to offer none.
        _unread(
            unread,
            skill,
            source,
            "the file's top level is not an object, so no case in it was read",
        )
        return []

    unknown = sorted(set(payload) - DATASET_KEYS)
    if unknown:
        # Deliberately not `_unread`. A stray top-level key is a complaint
        # about the file and costs no evaluation: every one of them is still
        # read, and the checks over them are still answerable.
        errors.append(record(f"{where}: unknown top-level key(s): {', '.join(unknown)}."))

    raw = payload.get(EVALUATIONS_KEY)
    if raw is None or (isinstance(raw, list) and not raw):
        # No evaluations offered. A finding, but not an incomplete read:
        # nought offered and nought parsed is the whole of the file, and the
        # checks over a corpus can still answer for the part that is here.
        # An absent key and an empty array say the same thing, so they are
        # treated the same way.
        errors.append(record(f"{where}: `{EVALUATIONS_KEY}` must be a non-empty array."))
        return []
    if not isinstance(raw, list):
        # Something is under the key and it is not a list, so whatever it
        # holds went unread.
        errors.append(record(f"{where}: `{EVALUATIONS_KEY}` must be a non-empty array."))
        _unread(
            unread,
            skill,
            source,
            f"`{EVALUATIONS_KEY}` is not an array, so no case in it was read",
        )
        return []

    cases: list[Case] = []
    for index, entry in enumerate(raw):
        case = _parse_case(
            entry, skill, f"{where}: {EVALUATIONS_KEY}[{index}]", errors, record, extended
        )
        if case is not None:
            cases.append(case)
    if len(cases) != len(raw):
        # An entry the schema rejected is dropped before its `workspace` and
        # its `id` are read, so the checks over those have not seen the file.
        _unread(
            unread,
            skill,
            source,
            "an evaluation did not match the schema and was dropped, so not "
            "every case was read",
        )
    return cases


def _read_dataset(
    skill: str,
    path: Path,
    collected: list[CheckResult],
    extended: bool,
    unread: Unread | None = None,
) -> list[Case]:
    """Parse one dataset file, reporting a read or JSON problem as an error."""
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        collected.append(
            CheckResult(
                "dataset.json_valid",
                skill,
                checks.FAILED,
                f"{skill}/{path.name}: invalid JSON: {exc}",
                file=_relative(path),
                # The decoder knows exactly where it gave up, and a reader
                # with a line number does not have to find it again.
                line=exc.lineno,
            )
        )
        _unread(
            unread,
            skill,
            path,
            "the file is not valid JSON, so no case in it was read",
            schema_unknown=True,
        )
        return []
    return _parse_cases(payload, skill, path, collected, extended, unread)


def load_dataset(
    skill: str,
    errors: list[CheckResult] | None = None,
    *,
    extended: bool = False,
    unread: Unread | None = None,
) -> list[Case]:
    """Cases for one skill. Raises SystemExit on error unless collecting.

    The required dataset always, plus ``evals/extended_evals.json`` when
    `extended` and the skill ships one. An absent extended dataset is the
    common case and not a problem: the file is optional by design.
    """
    collected: list[CheckResult] = [] if errors is None else errors
    path = dataset_path(skill)
    if not path.is_file():
        collected.append(
            CheckResult(
                "dataset.present",
                skill,
                checks.FAILED,
                f"{skill}: missing {DATASET_RELPATH.as_posix()}.",
                file=_relative(path),
            )
        )
        cases: list[Case] = []
    else:
        cases = _read_dataset(skill, path, collected, False, unread)

    if extended:
        extra = extended_dataset_path(skill)
        if extra.is_file():
            cases.extend(_read_dataset(skill, extra, collected, True, unread))

    if errors is None and collected:
        raise SystemExit("error: " + "\n       ".join(r.message for r in collected))
    return cases


def load_shared_negatives(
    errors: list[CheckResult] | None = None, *, unread: Unread | None = None
) -> list[Case]:
    """The repo-wide `unrelated` control group."""
    collected: list[CheckResult] = [] if errors is None else errors
    if not SHARED_NEGATIVES.is_file():
        return []
    try:
        payload = json.loads(SHARED_NEGATIVES.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        collected.append(
            CheckResult(
                "dataset.json_valid",
                None,
                checks.FAILED,
                f"{SHARED_NEGATIVES.name}: invalid JSON: {exc}",
                file=_relative(SHARED_NEGATIVES),
                line=exc.lineno,
            )
        )
        _unread(
            unread,
            None,
            SHARED_NEGATIVES,
            "the file is not valid JSON, so no case in it was read",
            schema_unknown=True,
        )
        payload = None
    cases = (
        _parse_cases(payload, None, SHARED_NEGATIVES, collected, unread=unread)
        if payload is not None
        else []
    )

    if errors is None and collected:
        raise SystemExit("error: " + "\n       ".join(r.message for r in collected))
    return cases


def load_all_cases(
    errors: list[CheckResult] | None = None, *, extended: bool = False
) -> list[Case]:
    """Every case in the repo: each skill's dataset plus the shared pool.

    What the structural checks survey. A routing run grades a subset of it
    -- the listed skills' prompts, see ``routing_cases`` -- but every prompt
    in the repo has to be well-formed whether or not it is in the room.
    """
    cases: list[Case] = []
    for skill in skills_with_datasets():
        cases.extend(load_dataset(skill, errors, extended=extended))
    cases.extend(load_shared_negatives(errors))
    return cases


def duplicate_ids(cases: list[Case]) -> list[str]:
    """Case ids used more than once. Ids are repo-wide because routing pools them."""
    return sorted(cid for cid, count in Counter(c.id for c in cases).items() if count > 1)


def filter_cases(cases: list[Case], only: str) -> list[Case]:
    """Narrow `cases` to a comma-separated list of case ids or skill names."""
    if not only.strip():
        return cases
    wanted = {token.strip() for token in only.split(",") if token.strip()}
    selected = [case for case in cases if case.id in wanted or case.skill in wanted]
    if not selected:
        raise SystemExit(f"error: --only '{only}' matched no cases")
    return selected


def structural_errors(skills: list[str] | None = None) -> list[str]:
    """Every structural problem across every dataset, as human-readable strings.

    Run by CI before any tokens are spent, so a malformed dataset fails in
    seconds rather than halfway through a paid run.

    Given `skills`, only those skills' datasets are read, plus the shared pool
    that every run draws on. That is the scope a graded run gates on: a run
    asked for one skill has nothing to say about a neighbour's dataset, and
    failing on it would leave the skill under test ungradeable until somebody
    else's file is fixed. The repo-wide answer is what ``skillscope
    structural`` is for, and it is the check CI gates a merge on.
    """
    return checks.failed(structural_results(skills))


def structural_results(skills: list[str] | None = None) -> list[CheckResult]:
    """A record for every dataset check this run made, passed or not.

    Scoped like :func:`structural_errors`, which is now the failing half of
    this. A check is recorded against the skill whose dataset it read, so two
    runs can be compared skill by skill rather than sentence by sentence.
    """
    cfg = config.active()
    errors: list[CheckResult] = []
    scope = declared_skills() if skills is None else sorted(set(skills))
    cases: list[Case] = []
    # Which skills the per-dataset checks actually apply to. A skill with no
    # dataset is answered by `dataset.present` alone -- recording the rest as
    # passed would say a file that is not there is well-formed.
    shipped = [skill for skill in scope if dataset_path(skill).is_file()]
    unread: Unread = {}
    for skill in shipped:
        cases.extend(load_dataset(skill, errors, extended=True, unread=unread))
    cases.extend(load_shared_negatives(errors, unread=unread))

    for case_id in duplicate_ids(cases):
        errors.append(
            CheckResult(
                "dataset.case_ids_unique",
                None,
                checks.FAILED,
                f"duplicate case id `{case_id}`. Ids are repo-wide because routing "
                "pools every skill's cases into one run.",
            )
        )

    for case in cases:
        # Only reachable for a triggering evaluation, which is the only kind
        # that owns a skill and the only kind allowed to stage anything.
        if case.workspace and case.skill:
            if not (skill_path(case.skill) / case.workspace).is_dir():
                errors.append(
                    CheckResult(
                        "dataset.workspace_exists",
                        case.skill,
                        checks.FAILED,
                        f"case `{case.id}`: `workspace` points at "
                        f"`{case.skill}/{case.workspace}`, which is not a directory.",
                        # The file the case was read from. `dataset_path`
                        # always names `evals.json`, so an extended case's
                        # failure pointed a reader at a file that does not
                        # contain it -- the same property the unread-file
                        # record already gets right.
                        file=_relative(
                            extended_dataset_path(case.skill)
                            if case.extended
                            else dataset_path(case.skill)
                        ),
                    )
                )

    # A skill that ships only `evals/extended_evals.json` is never parsed:
    # the per-dataset checks are asked of skills that ship the required
    # file, and that is the set this reads. Its ids therefore never enter
    # the pool, so the repo-wide uniqueness check is answering over a
    # corpus it did not read -- and a duplicate living in such a file was
    # recorded as "no case id is used twice in the repo".
    #
    # Withdrawn rather than read. Reading it would be a different run from
    # the one `origin/main` makes, and what this change owes is an honest
    # account of the run as it is.
    for skill in scope:
        if skill not in shipped and extended_dataset_path(skill).is_file():
            _unread(
                unread,
                skill,
                extended_dataset_path(skill),
                "the skill ships no `evals/evals.json`, so this run does not "
                "read its extended dataset either",
            )
    errors.extend(_unread_results(shipped, unread, repo_wide=skills is None))

    for skill in scope:
        errors.extend(
            tier0_results(skill, [c for c in cases if c.skill == skill and not c.extended])
        )
        errors.extend(_machine_results(skill))

    required = bool(cfg.min_positive or cfg.min_negative)
    expected: list[tuple[str, str | None]] = []
    for skill in scope:
        expected.append(("dataset.machine_plan", skill))
        expected.append(("dataset.machine_prerequisites", skill))
    for skill in shipped:
        expected.append(("dataset.json_valid", skill))
        expected.append(("dataset.schema", skill))
        expected.append(("dataset.workspace_exists", skill))
    # The skills that ship one, whatever the bar. A skill without a dataset
    # needs no pair either way: with the bar on, `tier0_results` records the
    # absence as a failure itself, and with the bar off it is not a finding
    # at all -- a pair there would have `fill` record "the skill ships the
    # eval dataset this repo asks for" about a file that is not there, in a
    # repo that asks for no such file.
    expected += [("dataset.present", skill) for skill in shipped]
    if required:
        expected += [("dataset.tier0_positive", skill) for skill in scope]
        expected += [("dataset.tier0_negative", skill) for skill in scope]
    # Repo-wide, and only on a repo-wide run. A scoped gate loads the
    # skills it is about to install and nothing else, so it cannot say an id
    # is used once in the repo -- the rest of the corpus was never read, and
    # `_unread_results` has nothing to withdraw because nothing tried. A
    # duplicate *within* the scope is still reported: that record is emitted
    # whether or not the pair is expected. `structure._repo_results` scopes
    # `repo.skills_found` out the same way.
    if skills is None:
        expected.append(("dataset.case_ids_unique", None))

    found = checks.fill(errors, expected)
    if not required:
        # The bar is off, so these were never asked. A repo adopting the
        # structural checks before it has written a dataset needs that to read
        # as "not asked", not as a coverage bar it quietly met.
        why = (
            "This repo sets no `--min-positive` or `--min-negative`, so skills "
            "are not required to ship `evals/evals.json`. The ones that do are "
            "still recorded."
        )
        found += [
            checks.not_requested("dataset.present", why),
            checks.not_requested("dataset.tier0_positive", why),
            checks.not_requested("dataset.tier0_negative", why),
        ]
    return found


def _unread_results(
    shipped: list[str], unread: Unread, *, repo_wide: bool
) -> list[CheckResult]:
    """What a dataset the parser did not get through leaves unanswered.

    `unread` is what the parse itself recorded, file by file, rather than an
    inference drawn from the complaints beside it. The two are not the same
    fact. A complaint about an unknown top-level key costs no evaluation, so
    every case in that file was still read and every check over them is still
    answerable; a file that never parsed as JSON costs all of them without
    naming one. Reading the complaints instead got both of those backwards.

    Three checks are questions about a corpus rather than about a line:

      * `dataset.schema` -- unanswerable only when the JSON never loaded.
        There was no document, so nothing in it matched or failed to match.
        Where the JSON did load, the schema *was* checked, and the complaints
        are the answer.
      * `dataset.workspace_exists` -- unanswerable when any case was dropped.
        A rejected evaluation is discarded before its `workspace` is read, so
        a dataset with one bad entry and one missing workspace directory used
        to report the directory check as passed: a real defect, reported
        clean.
      * `dataset.case_ids_unique` -- repo-wide, and the only one of the three
        that a *neighbour's* unread file can withdraw. Ids are pooled across
        every skill, so a corpus missing one file cannot say an id in it is
        used once.
    """
    records: list[CheckResult] = []
    for skill in shipped:
        unfinished = unread.get(skill, [])
        if not unfinished:
            continue
        first = unfinished[0]
        where = _relative(first.source)
        if any(entry.schema_unknown for entry in unfinished):
            entry = next(e for e in unfinished if e.schema_unknown)
            records.append(
                CheckResult(
                    "dataset.schema",
                    skill,
                    checks.INCOMPLETE,
                    f"{_relative(entry.source)}: not checked -- the file is not "
                    "valid JSON, so there was no document to match against the "
                    "schema.",
                    file=_relative(entry.source),
                )
            )
        records.append(
            CheckResult(
                "dataset.workspace_exists",
                skill,
                checks.INCOMPLETE,
                f"{where}: not checked -- {first.why}.",
                file=where,
            )
        )

    if unread and repo_wide:
        # Repo-wide, and only when the run is. Ids are pooled across every
        # skill, so this is an assertion about the whole catalogue; a scoped
        # run never loads the rest of it and has no business making one.
        missing = sorted(
            _relative(entry.source) for entries in unread.values() for entry in entries
        )
        records.append(
            CheckResult(
                "dataset.case_ids_unique",
                None,
                checks.INCOMPLETE,
                "not checked -- ids are pooled across the repo, and "
                f"{len(missing)} file(s) were not read in full: "
                f"{', '.join(missing)}.",
            )
        )
    return records


def _machine_results(skill: str) -> list[CheckResult]:
    """Whether this skill's ``evals/machine.yml`` would schedule a runnable job.

    A malformed one would schedule a job onto a pool with no runners, which
    hangs rather than failing. Surfaced here, where it costs seconds.
    """
    where = _relative(machine_path(skill))
    try:
        plan = machine_plan(skill)
    except SystemExit as exc:
        return [
            CheckResult(
                "dataset.machine_plan",
                skill,
                checks.FAILED,
                str(exc).removeprefix("error: "),
                file=where,
            ),
            CheckResult(
                "dataset.machine_prerequisites",
                skill,
                checks.INCOMPLETE,
                f"{where}: not checked -- the machine plan could not be read.",
                file=where,
            ),
        ]

    # Here rather than at run time for the same reason: a prerequisite that
    # cannot be parsed, or has no command for a platform the skill runs on,
    # would otherwise surface as every case of the skill failing, after paying
    # for the runner.
    try:
        declared = machine_prerequisites(skill)
    except SystemExit as exc:
        return [
            CheckResult(
                "dataset.machine_prerequisites",
                skill,
                checks.FAILED,
                str(exc).removeprefix("error: "),
                file=where,
            )
        ]
    return [
        CheckResult("dataset.machine_prerequisites", skill, checks.FAILED, gap, file=where)
        for gap in _prerequisite_gaps(skill, plan, declared)
    ]


def tier0_errors(skill: str, cases: list[Case]) -> list[str]:
    """Whether `skill` meets this repo's coverage bar, as strings.

    The failing half of :func:`tier0_results`.
    """
    return checks.failed(tier0_results(skill, cases))


def tier0_results(skill: str, cases: list[Case]) -> list[CheckResult]:
    """Whether `skill` meets this repo's coverage bar.

    Counted over the required dataset alone (evals.json). The bar is
    `min_positive` and `min_negative` on the active config, which only the
    command line sets; both at zero is a repo saying datasets are not required
    of it yet, and then a skill without one is not a finding.
    """
    cfg = config.active()
    required = cfg.min_positive or cfg.min_negative
    where = _relative(dataset_path(skill))

    if not dataset_path(skill).is_file():
        if not required:
            return []
        return [
            CheckResult(
                "dataset.present",
                skill,
                checks.FAILED,
                f"{skill}: no eval dataset. Every skill needs "
                f"`{DATASET_RELPATH.as_posix()}` in its folder with at least "
                f"{cfg.min_positive} evaluations where `{TRIGGER_KEY}` is true "
                f"and {cfg.min_negative} where it is false. "
                "Copy the template from `skillscope template` to start.",
                file=where,
            ),
            # Nothing to count, so the two coverage checks were not made. A
            # skill with no dataset must not read as one that met the bar.
            *(
                CheckResult(
                    check,
                    skill,
                    checks.INCOMPLETE,
                    f"{skill}: not checked -- there is no "
                    f"`{DATASET_RELPATH.as_posix()}` to count.",
                    file=where,
                )
                for check in ("dataset.tier0_positive", "dataset.tier0_negative")
            ),
        ]

    # A dataset that exists is still read against the bar, whatever the bar is.
    # A repo that has turned the requirement off has said it does not yet
    # expect every skill to ship one, not that the ones that do may be empty.
    errors: list[CheckResult] = []
    positive = sum(1 for c in cases if c.skill_should_trigger)
    negative = len(cases) - positive
    if positive < cfg.min_positive:
        errors.append(
            CheckResult(
                "dataset.tier0_positive",
                skill,
                checks.FAILED,
                f"{skill}: {positive} evaluation(s) with `{TRIGGER_KEY}: true`; "
                f"this repo asks for at least {cfg.min_positive}. Add prompts a "
                "real user would type.",
                file=where,
            )
        )
    if negative < cfg.min_negative:
        errors.append(
            CheckResult(
                "dataset.tier0_negative",
                skill,
                checks.FAILED,
                f"{skill}: {negative} evaluation(s) with `{TRIGGER_KEY}: false`; "
                f"this repo asks for at least {cfg.min_negative}. Add prompts "
                "close to this skill's domain that should NOT trigger it.",
                file=where,
            )
        )
    return errors


MACHINE_KEYS = {"os", "labels", "sandbox", "prerequisites"}

PREREQUISITE_KEYS = {"name", "check", "install", "env"}
# Keys a per-OS command may use, matched against the platform a step runs on.
# A container is always `linux`, whatever the host is.
COMMAND_PLATFORMS = ("linux", "windows", "macos")
# The only variables an `env` value may name. Anything else would be read from
# whichever process applied the prerequisite, and that differs between the
# host and a container -- the same declaration would mean two things.
PREREQUISITE_INPUTS = ("SKILL_SOURCE_DIR", "SKILL_CACHE_DIR")
_ENV_INPUT = re.compile(
    r"\$\{(?:" + "|".join(map(re.escape, PREREQUISITE_INPUTS)) + r")\}"
)
# Variables a prerequisite may not set, by prefix or name, and no others: the
# ones the agent's harness and its model client read for their own
# configuration (`IS_SANDBOX` is the Claude CLI's). A harness sets some of
# them itself, and on the host its value wins over a prerequisite's, so a
# declared one would be dropped; the rest come from the runner, and a
# declared one would replace the runner's. Copilot's other credentials,
# `GH_TOKEN` and `GITHUB_TOKEN`, are not reserved, though the same holds for
# them: a skill's own tools may need them, and the docs say what setting one
# does.
# `PATH` is replaced rather than extended: the CLI is already resolved by the
# time the agent starts, so a replacement leaves everything it spawns with
# only that directory. Windows environment names are case-insensitive, so
# `path` is the same variable.
_RESERVED_ENV = re.compile(
    r"^(?:ANTHROPIC_|CLAUDE_|COPILOT_)|^IS_SANDBOX$|^PATH$", re.IGNORECASE
)
# A name a process environment can hold on every platform. `fullmatch`,
# because `$` also matches before a trailing newline: `"FOO\n"` would
# otherwise pass, and the error next to the check says it cannot.
_ENV_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
# `machine.yml`'s `os` labels as `COMMAND_PLATFORMS`.
_OS_PLATFORM = {"linux": "linux", "windows": "windows", "macos": "macos"}


@dataclass(frozen=True)
class Prerequisite:
    """Something a skill's behavioral cases need, and how to provide it.

    `check` and `install` map a platform from `COMMAND_PLATFORMS` -- or `"*"`
    for every platform -- to an argv. `env` is what the agent needs set to
    use the prerequisite once it is installed, with `${SKILL_SOURCE_DIR}` and
    `${SKILL_CACHE_DIR}` still unexpanded: what they expand to depends on
    where the prerequisite is applied.
    """

    name: str
    check: dict[str, list[str]]
    install: dict[str, list[str]]
    env: dict[str, str] = field(default_factory=dict)

    def command(self, step: str, platform: str) -> list[str] | None:
        """The argv for `step` on `platform`, or None if none applies there."""
        commands = getattr(self, step)
        return commands.get(platform) or commands.get("*")

# Keys this file used to hold, and what to do instead. `runner_type` named a
# hardware class that a second file had to map onto runner labels; `labels`
# names the labels directly, so there is no mapping to keep in step. That is a
# change of model rather than a rename, so the old key cannot be translated
# here -- only explained, because "unknown key" sends the reader to the schema
# to work out on their own that the key was replaced and by what.
RETIRED_MACHINE_KEYS = {
    "runner_type": (
        "replaced by `labels`, which names the runner labels the work needs "
        "rather than a hardware class something else has to resolve. A skill "
        "that asked for `runner_type: instinct` now says, for example, "
        "`labels: [mi300x]`"
    ),
}


def _read_machine(skill: str) -> dict:
    """The raw ``evals/machine.yml`` for `skill`, or ``{}`` when it has none.

    PyYAML is imported here rather than at module scope, so importing this
    module stays cheap for everything that never reads a machine.yml.
    """
    path = machine_path(skill)
    if not path.is_file():
        return {}
    import yaml  # noqa: PLC0415 -- importing this module stays cheap

    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        # Same treatment as bad YAML: the file is there and says nothing usable.
        raise SystemExit(f"error: {path} could not be read: {exc}") from None
    # Any exception, not only YAMLError: PyYAML rejects some input with
    # ValueError, AttributeError or KeyError (a tag whose value it cannot
    # construct, such as `!!timestamp x`), and deep nesting raises
    # RecursionError. `safe_load` of a string does nothing else that can fail.
    try:
        data = yaml.safe_load(text) or {}
    except Exception as exc:  # noqa: BLE001 -- every rejection is the file's
        # As SystemExit, which every per-skill handler turns into that skill's
        # failure; a parser exception would end the whole command instead.
        raise SystemExit(f"error: {path} is not valid YAML: {exc}") from None
    if not isinstance(data, dict):
        raise SystemExit(f"error: {path} must be a YAML mapping.")
    return data


def _string_list(path: Path, key: str, value: object) -> list[str]:
    if (
        not isinstance(value, list)
        or not value
        or not all(isinstance(item, str) and item.strip() for item in value)
    ):
        raise SystemExit(
            f"error: {path}: `{key}` must be a non-empty list of strings; "
            f"got {value!r}."
        )
    return [item.strip() for item in value]


def machine_plan(skill: str) -> dict:
    """What kind of machine `skill`'s behavioral cases need.

    An absent ``evals/machine.yml`` is the common case: the everyday runners,
    on the platforms the repo runs on by default. A skill ships one to drop a
    platform it cannot support (``os``), to ask for a runner label its work
    requires (``labels``), or to name a compose file for the sandbox its cases
    need (``sandbox``, read by ``--engine claude-code``)::

        os: [Linux]
        labels: [mi300x]
        sandbox: compose.yaml

    ``sandbox`` is how a skill that must reach the network to pull a model, or
    that needs a device bound in, opts out of the default no-network container
    instead of every skill paying for what one of them needs.

    Labels rather than a class name, because a class name has to be defined
    somewhere and that somewhere is a second file to keep in step. A label is
    the thing GitHub actually matches a runner on, so a skill saying `mi300x`
    says everything: it lands on a pool carrying that label, and if no pool
    does, that is visible as a queued job rather than hidden behind a mapping
    that quietly resolved to nothing.

    What follows from asking for hardware -- which base labels to start from,
    which pull-request label rations the pool, which environment holds its
    credentials -- is the repo's business and comes from the workflow, not from
    here. Returns ``{os, labels}``, raising SystemExit on a malformed file so
    CI stops at planning. ``prerequisites``, the fourth key, is read by
    `machine_prerequisites`.
    """
    path = machine_path(skill)
    data = _read_machine(skill)

    unknown = sorted(set(data) - MACHINE_KEYS, key=str)
    if unknown:
        retired = [key for key in unknown if key in RETIRED_MACHINE_KEYS]
        detail = "".join(
            f"\n  `{key}` is {RETIRED_MACHINE_KEYS[key]}." for key in retired
        )
        raise SystemExit(
            f"error: {path}: unknown key(s): {', '.join(map(str, unknown))}. "
            f"A machine.yml holds only {', '.join(sorted(MACHINE_KEYS))}."
            f"{detail}"
        )

    platforms = (
        _string_list(path, "os", data["os"])
        if "os" in data
        else list(config.active().behavior_os)
    )
    labels = _string_list(path, "labels", data["labels"]) if "labels" in data else []
    return {"os": platforms, "labels": labels}


def _argv(path: Path, where: str, value: object) -> list[str]:
    """An argv as written. Not stripped: `sh -c` bodies keep their newlines."""
    if (
        not isinstance(value, list)
        or not value
        or not all(isinstance(item, str) and item for item in value)
        or not value[0].strip()
    ):
        raise SystemExit(
            f"error: {path}: `{where}` must be a non-empty list of strings; "
            f"got {value!r}."
        )
    return list(value)


def _command(path: Path, where: str, value: object) -> dict[str, list[str]]:
    """An argv, or a mapping from platform to argv, as `{platform: argv}`."""
    if isinstance(value, list):
        return {"*": _argv(path, where, value)}
    if isinstance(value, dict) and value:
        unknown = sorted(set(value) - set(COMMAND_PLATFORMS), key=str)
        if unknown:
            raise SystemExit(
                f"error: {path}: `{where}` names unknown platform(s): "
                f"{', '.join(map(str, unknown))}. Use "
                f"{', '.join(COMMAND_PLATFORMS)}."
            )
        return {
            platform: _argv(path, f"{where}.{platform}", argv)
            for platform, argv in value.items()
        }
    raise SystemExit(
        f"error: {path}: `{where}` must be a command (a list of strings) or a "
        f"mapping from platform to command; got {value!r}."
    )


def _prerequisite_env(path: Path, where: str, value: object) -> dict[str, str]:
    if not isinstance(value, dict) or not all(
        isinstance(k, str) and k and isinstance(v, str) for k, v in value.items()
    ):
        raise SystemExit(
            f"error: {path}: `{where}` must map variable names to strings; "
            f"got {value!r}."
        )
    seen: set[str] = set()
    for name, text in value.items():
        if not _ENV_NAME.fullmatch(name) or "\0" in text:
            raise SystemExit(
                f"error: {path}: `{where}` has an entry that cannot be set in a "
                f"process environment: {name!r}. Names are letters, digits and "
                "underscores, not starting with a digit; values hold no NUL."
            )
        # Distinct to YAML and to Linux, one variable on Windows: which value
        # the agent got would depend on the host. After the name check, so
        # only ASCII names are folded.
        if name.upper() in seen:
            raise SystemExit(
                f"error: {path}: `{where}` sets {name!r} twice, in different "
                "case. Each variable is set once."
            )
        seen.add(name.upper())
        # Upper-cased for the same reason `_RESERVED_ENV` ignores case: on
        # Windows `skill_cache_dir` is the same variable.
        if name.upper() in PREREQUISITE_INPUTS:
            raise SystemExit(
                f"error: {path}: `{where}.{name}` names an input skillscope sets "
                "for the steps itself; a prerequisite may not override it."
            )
        if _RESERVED_ENV.search(name):
            if name.upper() == "PATH":
                why = (
                    "replaces PATH rather than extending it, so the agent and "
                    "everything it starts would see only that value, and a "
                    "prerequisite may not set it."
                )
            else:
                why = (
                    "is reserved for the agent's harness and model client, "
                    "and a prerequisite may not set it."
                )
            raise SystemExit(f"error: {path}: `{where}.{name}` {why}")
        if "$" in _ENV_INPUT.sub("", text):
            raise SystemExit(
                f"error: {path}: `{where}.{name}` uses `$` other than in "
                f"{' or '.join('${' + n + '}' for n in PREREQUISITE_INPUTS)}. "
                "Nothing else is expanded: any other variable would be read "
                "from whichever process applies the prerequisite, which is not "
                "the same one on every engine, and a value replaces the "
                "variable rather than extending it."
            )
    return dict(value)


def _prerequisite_gaps(
    skill: str, plan: dict, declared: list[Prerequisite]
) -> list[str]:
    """Each platform the skill runs on that a prerequisite has no command for.

    An `os` label that is not a platform is reported too. Skipping it let
    `os: [Liunx]` satisfy the check without a command for any real platform.
    """
    gaps: list[str] = []
    if not declared:
        return gaps
    for label in plan["os"]:
        platform = _OS_PLATFORM.get(label.lower())
        if platform is None:
            gaps.append(
                f"{machine_path(skill)}: `os` names {label!r}, which is not "
                "linux, windows, or macos. A prerequisite's command for it "
                "cannot be checked. Use one of those, or drop the label."
            )
            continue
        for item in declared:
            missing = [
                step for step in ("check", "install") if item.command(step, platform) is None
            ]
            if missing:
                gaps.append(
                    f"{machine_path(skill)}: prerequisite `{item.name}` has no "
                    f"{' or '.join(missing)} command for {label}, which this "
                    "skill runs on. Add one, or narrow `os`."
                )
    return gaps


def machine_prerequisites(skill: str) -> list[Prerequisite]:
    """What `skill`'s behavioral cases need provided before they run.

    Declared in ``evals/machine.yml`` and applied by every engine, each where
    its agent runs -- once per skill on the host, in each case's container
    under ``claude-code``. One declaration rather than a hook per engine, so
    the two cannot drift apart::

        prerequisites:
          - name: trace-decoder
            check: [python3, -c, "import rocprof_trace_decoder"]
            install: [sh, install-decoder.sh]
            env:
              PYTHONPATH: "${SKILL_CACHE_DIR}/decoder/python"

    Returns ``[]`` for a skill that declares none, and raises SystemExit on a
    malformed declaration so the structural check stops it.
    """
    path = machine_path(skill)
    data = _read_machine(skill)
    if "prerequisites" not in data:
        return []
    declared = data["prerequisites"]
    # Present but null -- every item commented out -- is a mistake, not "none".
    if not isinstance(declared, list) or not declared:
        raise SystemExit(
            f"error: {path}: `prerequisites` must be a non-empty list; "
            f"got {declared!r}."
        )

    found: list[Prerequisite] = []
    for index, entry in enumerate(declared):
        where = f"prerequisites[{index}]"
        if not isinstance(entry, dict):
            raise SystemExit(f"error: {path}: `{where}` must be a mapping.")
        unknown = sorted(set(entry) - PREREQUISITE_KEYS, key=str)
        missing = sorted({"name", "check", "install"} - set(entry))
        if unknown or missing:
            raise SystemExit(
                f"error: {path}: `{where}` "
                + (f"has unknown key(s): {', '.join(map(str, unknown))}. " if unknown else "")
                + (f"is missing {', '.join(missing)}. " if missing else "")
                + "A prerequisite has `name`, `check` and `install`, and "
                "optionally `env`."
            )
        name = entry["name"]
        if not isinstance(name, str) or not name.strip():
            raise SystemExit(f"error: {path}: `{where}.name` must be a non-empty string.")
        if any(p.name == name.strip() for p in found):
            raise SystemExit(f"error: {path}: prerequisite `{name}` is declared twice.")
        check = _command(path, f"{where}.check", entry["check"])
        install = _command(path, f"{where}.install", entry["install"])
        env = _prerequisite_env(path, f"{where}.env", entry.get("env", {}))
        # Which of two values the agent got would depend on which
        # prerequisites the environment already had, and the log would not
        # say. Compared case-insensitively, as Windows names are.
        for variable in env:
            earlier = next(
                (p.name for p in found if variable.upper() in map(str.upper, p.env)),
                None,
            )
            if earlier is not None:
                raise SystemExit(
                    f"error: {path}: `{where}.env.{variable}` is also set by "
                    f"prerequisite `{earlier}`. Each variable is set by one "
                    "prerequisite."
                )
        found.append(
            Prerequisite(
                name=name.strip(),
                check=check,
                install=install,
                env=env,
            )
        )
    return found
