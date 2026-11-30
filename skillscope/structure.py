# Copyright Advanced Micro Devices, Inc.
#
# SPDX-License-Identifier: MIT

"""Whether a skill's own folder is in shape, before anything is graded.

The standardized Agent Skills format is small: a folder, a ``SKILL.md``, and a
frontmatter block naming the skill and describing when to use it. Small does
not mean safe. A ``name`` that disagrees with the folder, a ``description``
that never got written, a frontmatter block that is not valid YAML -- each one
either stops the skill loading or stops it being found, and each one is
invisible until an agent quietly does not use it.

So these rules are checked where they cost nothing:

  * ``SKILL.md`` exists, opens with a ``---`` frontmatter block, and that block
    is a YAML mapping.
  * ``name`` is a non-empty lowercase-with-hyphens string of at most
    :data:`MAX_NAME_LENGTH` characters, carries neither reserved substring, and
    matches the folder it is in.
  * ``description`` is a non-empty string of at most
    :data:`MAX_DESCRIPTION_LENGTH` characters.
  * the body is at most :data:`MAX_BODY_LINES` lines.

Then whatever else the repo requires of every skill, which is a policy rather
than a format and so arrives as configuration: ``skill_files`` names files each
skill must ship beside its ``SKILL.md``, and ``skill_sections`` names the
``##`` headings each of those markdown files must have something under. A repo
with a governance card asks for one that way::

    --skill-files skill-card.md --skill-sections Description,Owner,License

Nothing here reads a repo-wide manifest. Which skills a repo publishes, and
where it lists them, is that repo's business; a harness that also had opinions
about it would be a second place to update every time a skill ships.
"""

from __future__ import annotations

import re
from pathlib import Path

from . import checks, config, references
from .checks import CheckResult

SKILL_FILE = "SKILL.md"

# The format's own bar, asked of every skill in every repo.
FORMAT_CHECKS = (
    "skill.file_readable",
    "skill.frontmatter_present",
    "skill.frontmatter_valid",
    "skill.frontmatter_mapping",
    "skill.name_present",
    "skill.name_length",
    "skill.name_pattern",
    "skill.name_not_reserved",
    "skill.name_matches_folder",
    "skill.description_present",
    "skill.description_length",
    "skill.body_length",
)

# What a repo additionally asks of a skill, which is policy rather than format
# and so is only made when the repo has configured it.
FILE_CHECKS = ("skill.required_file_present", "skill.required_file_readable")
SECTION_CHECKS = ("skill.required_section_present", "skill.required_section_not_empty")

# The three frontmatter checks in the order one run makes them: a block has to
# be found before it can be parsed, and parsed before it can be a mapping. The
# order is what says which of them a later failure already answered -- YAML
# that will not parse was nonetheless found, so `frontmatter_present` passed.
FRONTMATTER_CHAIN = (
    "skill.frontmatter_present",
    "skill.frontmatter_valid",
    "skill.frontmatter_mapping",
)

# Limits from the standardized Agent Skills format. A description is read for
# every prompt, in competition with every other skill's, so the ceiling is the
# format's rather than one repo's taste.
MAX_NAME_LENGTH = 64
MAX_DESCRIPTION_LENGTH = 1024

# Past this, a body is reference material rather than instructions, and an
# agent reads it in full every time the skill loads. Sibling files linked from
# SKILL.md are read only when they are needed.
MAX_BODY_LINES = 500

# Names an agent runtime reserves for itself.
RESERVED_NAME_SUBSTRINGS = ("anthropic", "claude")

_NAME = re.compile(r"^[a-z0-9]+(-[a-z0-9]+)*$")
_FRONTMATTER = re.compile(
    r"\A---\r?\n(?P<frontmatter>.*?)\r?\n---\r?\n?(?P<body>.*)\Z", re.DOTALL
)
_SECTION = re.compile(r"^##\s+(?P<title>.+?)\s*$")


def errors(skills: list[str] | None = None) -> list[str]:
    """Every structural problem with every skill folder in the repo.

    Given `skills`, only those folders. Otherwise the survey is repo-wide, and
    finding no skill at all is itself the finding.

    The failing half of :func:`results`, as the sentences this has always
    returned. Kept because it is what a gate wants: a caller about to refuse
    to spend tokens needs the findings, not the record of what else was fine.
    """
    return checks.failed(results(skills))


def results(skills: list[str] | None = None) -> list[CheckResult]:
    """A record for every folder check this run made, passed or not.

    Given `skills`, only those folders. Otherwise the survey is repo-wide, and
    finding no skill at all is itself the finding.
    """
    cfg = config.active()
    scope = sorted(cfg.skills if skills is None else set(skills))
    found: list[CheckResult] = []
    for skill in scope:
        found.extend(skill_results(skill))
    if skills is None:
        found.extend(_repo_results(cfg))

    expected = [(check, skill) for skill in scope for check in _asked_of_skills(cfg)]
    return checks.fill(found, expected) + _unrequested(cfg)


def _repo_results(cfg: config.Config) -> list[CheckResult]:
    """Whether the globs found a repo to check at all."""
    if cfg.skills:
        return [_result("repo.skills_found", None, checks.PASSED)]
    if cfg.doc_globs:
        # Asked to check a repo's own prose, so a repo with no skills is not
        # the finding it otherwise is -- but nor did this check pass, and
        # saying it did would report an empty skills tree as a clean one.
        return [
            _result(
                "repo.skills_found",
                None,
                checks.INCOMPLETE,
                f"no skill found under {', '.join(cfg.skill_globs)} in {cfg.root}, "
                "and --docs was given: this run is gated on the repo's prose "
                "rather than on its skills.",
            )
        ]
    # A directory the globs matched that holds no SKILL.md is simply not a
    # skill, and saying so for every one of them would be noise. Matching
    # none of them is different: the run graded nothing and reported that
    # as a pass, which is the one way a green check here can lie about a
    # repo. A run given --docs still has prose to check, and a repo that
    # keeps prose and no skills is entitled to check it.
    #
    # Suggesting a glob to a caller who just passed one would be
    # suggesting the glob that found nothing.
    example = (
        ", such as 'skills/*'"
        if cfg.skill_globs == config.default_skill_globs(cfg.root)
        else ""
    )
    return [
        _result(
            "repo.skills_found",
            None,
            checks.FAILED,
            f"no skill found under {', '.join(cfg.skill_globs)} in {cfg.root}. "
            f"A skill is a directory holding a {SKILL_FILE}, and --skills-dir "
            f"names those directories rather than the one above them{example}.",
        )
    ]


def _asked_of_skills(cfg: config.Config) -> tuple[str, ...]:
    """The checks this repo's configuration makes of every skill.

    The format's bar always; a repo's own policy only where the repo stated
    one. A check nobody configured is recorded once, repo-wide, by
    :func:`_unrequested` -- not as a pass under every skill.
    """
    found = list(FORMAT_CHECKS)
    if cfg.skill_files:
        found.append("skill.required_file_present")
        # Looking for `##` sections is the only reason this harness opens a
        # required file. A repo that names no sections never opens one, so
        # whether it can be read is a question nobody asked -- recorded once
        # repo-wide by `_unrequested`, not as a pass under every skill.
        if cfg.skill_sections:
            found.append("skill.required_file_readable")
            found += list(SECTION_CHECKS)
    return tuple(found)


def _unrequested(cfg: config.Config) -> list[CheckResult]:
    """One record per check this repo's configuration never asked for."""
    found: list[CheckResult] = []
    if not cfg.skill_files:
        why = (
            "This repo names no `skill_files`, so nothing is asked of a skill "
            "beyond the format itself."
        )
        found += [checks.not_requested(check, why) for check in FILE_CHECKS]
    elif not cfg.skill_sections:
        # The file is required and it is looked for; nothing opens it.
        found.append(
            checks.not_requested(
                "skill.required_file_readable",
                "This repo names no `skill_sections`, so a required file is "
                "looked for but never opened.",
            )
        )
    if not cfg.skill_sections:
        why = "This repo names no `skill_sections`."
        found += [checks.not_requested(check, why) for check in SECTION_CHECKS]
    return found


def skill_results(skill: str) -> list[CheckResult]:
    """A record for every check made against one skill.

    Only what this skill gave the run something to say about: a check that
    found nothing wrong is left to :func:`checks.fill`, which knows which
    checks the run was supposed to make and turns the gaps into passes.

    The two early returns are where the old ``list[str]`` could not tell the
    truth. A `SKILL.md` that will not open, or frontmatter that will not
    parse, leaves every later check unanswerable -- and returning nothing for
    them made them indistinguishable from checks that passed.
    """
    cfg = config.active()
    folder = cfg.skill_path(skill)
    where = f"{skill}/{SKILL_FILE}"
    at_file = _repo_relative(cfg, skill, SKILL_FILE)
    asked = _asked_of_skills(cfg)

    try:
        text = (folder / SKILL_FILE).read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        # Every other check for this skill, including the files this repo
        # requires beside SKILL.md. Those are read from the folder and could
        # be checked -- this harness does not, and `incomplete` says so. It
        # is not this change's business to start: a record of what was
        # checked must not quietly check more than the run before it.
        return [
            _result(
                "skill.file_readable",
                skill,
                checks.FAILED,
                f"{where}: cannot be read ({exc}).",
                file=at_file,
            ),
            *_unanswerable(
                skill, asked, {"skill.file_readable"}, f"{where} could not be read.", where, at_file
            ),
        ]

    declared, body, problem, failing = _frontmatter(text)
    if declared is None:
        # Everything earlier in the chain than the check that failed has
        # already been answered, and answered in the affirmative: the parser
        # was only reached because the block before it was found. Recording
        # those as unanswered would be the mirror of the bug this file exists
        # to fix -- a check that ran, reported as one that did not.
        reached = FRONTMATTER_CHAIN[: FRONTMATTER_CHAIN.index(failing)]
        settled = {"skill.file_readable", failing, *reached}
        return [
            _result(
                failing,
                skill,
                checks.FAILED,
                f"{where}: {problem}",
                file=at_file,
            ),
            *_unanswerable(
                skill,
                asked,
                settled,
                f"{where} has no frontmatter this harness can read.",
                where,
                at_file,
            ),
        ]

    return [
        *_name_results(declared.get("name"), skill, where, at_file),
        *_description_results(declared.get("description"), skill, where, at_file),
        *_body_results(body, skill, where, at_file),
        *_required_results(skill, folder, cfg),
    ]


def _repo_relative(cfg: config.Config, skill: str, *parts: str) -> str:
    """A path as the repository sees it, for a record's ``file``.

    The sentences go on saying `<skill>/SKILL.md`, which is what they have
    always said and what a reader of stderr expects. `file` is a different
    contract: `docs/usage.md` promises every path in a run is relative to the
    repository root, and `datasets` and `references` both derive theirs that
    way. A repo whose skills live under `skills/*` made the two disagree, so
    the field named a path that does not exist -- in the same report as two
    checks whose paths did.
    """
    folder = cfg.skill_path(skill)
    try:
        base = folder.resolve().relative_to(cfg.root.resolve()).as_posix()
    except ValueError:  # a skill outside the repo root
        base = folder.as_posix()
    return "/".join((base, *parts))


def _unanswerable(
    skill: str,
    asked: tuple[str, ...],
    settled: set[str],
    why: str,
    where: str,
    file: str | None = None,
) -> list[CheckResult]:
    """Every check this skill's earlier failure left no way to make.

    Not a pass and not a failure: the check never got an answer. Saying so is
    the whole reason the record has a third status.
    """
    return [
        _result(
            check,
            skill,
            checks.INCOMPLETE,
            f"{where}: not checked -- {why}",
            file=file or where,
        )
        for check in asked
        if check not in settled
    ]


def _result(
    check: str,
    skill: str | None,
    status: str,
    message: str = "",
    *,
    file: str | None = None,
    line: int | None = None,
) -> CheckResult:
    return CheckResult(
        check=check,
        skill=skill,
        status=status,
        message=message or checks.passed_message(check, skill),
        file=file,
        line=line,
    )


def _frontmatter(text: str) -> tuple[dict | None, str, str, str]:
    """``(frontmatter, body, why it could not be read, which check that was)``.

    The check id is returned rather than worked out from the message, so the
    three ways frontmatter fails stay three checks. A block that is absent, one
    that will not parse, and one that parses to something other than a mapping
    are different findings about different things, and a reader comparing two
    runs needs them to keep their own names.

    PyYAML is imported here rather than at module scope, the way
    ``datasets._read_machine`` does it: a frontmatter block is a mapping of
    scalars, but plenty are written with folded or quoted strings, and a hand
    parser that got one of those subtly wrong would report a description the
    agent never sees.
    """
    match = _FRONTMATTER.match(text)
    if match is None:
        return None, "", (
            "must open with a `---` YAML frontmatter block, closed by `---` on "
            "a line of its own. Without it an agent has no name or description "
            "to match a prompt against, so the skill is never loaded."
        ), "skill.frontmatter_present"

    import yaml  # noqa: PLC0415 -- importing this module stays cheap

    # Any exception, not only YAMLError: PyYAML rejects some input with
    # ValueError, AttributeError or KeyError (a tag whose value it cannot
    # construct, such as `!!timestamp x`), and deep nesting raises
    # RecursionError. `safe_load` of a string does nothing else that can fail.
    try:
        declared = yaml.safe_load(match.group("frontmatter"))
    except Exception as exc:  # noqa: BLE001 -- whatever safe_load raises is the frontmatter's fault
        return None, "", f"frontmatter is not valid YAML: {exc}", "skill.frontmatter_valid"
    if not isinstance(declared, dict):
        return None, "", (
            "frontmatter must be a mapping holding at least `name` and "
            "`description`."
        ), "skill.frontmatter_mapping"
    return declared, match.group("body"), "", ""


def _name_results(
    name: object, skill: str, where: str, file: str
) -> list[CheckResult]:
    """The five `name` checks, each answered in its own right.

    A missing `name` is one finding and four unanswered questions, not five
    findings: there is nothing there to be the wrong length or shape.
    """
    if not isinstance(name, str) or not name.strip():
        return [
            _result(
                "skill.name_present",
                skill,
                checks.FAILED,
                f"{where}: frontmatter `name` is missing, or is not a "
                "non-empty string.",
                file=file,
            ),
            *_unanswerable(
                skill,
                (
                    "skill.name_length",
                    "skill.name_pattern",
                    "skill.name_not_reserved",
                    "skill.name_matches_folder",
                ),
                set(),
                "there is no `name` to check.",
                where,
                file,
            ),
        ]

    found: list[CheckResult] = []
    shown = _shortened(name)
    if len(name) > MAX_NAME_LENGTH:
        found.append(
            _result(
                "skill.name_length",
                skill,
                checks.FAILED,
                f"{where}: `name` is {len(name)} characters; the format allows "
                f"{MAX_NAME_LENGTH}.",
                file=file,
            )
        )
    if not _NAME.match(name):
        found.append(
            _result(
                "skill.name_pattern",
                skill,
                checks.FAILED,
                f"{where}: `name` is `{shown}`, which is not "
                "lowercase-with-hyphens (letters, digits, single hyphens "
                "between segments).",
                file=file,
            )
        )
    found += [
        _result(
            "skill.name_not_reserved",
            skill,
            checks.FAILED,
            f"{where}: `name` may not contain `{reserved}`, which an agent "
            "runtime reserves.",
            file=file,
        )
        for reserved in RESERVED_NAME_SUBSTRINGS
        if reserved in name.lower()
    ]
    if name != skill:
        found.append(
            _result(
                "skill.name_matches_folder",
                skill,
                checks.FAILED,
                f"{where}: `name` is `{shown}` but the folder is `{skill}`. The "
                "folder name is the skill's identity everywhere else -- in its "
                "dataset, in a routing verdict, in the report -- so the two "
                "have to agree.",
                file=file,
            )
        )
    return found


def _shortened(name: str) -> str:
    """A name short enough that the sentence around it is still readable.

    A frontmatter block whose `description` is misindented folds the whole
    thing into `name`, and quoting several hundred characters back twice
    buries the two lines saying what is wrong.
    """
    return name if len(name) <= MAX_NAME_LENGTH else f"{name[:MAX_NAME_LENGTH]}..."


def _description_results(
    description: object, skill: str, where: str, file: str
) -> list[CheckResult]:
    if not isinstance(description, str) or not description.strip():
        return [
            _result(
                "skill.description_present",
                skill,
                checks.FAILED,
                f"{where}: frontmatter `description` is missing, or is not a "
                "non-empty string. It is the whole of what an agent sees when "
                "it decides whether this skill answers a prompt.",
                file=file,
            ),
            *_unanswerable(
                skill,
                ("skill.description_length",),
                set(),
                "there is no `description` to check.",
                where,
                file,
            ),
        ]
    if len(description) > MAX_DESCRIPTION_LENGTH:
        return [
            _result(
                "skill.description_length",
                skill,
                checks.FAILED,
                f"{where}: `description` is {len(description)} characters; the "
                f"format allows {MAX_DESCRIPTION_LENGTH}.",
                file=file,
            )
        ]
    return []


def _body_results(
    body: str, skill: str, where: str, file: str
) -> list[CheckResult]:
    # Surrounding blank lines are not content: the blank line after the closing
    # `---` should not count against a skill.
    lines = body.splitlines()
    while lines and not lines[0].strip():
        lines.pop(0)
    while lines and not lines[-1].strip():
        lines.pop()
    if len(lines) <= MAX_BODY_LINES:
        return []
    return [
        _result(
            "skill.body_length",
            skill,
            checks.FAILED,
            f"{where}: body is {len(lines)} lines; the format allows "
            f"{MAX_BODY_LINES}. Move reference material into sibling files and "
            "link to them, so an agent reads it when it needs it rather than "
            "on every load.",
            file=file,
        )
    ]


def _required_results(skill: str, folder: Path, cfg: config.Config) -> list[CheckResult]:
    """Files this repo requires of every skill, and the sections in them.

    What is read here is exactly what was read before this record existed:
    a required file is opened only to look for `##` sections in it, so only
    when the repo named sections and only when the file is markdown. The
    change is that the times it is *not* opened now say so, instead of
    leaving `checks.fill` to write them down as a pass.
    """
    found: list[CheckResult] = []
    # Only the checks this configuration actually asks of a skill. Where it
    # asks neither, `_unrequested` has already said so once, repo-wide, and
    # repeating it under every skill would bury the real findings.
    section_checks = SECTION_CHECKS if cfg.skill_sections else ()
    read_checks = ("skill.required_file_readable",) if cfg.skill_sections else ()
    for relative in cfg.skill_files:
        path = folder.joinpath(*relative.split("/"))
        at = f"{skill}/{relative}"
        at_file = _repo_relative(cfg, skill, *relative.split("/"))
        if not path.is_file():
            found.append(
                _result(
                    "skill.required_file_present",
                    skill,
                    checks.FAILED,
                    f"{skill}: no `{relative}`, which every skill in this repo "
                    "has to ship.",
                    file=at_file,
                )
            )
            # No file, so nothing to read and no sections to look for. Those
            # checks were not made, and a run that reported them as passed
            # would be reporting a missing governance card as a compliant one.
            found.extend(
                _unanswerable(
                    skill,
                    (*read_checks, *section_checks),
                    set(),
                    f"`{relative}` is not there to read.",
                    at,
                    at_file,
                )
            )
            continue
        if not cfg.skill_sections:
            continue
        if path.suffix.lower() not in references.MARKDOWN_SUFFIXES:
            # A `##` heading is a markdown thing and this file is not one, so
            # nothing opens it and nothing looks for a heading in it. The file
            # is required and it is there; neither of those is a failure, and
            # neither is a pass for a check that was never made.
            found.extend(
                _unanswerable(
                    skill,
                    (*read_checks, *section_checks),
                    set(),
                    f"`{relative}` is not markdown, so nothing reads it and it "
                    "declares no `##` sections to look for.",
                    at,
                    at_file,
                )
            )
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            found.append(
                _result(
                    "skill.required_file_readable",
                    skill,
                    checks.FAILED,
                    f"{at}: cannot be read ({exc}).",
                    file=at_file,
                )
            )
            found.extend(
                _unanswerable(
                    skill,
                    section_checks,
                    set(),
                    f"`{relative}` could not be read.",
                    at,
                    at_file,
                )
            )
            continue
        found.extend(_section_results(at, at_file, text, cfg.skill_sections, skill))
    return found


def _section_results(
    where: str, file: str, text: str, required: tuple[str, ...], skill: str
) -> list[CheckResult]:
    present = sections(text)
    found: list[CheckResult] = []
    for title in required:
        body = present.get(title.lower())
        if body is None:
            found.append(
                _result(
                    "skill.required_section_present",
                    skill,
                    checks.FAILED,
                    f"{where}: no `## {title}` section.",
                    file=file,
                )
            )
            # There is nothing to look into, so whether it has anything
            # under it went unasked. The three sibling paths in
            # `_required_results` -- no file, not markdown, unreadable --
            # all withdraw this check; only this one left it to `fill`,
            # which recorded a missing section as a section with content.
            found.extend(
                _unanswerable(
                    skill,
                    ("skill.required_section_not_empty",),
                    set(),
                    f"there is no `## {title}` section to look into.",
                    where,
                    file,
                )
            )
        elif not body.strip():
            found.append(
                _result(
                    "skill.required_section_not_empty",
                    skill,
                    checks.FAILED,
                    f"{where}: the `## {title}` section is empty.",
                    file=file,
                )
            )
    return found


def sections(text: str) -> dict[str, str]:
    """Each ``##`` heading, lowercased, mapped to the text under it."""
    found: dict[str, str] = {}
    title: str | None = None
    body: list[str] = []

    for line in text.splitlines():
        heading = _SECTION.match(line)
        if heading:
            if title is not None:
                found[title] = "\n".join(body).strip()
            title, body = heading.group("title").lower(), []
        elif title is not None:
            body.append(line)
    if title is not None:
        found[title] = "\n".join(body).strip()
    return found

