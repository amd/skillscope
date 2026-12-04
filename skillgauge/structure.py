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
  * the body is at most ``max_body_lines`` lines, which the repo sets.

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

from . import config, references

SKILL_FILE = "SKILL.md"

# Limits from the standardized Agent Skills format. A description is read for
# every prompt, in competition with every other skill's, so the ceiling is the
# format's rather than one repo's taste.
MAX_NAME_LENGTH = 64
MAX_DESCRIPTION_LENGTH = 1024

# How long a body may run to is `max_body_lines` on the config, not a constant
# here, because it is the one limit in this file that the format does not set.
# A name over 64 characters and a description over 1024 are truncated by the
# runtime that loads them; a long body is not. What it costs is an agent reading
# the whole thing on every activation, which is a real cost and a gradual one,
# and how much of it a repo will carry is that repo's call. See
# `DEFAULT_MAX_BODY_LINES` in config.py.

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
    """
    cfg = config.active()
    found: list[str] = []
    for skill in sorted(cfg.skills if skills is None else set(skills)):
        found.extend(skill_errors(skill))
    if skills is None and not cfg.skills and not cfg.doc_globs:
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
        found.append(
            f"no skill found under {', '.join(cfg.skill_globs)} in {cfg.root}. "
            f"A skill is a directory holding a {SKILL_FILE}, and --skills-dir "
            f"names those directories rather than the one above them{example}."
        )
    return found


def skill_errors(skill: str) -> list[str]:
    """Every structural problem with one skill, as human-readable strings."""
    cfg = config.active()
    folder = cfg.skill_path(skill)
    where = f"{skill}/{SKILL_FILE}"

    try:
        text = (folder / SKILL_FILE).read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        return [f"{where}: cannot be read ({exc})."]

    declared, body, problem = _frontmatter(text)
    if declared is None:
        return [f"{where}: {problem}"]

    found = [
        f"{where}: {problem}"
        for problem in (
            *_name_errors(declared.get("name"), skill),
            *_description_errors(declared.get("description")),
            *_body_errors(body, cfg.max_body_lines),
        )
    ]
    return found + _required_errors(skill, folder, cfg)


def _frontmatter(text: str) -> tuple[dict | None, str, str]:
    """``(frontmatter, body, why it could not be read)`` for one SKILL.md.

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
        )

    import yaml  # noqa: PLC0415 -- importing this module stays cheap

    # Any exception, not only YAMLError: PyYAML rejects some input with
    # ValueError, AttributeError or KeyError (a tag whose value it cannot
    # construct, such as `!!timestamp x`), and deep nesting raises
    # RecursionError. `safe_load` of a string does nothing else that can fail.
    try:
        declared = yaml.safe_load(match.group("frontmatter"))
    except Exception as exc:  # noqa: BLE001 -- whatever safe_load raises is the frontmatter's fault
        return None, "", f"frontmatter is not valid YAML: {exc}"
    if not isinstance(declared, dict):
        return None, "", (
            "frontmatter must be a mapping holding at least `name` and "
            "`description`."
        )
    return declared, match.group("body"), ""


def _name_errors(name: object, skill: str) -> list[str]:
    if not isinstance(name, str) or not name.strip():
        return ["frontmatter `name` is missing, or is not a non-empty string."]

    found: list[str] = []
    shown = _shortened(name)
    if len(name) > MAX_NAME_LENGTH:
        found.append(
            f"`name` is {len(name)} characters; the format allows "
            f"{MAX_NAME_LENGTH}."
        )
    if not _NAME.match(name):
        found.append(
            f"`name` is `{shown}`, which is not lowercase-with-hyphens "
            "(letters, digits, single hyphens between segments)."
        )
    found += [
        f"`name` may not contain `{reserved}`, which an agent runtime reserves."
        for reserved in RESERVED_NAME_SUBSTRINGS
        if reserved in name.lower()
    ]
    if name != skill:
        found.append(
            f"`name` is `{shown}` but the folder is `{skill}`. The folder name "
            "is the skill's identity everywhere else -- in its dataset, in a "
            "routing verdict, in the report -- so the two have to agree."
        )
    return found


def _shortened(name: str) -> str:
    """A name short enough that the sentence around it is still readable.

    A frontmatter block whose `description` is misindented folds the whole
    thing into `name`, and quoting several hundred characters back twice
    buries the two lines saying what is wrong.
    """
    return name if len(name) <= MAX_NAME_LENGTH else f"{name[:MAX_NAME_LENGTH]}..."


def _description_errors(description: object) -> list[str]:
    if not isinstance(description, str) or not description.strip():
        return [
            (
                "frontmatter `description` is missing, or is not a non-empty "
                "string. It is the whole of what an agent sees when it decides "
                "whether this skill answers a prompt."
            )
        ]
    if len(description) > MAX_DESCRIPTION_LENGTH:
        return [
            (
                f"`description` is {len(description)} characters; the format "
                f"allows {MAX_DESCRIPTION_LENGTH}."
            )
        ]
    return []


def body_length(body: str) -> int:
    """Lines of body a skill is judged on.

    Surrounding blank lines are not content: the blank line after the closing
    `---` should not count against a skill. One definition, so the number a
    run reports and the number it enforces cannot drift apart.
    """
    lines = body.splitlines()
    while lines and not lines[0].strip():
        lines.pop(0)
    while lines and not lines[-1].strip():
        lines.pop()
    return len(lines)


def longest_body() -> tuple[str, int] | None:
    """The skill with the most body lines, and how many, or None if there are none.

    What a run reports when the limit is off. Turning the check off is a
    decision about what this repo will carry, and a decision needs the number
    it is made against; without this, `0` leaves nobody able to see it.
    Unreadable or frontmatter-less skills are the structural check's to report,
    so they are passed over rather than counted as zero.
    """
    cfg = config.active()
    longest: tuple[str, int] | None = None
    for skill in sorted(cfg.skills):
        try:
            text = (cfg.skill_path(skill) / SKILL_FILE).read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        declared, body, _ = _frontmatter(text)
        if declared is None:
            continue
        count = body_length(body)
        if longest is None or count > longest[1]:
            longest = (skill, count)
    return longest


def _body_errors(body: str, limit: int) -> list[str]:
    if not limit:
        return []

    count = body_length(body)
    if count <= limit:
        return []
    return [
        (
            f"body is {count} lines; this repo allows {limit}. "
            "Move reference material into sibling files and link to them, so "
            "an agent reads it when it needs it rather than on every load."
        )
    ]


def _required_errors(skill: str, folder: Path, cfg: config.Config) -> list[str]:
    """Files this repo requires of every skill, and the sections in them."""
    found: list[str] = []
    for relative in cfg.skill_files:
        path = folder.joinpath(*relative.split("/"))
        if not path.is_file():
            found.append(
                f"{skill}: no `{relative}`, which every skill in this repo has "
                "to ship."
            )
            continue
        if not cfg.skill_sections:
            continue
        if path.suffix.lower() not in references.MARKDOWN_SUFFIXES:
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            found.append(f"{skill}/{relative}: cannot be read ({exc}).")
            continue
        found.extend(_section_errors(f"{skill}/{relative}", text, cfg.skill_sections))
    return found


def _section_errors(where: str, text: str, required: tuple[str, ...]) -> list[str]:
    present = sections(text)
    found: list[str] = []
    for title in required:
        body = present.get(title.lower())
        if body is None:
            found.append(f"{where}: no `## {title}` section.")
        elif not body.strip():
            found.append(f"{where}: the `## {title}` section is empty.")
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

