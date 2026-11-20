# Copyright Advanced Micro Devices, Inc.
#
# SPDX-License-Identifier: MIT

"""Which repository skillgauge is testing, and how that repository is wired.

The harness is skill-agnostic, so everything about the repo under test is
data: where its skills live, which of them compete in a routing run, what its
runners are labelled, and which of its files are infrastructure rather than
content.

That data arrives as command-line flags, and the caller that passes them is
the repo's own workflow::

    skillgauge select --changed \\
      --skills-dir 'skills/*' \\
      --routing-room local-ai-use,serving-llms-on-instinct \\
      --behavior-runner '["self-hosted", "strix_halo"]' \\
      --infra-paths .github/workflows/evals.yml

Deliberately not a config file in the repo under test. A repo that runs these
evals already has a workflow saying when to run them, on what, and with which
credentials; splitting the other half of the same decision into a second file
means two places to read, two places to change, and a file whose only reader
is the workflow next to it. Every flag has a default, so a repo that keeps its
skills where the command is run and grades nothing on special hardware passes
none of them.

Every path a flag carries is relative to the repo root, which is the only base
a workflow input, a line of ``git diff --name-only``, and a root-relative
markdown link can all agree on. The one default that is not is
``--skills-dir``, which falls back to the directory the command was typed in:
see `default_skill_globs`. Either way it looks one level down and no further,
because searching a whole tree for every ``SKILL.md`` finds vendored copies,
fixtures, and a contributor's local install, and each of those silently
changes a routing score.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from . import envvars

# The environment contract with the composite action. `SKILLGAUGE_REPO` points
# at the repo under test (CI runs from its checkout, so this is rarely needed).
# `SKILLGAUGE_SKILLS` is where the skills are, and it is an environment
# variable rather than only a flag because the action passes the same globs
# the CLI would take as `--skills-dir`. The flag still wins.
REPO_ENV = "SKILLGAUGE_REPO"
SKILLS_ENV = "SKILLGAUGE_SKILLS"

# Every directory in the one the command was run from, and no deeper. See
# `default_skill_globs`, which is what actually resolves it; this is the form
# it takes at the repo root, and the fallback when the command was run from
# outside the repo it was pointed at.
DEFAULT_SKILL_GLOBS = ("./*",)

# GitHub-hosted Linux, which is what a repo with no runners of its own has.
DEFAULT_BEHAVIOR_RUNNER = ("ubuntu-latest",)
DEFAULT_BEHAVIOR_OS = ("Linux",)

# Tier 0, the bar every skill clears before it can ship: five prompts, no
# hardware, no assertions, enforced structurally so a thin dataset fails
# without spending a token. These are the defaults, not the rule -- a repo
# adopting this harness over an existing catalogue lowers them, and raises them
# again as the datasets land. Where that decision may be made is the point of
# `min_positive` on Config below.
DEFAULT_MIN_POSITIVE = 3
DEFAULT_MIN_NEGATIVE = 2

# How long a SKILL.md body may be. Unlike the name and description ceilings in
# structure.py, this one is not the format's: nothing truncates a long body, and
# the cost it describes -- an agent reading the whole body on every activation --
# is real but gradual rather than a cliff. It is a repo's judgement about its own
# skills, so it lives here with the other policy rather than there with the
# format.
DEFAULT_MAX_BODY_LINES = 500

# The two answers `--routing-room` takes instead of a list of names: every
# skill in the repo that ships a dataset, and no routing run at all. Both are
# words rather than shapes of an empty flag, because saying nothing means "work
# it out" -- a repo with one skill has only one room its skill can be in -- and
# "no routing at all" is a real answer that has to stay sayable.
ALL_SKILLS = "all"
NO_SKILLS = "none"


@dataclass(frozen=True)
class Config:
    """A resolved view of the repo under test."""

    root: Path

    # Globs naming the directories that are skills.
    skill_globs: tuple[str, ...] = DEFAULT_SKILL_GLOBS

    # The skills a routing run installs side by side, in the order given, and
    # already resolved: `all` has become the list, a repo whose only skill was
    # never named has become that skill, and `none` -- or a repo with several
    # skills that said nothing about which of them compete -- has become empty,
    # which is no routing run.
    routing_room: tuple[str, ...] = ()

    # Paths that change the harness rather than one skill, so touching one
    # re-runs every skill instead of guessing at the blast radius.
    infra_paths: frozenset[str] = frozenset()

    # Markdown outside the skills that should have its references checked
    # anyway: a repo's README, its docs tree. Empty by default, because the
    # structure this harness grades is a skill's.
    doc_globs: tuple[str, ...] = ()

    # Regexes matching URLs the external reference check leaves alone. For
    # hosts that are auth-gated or that answer a runner's IP with a 403: real
    # link rot keeps getting caught, and a known liar stops crying wolf.
    excluded_urls: tuple[str, ...] = ()

    # What this repo asks of every skill beyond the format itself: files each
    # one ships beside its SKILL.md, and the `##` headings those of them that
    # are markdown must have something under. A governance card naming an owner
    # and a license is the usual reason. Empty by default, because this is a
    # repo's policy rather than a skill's format.
    skill_files: tuple[str, ...] = ()
    skill_sections: tuple[str, ...] = ()

    # `runs-on` labels for a behavioral leg, and the platforms a skill runs on
    # when it does not say. A skill that asks for extra labels in its
    # evals/machine.yml gets `scoped_runner` as its base instead, because the
    # pool that has an MI300X in it is not the pool that answers to the
    # everyday labels.
    behavior_runner: tuple[str, ...] = DEFAULT_BEHAVIOR_RUNNER
    behavior_os: tuple[str, ...] = DEFAULT_BEHAVIOR_OS
    scoped_runner: tuple[str, ...] = ()

    # A pull-request label rationing the scoped pool, and the environment
    # holding its credentials. Both belong to the repo that owns the machines:
    # a skill says what hardware it needs, not who pays for it.
    scoped_gate: str = ""
    scoped_environment: str = ""

    # How many of a skill's evaluations must expect it to fire, and how many
    # must expect it not to. Zero for both means a skill need not ship a
    # dataset at all, which is how a catalogue adopts the structural checks
    # before it has written one.
    #
    # This is reachable from the command line and from nowhere else, and that
    # is the design rather than an omission. The bar a skill is held to is not
    # the skill author's to set: a file inside a skill, or at the repo root,
    # would let the same pull request that adds a thin dataset also lower the
    # number it is measured against, and the reviewer would have to notice the
    # second change to understand the first. On the command line it lives in
    # the workflow, which is a path a repo can put behind branch protection and
    # code owners. There is deliberately no environment variable either: a
    # self-hosted runner's environment is set by whoever administers the
    # machine, which is not the same set of people who review a workflow diff.
    min_positive: int = DEFAULT_MIN_POSITIVE
    min_negative: int = DEFAULT_MIN_NEGATIVE

    # Lines a SKILL.md body may run to, or 0 to say nothing about length. Set
    # from the command line only, for the same reason as the bars above: a repo
    # decides what it asks of its skills, and a skill does not decide what it is
    # measured by.
    max_body_lines: int = DEFAULT_MAX_BODY_LINES

    @property
    def skills(self) -> dict[str, Path]:
        """Every skill this repo declares, as ``{name: folder}``.

        A skill is a directory holding a ``SKILL.md``, and its directory name
        is its identity -- the same rule every agent harness applies when it
        loads one.
        """
        found: dict[str, Path] = {}
        for pattern in self.skill_globs:
            for path in sorted(self.root.glob(pattern)):
                if not (path.is_dir() and (path / "SKILL.md").is_file()):
                    continue
                previous = found.get(path.name)
                if previous is not None and previous != path:
                    raise SystemExit(
                        f"error: two skills are both named '{path.name}' "
                        f"({previous} and {path}). A skill's directory name is "
                        "its identity, so the names have to be unique across "
                        "the globs passed to --skills-dir."
                    )
                found[path.name] = path
        return found

    def skill_path(self, skill: str) -> Path:
        """Where `skill` lives. Raises SystemExit when this repo has no such skill."""
        try:
            return self.skills[skill]
        except KeyError:
            known = ", ".join(sorted(self.skills)) or "(none found)"
            raise SystemExit(
                f"error: no skill named '{skill}' under "
                f"{', '.join(self.skill_globs)} in {self.root}. Found: {known}."
            ) from None

    @property
    def routing_set(self) -> dict[str, Path]:
        """The skills to install together for a routing run, as ``{name: folder}``.

        Order is the order they were listed, which is the workflow author's
        order; nothing downstream depends on it, and rewriting it would make
        the report harder to compare against the flag that produced it.
        """
        skills = self.skills
        unknown = [name for name in self.routing_room if name not in skills]
        if unknown:
            raise SystemExit(
                f"error: --routing-room names {', '.join(unknown)}, which "
                f"{'is' if len(unknown) == 1 else 'are'} not in this repo. "
                f"Found: {', '.join(sorted(skills)) or '(none)'}."
            )
        return {name: skills[name] for name in self.routing_room}

    def base_labels(self, extra: list[str] | tuple[str, ...]) -> list[str]:
        """The `runs-on` labels a leg starts from, given what it asked for.

        A leg that names no extra labels belongs on the everyday pool. One that
        does belongs on whatever pool has that hardware, so it starts from
        `scoped_runner` -- falling back to the everyday labels for a repo that
        never declared a second pool, which is better than emitting a bare
        label set that matches nothing.
        """
        if not extra:
            return list(self.behavior_runner)
        return list(self.scoped_runner or self.behavior_runner)


def find_root(start: Path | None = None) -> Path:
    """The repo under test: `$SKILLGAUGE_REPO`, else the enclosing checkout.

    Walking up for a ``.git`` directory means running the CLI from a
    subdirectory works the way every other repo-scoped tool does.
    """
    override = envvars.get(REPO_ENV, "").strip()
    if override:
        path = Path(override).expanduser().resolve()
        if not path.is_dir():
            raise SystemExit(
                f"error: {REPO_ENV} is set to {override!r}, which is not a directory."
            )
        return path

    here = (start or Path.cwd()).resolve()
    for candidate in (here, *here.parents):
        if (candidate / ".git").exists():
            return candidate
    return here


def default_skill_globs(root: Path) -> tuple[str, ...]:
    """Every directory in the current one, as a glob relative to `root`.

    A glob that was *passed* is relative to the repo root, because that is the
    only base a workflow input, a line of ``git diff --name-only``, and a
    root-relative markdown link can all agree on. A glob nobody passed is
    relative to the directory the command was typed in, because standing in a
    tree of skills and running ``skillgauge structural`` can only mean these
    ones. Under CI the two are the same: the action runs from the repo root.

    The answer is still expressed against `root`, so everything downstream has
    one base to reason about rather than two.
    """
    try:
        here = Path.cwd().resolve().relative_to(root)
    except (OSError, ValueError):
        # Outside the repo entirely, which is what `--repo` somewhere else
        # looks like. Its root is the only directory that can be meant.
        return DEFAULT_SKILL_GLOBS
    return (f"{here.as_posix()}/*",)


def _items(value: object, flag: str) -> tuple[str, ...]:
    """Parse a list-valued flag: a JSON array, or comma-separated values.

    JSON is accepted because ``runs-on`` labels are a JSON array everywhere
    else in a workflow, and making the caller translate that into a different
    syntax on the way in is how a label ends up with a stray bracket in it.
    """
    if value is None:
        return ()
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return ()
        if text[0] in "[{":
            try:
                parsed = json.loads(text)
            except json.JSONDecodeError as exc:
                raise SystemExit(f"error: {flag}: invalid JSON: {exc}") from exc
            if not isinstance(parsed, list):
                raise SystemExit(
                    f"error: {flag}: expected a JSON array, got "
                    f"{type(parsed).__name__}."
                )
            items = parsed
        else:
            items = text.split(",")
    else:
        items = list(value)

    resolved: list[str] = []
    for item in items:
        if not isinstance(item, str) or not item.strip():
            raise SystemExit(f"error: {flag}: every entry must be a non-empty string.")
        resolved.append(item.strip())
    return tuple(resolved)


def _is_sentinel(value: object, word: str) -> bool:
    items = _items(value, "--routing-room")
    return len(items) == 1 and items[0].lower() == word


def wants_all_skills(value: object) -> bool:
    """Whether a ``--routing-room`` value is the ``all`` shorthand."""
    return _is_sentinel(value, ALL_SKILLS)


def wants_no_skills(value: object) -> bool:
    """Whether a ``--routing-room`` value is the ``none`` shorthand."""
    return _is_sentinel(value, NO_SKILLS)


def _bar(
    value: object,
    flag: str,
    default: int,
    zero_note: str = "Zero is how a repo says this bar does not apply yet.",
) -> int:
    """A non-negative count from a flag, a workflow input, or a test fixture.

    Blank means the default, so a workflow input nobody filled in is the same
    as no flag at all. Anything else has to be a whole number that is not
    negative: a bar of -1 would read as "off" to whoever wrote it and as "every
    count clears it" to the code, and those are the same outcome reached by
    accident. Zero is the way to say off, and it says it once.
    """
    if value is None or (isinstance(value, str) and not value.strip()):
        return default
    try:
        count = int(str(value).strip())
    except ValueError:
        raise SystemExit(
            f"error: {flag} takes a whole number, not {value!r}."
        ) from None
    if count < 0:
        raise SystemExit(f"error: {flag} cannot be negative (got {count}). {zero_note}")
    return count


def build(
    root: Path | None = None,
    *,
    skills_dir: object = None,
    routing_room: object = None,
    infra_paths: object = None,
    docs: object = None,
    excluded_urls: object = None,
    skill_files: object = None,
    skill_sections: object = None,
    behavior_runner: object = None,
    behavior_os: object = None,
    scoped_runner: object = None,
    scoped_gate: str = "",
    scoped_environment: str = "",
    min_positive: object = None,
    min_negative: object = None,
    max_body_lines: object = None,
    dataset_skills: list[str] | None = None,
) -> Config:
    """A Config from loose values: what the CLI hands over after parsing.

    One place converts strings into the shapes the rest of the harness reads,
    so a flag, a workflow input, and a test fixture cannot disagree about what
    ``"a,b"`` means. `dataset_skills` is every skill in the repo that ships a
    dataset, which resolves both of the routing answers this module cannot
    reach on its own: ``all``, and the room a repo with a single skill never
    had to spell out. The caller supplies it because having a dataset is a
    question about datasets, and this module only knows about directories.
    """
    root = (root or find_root()).resolve()

    globs = (
        _items(skills_dir, "--skills-dir")
        or _items(envvars.get(SKILLS_ENV, ""), SKILLS_ENV)
        or default_skill_globs(root)
    )
    routing = _items(routing_room, "--routing-room")
    if wants_all_skills(routing):
        routing = tuple(dataset_skills if dataset_skills is not None else ())
    elif wants_no_skills(routing):
        routing = ()
    elif not routing and dataset_skills is not None and len(dataset_skills) == 1:
        # One skill with a dataset is the whole room. Naming it would be the
        # caller repeating back the only answer there is, and the score still
        # measures something: whether that skill fires on its own prompts and
        # stays quiet on its near misses and the shared negatives.
        routing = tuple(dataset_skills)

    return Config(
        root=root,
        skill_globs=globs,
        routing_room=routing,
        infra_paths=frozenset(_items(infra_paths, "--infra-paths")),
        doc_globs=_items(docs, "--docs"),
        excluded_urls=_items(excluded_urls, "--exclude-url"),
        skill_files=_items(skill_files, "--skill-files"),
        skill_sections=_items(skill_sections, "--skill-sections"),
        behavior_runner=_items(behavior_runner, "--behavior-runner")
        or DEFAULT_BEHAVIOR_RUNNER,
        behavior_os=_items(behavior_os, "--behavior-os") or DEFAULT_BEHAVIOR_OS,
        scoped_runner=_items(scoped_runner, "--scoped-runner"),
        scoped_gate=(scoped_gate or "").strip(),
        scoped_environment=(scoped_environment or "").strip(),
        min_positive=_bar(min_positive, "--min-positive", DEFAULT_MIN_POSITIVE),
        min_negative=_bar(min_negative, "--min-negative", DEFAULT_MIN_NEGATIVE),
        max_body_lines=_bar(
            max_body_lines,
            "--max-body-lines",
            DEFAULT_MAX_BODY_LINES,
            # Not a bar, and not "yet": the dataset bars are a level a repo
            # climbs to, while this is a length it decides to carry.
            zero_note="Zero is how a repo says it holds skills to no length at all.",
        ),
    )


_active: Config | None = None


def active() -> Config:
    """The config for this process, defaulted on first use."""
    global _active
    if _active is None:
        _active = build()
    return _active


def use(config: Config | None) -> Config | None:
    """Install `config` as the active one and return the previous one.

    For the CLI, which resolves its flags before anything else, and for tests,
    which point the harness at a fixture repo.
    """
    global _active
    previous, _active = _active, config
    return previous
