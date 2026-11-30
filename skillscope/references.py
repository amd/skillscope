# Copyright Advanced Micro Devices, Inc.
#
# SPDX-License-Identifier: MIT

"""Whether the references a skill's markdown makes still resolve.

A skill is prose an agent reads and then acts on, so a reference that goes
nowhere is not cosmetic: the agent follows it, finds nothing, and improvises.
That is the same class of defect as a malformed dataset, which is why this
lives in the structural tier rather than in a linter somebody runs by hand.

Two checks, split by whether they need the network:

  * **internal** -- relative paths and heading anchors, resolved against the
    files on disk. Deterministic, offline, instant. Part of every structural
    run, and so part of the gate a paid run passes through first.
  * **external** -- ``http(s)`` URLs, fetched. Asked for with ``--external``
    and never part of that gate, because it fails for reasons that have
    nothing to do with the change under review: a rate limit, a host that
    blocks runner IPs, DNS having a bad minute. A check that cries wolf is a
    check people learn to ignore, so this one is kept where its noise cannot
    block a merge.

What is read: every markdown file under a declared skill, plus whatever
``--docs`` names. A skill's folder is the default because that is what this
harness grades; a repo whose README and docs should be held to the same bar
says so with the flag rather than having its whole tree scanned on a guess.

Markdown is scanned rather than parsed. Fenced code blocks, inline code spans,
and HTML comments are skipped, because a link in a code sample is an
illustration rather than a promise -- which is also where a deliberately
fictional one tends to live. The cost of scanning is that a link split across
two lines is not seen. That is rare in a skill, and missing one reference is a
better failure than a parser dependency in a package that is otherwise
standard library only.
"""

from __future__ import annotations

import functools
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from . import checks, config, deadline
from .checks import CheckResult

MARKDOWN_SUFFIXES = (".md", ".markdown")

# The two checks every markdown file in scope is asked, named so a report can
# say which of them ran against which skill.
INTERNAL_CHECKS = ("reference.internal_target", "reference.internal_anchor")

# Reachable enough. 2xx is the answer we want; 429 means the host is there and
# rate-limiting us, which says nothing about the reference.
ACCEPTED_STATUS = frozenset(range(200, 207)) | {429}

# Worth asking again: a transient server-side or transport failure. A 4xx is
# an answer, and asking a second time will get the same one.
_RETRYABLE_STATUS = frozenset({408, 425, 500, 502, 503, 504})

DEFAULT_TIMEOUT_S = 15.0
# One retry rather than several: a URL is already asked for twice per attempt
# (see `_attempt`), and a host that has ignored four requests is not going to
# answer the fifth inside a CI job's patience.
DEFAULT_RETRIES = 1
RETRY_WAIT_S = 2.0
DEFAULT_JOBS = 16

# Plain urllib announces itself as a Python script, which a fair number of
# hosts answer with a 403. The reference is fine; the greeting was the problem.
_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (compatible; skillscope/1.0; "
        "+https://github.com/amd/skillscope)"
    ),
    "Accept": "*/*",
}

_FENCE = re.compile(r"^\s{0,3}(?P<fence>`{3,}|~{3,})")
_INLINE_CODE = re.compile(r"`+[^`]*`+")
_HTML_COMMENT = re.compile(r"<!--.*?-->", re.DOTALL)

# `[text](target)`, `![alt](target)`, and `[text](<target with spaces>)`. One
# level of nested parentheses is allowed so a Wikipedia-shaped URL survives.
_INLINE_LINK = re.compile(
    r"!?\[(?:[^\]\\]|\\.)*\]\(\s*(?P<target><[^>\n]*>|(?:[^\s()]|\([^\s()]*\))+)"
)
# `[label]: target "title"`, the definition half of a reference-style link.
_LINK_DEFINITION = re.compile(
    r"^\s{0,3}\[(?:[^\]\\]|\\.)+\]:\s*(?P<target><[^>\n]*>|\S+)"
)
_AUTOLINK = re.compile(r"<(?P<target>[a-zA-Z][a-zA-Z0-9+.\-]*:[^<>\s]+)>")
_HTML_ATTRIBUTE = re.compile(
    r"(?:href|src)\s*=\s*[\"'](?P<target>[^\"']+)[\"']", re.IGNORECASE
)
_BARE_URL = re.compile(r"https?://[^\s<>\"'`\\)\]}]+")
# Trailing punctuation belongs to the sentence, not to the URL.
_URL_TAIL = ".,;:!?'\""

_HEADING = re.compile(r"^\s{0,3}#{1,6}\s+(?P<title>.*?)\s*#*\s*$")
_HEADING_LINK = re.compile(r"\[(?P<label>[^\]]*)\]\([^)]*\)")
_EXPLICIT_ANCHOR = re.compile(
    r"<[^>]*?\b(?:id|name)\s*=\s*[\"'](?P<anchor>[^\"']+)[\"']", re.IGNORECASE
)
# `#L12` and `#L12-L20`: GitHub renders line anchors for source files, and
# nothing in the file itself declares them.
_LINE_ANCHOR = re.compile(r"^L\d+(?:-L?\d+)?$", re.IGNORECASE)


@dataclass(frozen=True)
class Reference:
    """One link, as written, and where it was written."""

    source: Path
    line: int
    target: str

    @property
    def parts(self) -> urllib.parse.SplitResult:
        return urllib.parse.urlsplit(self.target)

    @property
    def is_external(self) -> bool:
        parts = self.parts
        # `//host/path` inherits the page's scheme, which off a web page means
        # https; it is still a reference out to somebody else's server.
        return parts.scheme in ("http", "https") or (not parts.scheme and bool(parts.netloc))

    @property
    def url(self) -> str:
        parts = self.parts
        if not parts.scheme:
            parts = parts._replace(scheme="https")
        return urllib.parse.urlunsplit(parts._replace(fragment=""))

    @property
    def is_local(self) -> bool:
        """A path (or a bare anchor) in this repo, rather than a URL."""
        parts = self.parts
        return not parts.scheme and not parts.netloc and bool(parts.path or parts.fragment)


def markdown_owners(skills: list[str] | None = None) -> dict[Path, str | None]:
    """Every markdown file the reference checks read, mapped to its skill.

    ``None`` for a file ``--docs`` named, which belongs to the repo rather
    than to any one skill. Insertion order is the stable order a report lists
    them in, and the first owner of a file wins -- a skill nested inside
    another's folder is still that skill's.

    Given `skills`, only those skills' folders are read, and ``--docs`` is
    left out with them: a run narrowed to one skill is gated on that skill's
    prose, not on a neighbour's or on the repo's docs tree.
    """
    cfg = config.active()
    folders = (
        cfg.skills
        if skills is None
        else {name: cfg.skill_path(name) for name in sorted(set(skills))}
    )
    found: dict[Path, str | None] = {}
    # Which folder each file was claimed from, so a nearer one can take it.
    claimed: dict[Path, Path] = {}
    # Alphabetical, because this order is the order the reference scan walks
    # the repo in and so the order findings reach stderr. Reassigning a key
    # already in the dict keeps its position, so ownership can change below
    # without that order changing with it.
    for name, folder in sorted(folders.items()):
        resolved = folder.resolve()
        for path in sorted(folder.rglob("*")):
            if path.suffix.lower() not in MARKDOWN_SUFFIXES or not path.is_file():
                continue
            # The nearest enclosing skill owns the file, which is what the
            # docstring above has always promised. First-wins gave it to
            # whichever skill sorted first instead, so a skill nested in
            # another's folder had its findings filed under its neighbour --
            # a `skill` field naming a skill whose file it is not.
            held = claimed.get(path)
            if held is None or len(resolved.parts) > len(held.parts):
                found[path] = name
                claimed[path] = resolved
    for pattern in cfg.doc_globs if skills is None else ():
        for path in sorted(cfg.root.glob(pattern)):
            if path.suffix.lower() in MARKDOWN_SUFFIXES and path.is_file():
                found.setdefault(path, None)
    return found


def markdown_files(skills: list[str] | None = None) -> list[Path]:
    """Every markdown file the reference checks read, in a stable order."""
    return list(markdown_owners(skills))


def _prose_lines(text: str) -> list[tuple[int, str]]:
    """The lines a reader would read, as ``(line number, text)``.

    Code and comments are dropped rather than blanked so nothing is extracted
    from them, but the line numbers stay those of the original file: an error
    a reader cannot navigate to costs more than the check saved.
    """
    lines: list[tuple[int, str]] = []
    fence: str | None = None
    in_comment = False

    for number, raw in enumerate(text.splitlines(), start=1):
        opener = _FENCE.match(raw)
        if fence is not None:
            closer = opener.group("fence") if opener else ""
            if closer[:1] == fence[:1] and len(closer) >= len(fence):
                fence = None
            continue
        if opener and not in_comment:
            fence = opener.group("fence")
            continue

        line = raw
        if in_comment:
            end = line.find("-->")
            if end == -1:
                continue
            line, in_comment = line[end + 3 :], False
        line = _HTML_COMMENT.sub(" ", line)
        start = line.find("<!--")
        if start != -1:
            line, in_comment = line[:start], True

        lines.append((number, _INLINE_CODE.sub(" ", line)))
    return lines


def _targets(line: str) -> list[str]:
    """Every link target written on one line of prose."""
    found = [match.group("target") for match in _INLINE_LINK.finditer(line)]
    definition = _LINK_DEFINITION.match(line)
    if definition:
        found.append(definition.group("target"))
    found += [match.group("target") for match in _AUTOLINK.finditer(line)]
    found += [match.group("target") for match in _HTML_ATTRIBUTE.finditer(line)]
    found += [match.group(0) for match in _BARE_URL.finditer(line)]

    cleaned = [target.strip().strip("<>").rstrip(_URL_TAIL).strip() for target in found]
    return [target for target in cleaned if target]


def collect(
    files: list[Path] | None = None,
    *,
    skills: list[str] | None = None,
    unreadable: list[Path] | None = None,
) -> list[Reference]:
    """Every reference in `files`, deduplicated per file, line, and target.

    Without `files`, the markdown :func:`markdown_files` finds, narrowed to
    `skills` when a caller only wants those skills held to the bar.

    `unreadable` collects the files that would not open, the way
    ``datasets.load_dataset`` collects its problems. A caller that passes one
    can say the reference checks over those files were not made; a caller that
    does not gets the old behaviour, which is to carry on over the rest.
    """
    found: list[Reference] = []
    seen: set[tuple[Path, int, str]] = set()
    for path in markdown_files(skills) if files is None else files:
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            # Refusing to run over the rest of the repo because of one file
            # would hide every real broken reference behind it. But a file
            # nobody could read is not a file with no broken references in it,
            # and a caller holding a report open needs to be told which.
            if unreadable is not None:
                unreadable.append(path)
            continue
        for number, line in _prose_lines(text):
            for target in _targets(line):
                key = (path, number, target)
                if key not in seen:
                    seen.add(key)
                    found.append(Reference(path, number, target))
    return found


def anchors(text: str) -> set[str]:
    """Every ``#fragment`` a markdown document offers.

    Headings, slugged the way GitHub slugs them -- lowercased, punctuation
    dropped, spaces hyphenated, repeats suffixed -- plus any ``id`` or ``name``
    an embedded HTML tag declares, which is how a hand-written anchor is
    spelled in a file that also has to render as plain markdown.
    """
    found: set[str] = set()
    counts: dict[str, int] = {}
    fence: str | None = None

    for raw in text.splitlines():
        opener = _FENCE.match(raw)
        if fence is not None:
            closer = opener.group("fence") if opener else ""
            if closer[:1] == fence[:1] and len(closer) >= len(fence):
                fence = None
            continue
        if opener:
            fence = opener.group("fence")
            continue

        found.update(match.group("anchor") for match in _EXPLICIT_ANCHOR.finditer(raw))
        heading = _HEADING.match(raw)
        if not heading:
            continue
        slug = _slug(heading.group("title"))
        if not slug:
            continue
        seen = counts.get(slug, 0)
        counts[slug] = seen + 1
        found.add(slug if not seen else f"{slug}-{seen}")
    return found


def _slug(title: str) -> str:
    """A heading's anchor, by GitHub's rules."""
    text = _HEADING_LINK.sub(r"\g<label>", title)
    text = _INLINE_CODE.sub(lambda match: match.group(0).strip("`"), text)
    text = re.sub(r"[^\w\- ]", "", text.strip().lower(), flags=re.UNICODE)
    return text.replace(" ", "-")


def _where(path: Path, line: int) -> str:
    root = config.active().root
    try:
        shown = path.relative_to(root).as_posix()
    except ValueError:  # a skill outside the repo root
        shown = path.as_posix()
    return f"{shown}:{line}"


def internal_errors(found: list[Reference]) -> list[str]:
    """Local references that resolve to nothing, as human-readable strings.

    The failing half of :func:`internal_results`.
    """
    return checks.failed(internal_results(found))



def results(
    found: list[Reference],
    *,
    skills: list[str] | None = None,
    unreadable: list[Path] | None = None,
) -> list[CheckResult]:
    """A record for every reference check this run made, passed or not.

    `unreadable` is what :func:`collect` could not open. Those files make the
    checks over them unanswerable rather than clean: a skill whose markdown
    nobody could read has no broken references only in the sense that nobody
    looked, and recording that as a pass is the exact failure this record
    exists to prevent.

    External URLs are not here: they are fetched only when asked for, and what
    to record about a check nobody asked for is the caller's to say. See
    :func:`external_results`.
    """
    owners = markdown_owners(skills)
    records = list(internal_results(found, skills))
    root = config.active().root
    for path in unreadable or ():
        where = _shown(path, root)
        records += [
            CheckResult(
                check=check,
                skill=owners.get(path),
                status=checks.INCOMPLETE,
                message=f"{where}: not checked -- the file could not be read.",
                file=where,
            )
            for check in INTERNAL_CHECKS
        ]

    expected: list[tuple[str, str | None]] = []
    for owner in dict.fromkeys(owners.values()):
        expected += [(check, owner) for check in INTERNAL_CHECKS]
    return checks.fill(records, expected)


def _owner(
    reference: Reference,
    cache: dict[Path, str | None],
    scope: list[str] | None = None,
) -> str | None:
    """The skill whose folder holds the file this reference was written in.

    ``None`` for a repo's own prose, which is what ``--docs`` adds. Worked out
    from the path rather than carried on the Reference so that a caller who
    assembled its own file list -- a test, or a narrowed run -- still gets the
    attribution right.

    `scope` narrows the candidates to the skills the run was asked about. It
    matters where one skill's folder sits inside another's: a run scoped to
    the inner skill would otherwise file its findings under the outer one,
    which `markdown_owners` never put in scope. That produced a record whose
    `skill` named a skill the run never checked, a fabricated pass for that
    skill, and a `per_skill` section contradicting the report's own `meta`.
    """
    if reference.source in cache:
        return cache[reference.source]
    # The path as the scan walked it, not its target. `markdown_owners`
    # keys on the unresolved path -- that is what `rglob` hands it -- and
    # it is the one that decides which `(check, skill)` pairs a run
    # expects. Resolving here made the two disagree about a symlinked
    # file: the finding was filed under no skill while the skill whose
    # folder holds the link was recorded as passing, in the same report.
    source = reference.source
    folders = config.active().skills
    if scope is not None:
        wanted = set(scope)
        folders = {name: path for name, path in folders.items() if name in wanted}
    # The nearest enclosing skill, matching `markdown_owners`. Taking the
    # first match in alphabetical order instead made the two disagree, and
    # the one that decides which pairs a run expects is the other one.
    owner = None
    nearest = -1
    for name, folder in sorted(folders.items()):
        try:
            source.relative_to(folder)
        except ValueError:
            continue
        if len(folder.parts) > nearest:
            owner, nearest = name, len(folder.parts)
    cache[reference.source] = owner
    return owner


def internal_results(
    found: list[Reference], skills: list[str] | None = None
) -> list[CheckResult]:
    """Local references that resolve to nothing, with where they were written.

    Failures, plus the anchors that could not be answered because the file
    they point into would not open. Everything else is left to
    :func:`checks.fill`. ``Reference`` has always carried the file, the line
    and the target; the old string return formatted them into a sentence and
    threw the parts away, which is why a report could say what was wrong but
    not where.
    """
    root = config.active().root
    errors: list[CheckResult] = []
    cache: dict[Path, set[str] | None] = {}
    owners: dict[Path, str | None] = {}
    attribute = functools.partial(_result, scope=skills)

    for reference in found:
        if not reference.is_local:
            continue
        parts = reference.parts
        path = urllib.parse.unquote(parts.path)
        fragment = urllib.parse.unquote(parts.fragment)

        if not path:  # `#section`, an anchor into the file it is written in
            target = reference.source
        elif path.startswith("/"):
            # Root-relative, the way it renders on a repository host: from the
            # top of the repo under test, not the top of the filesystem.
            target = root.joinpath(*path.strip("/").split("/"))
        else:
            target = reference.source.parent.joinpath(*path.split("/"))

        if not target.exists():
            errors.append(
                attribute(
                    "reference.internal_target",
                    reference,
                    owners,
                    f"{_where(reference.source, reference.line)}: `{reference.target}` "
                    f"points at `{_shown(target, root)}`, which does not exist.",
                )
            )
            if (
                fragment
                and not _LINE_ANCHOR.match(fragment)
                and target.suffix.lower() in MARKDOWN_SUFFIXES
            ):
                # The link carried a heading anchor and there is no file to
                # look for it in, so that question went unanswered. Only the
                # broken link was recorded here, which left `checks.fill` to
                # write the anchor down as resolved -- and in a repo whose
                # only anchor is this one, the report said every anchor
                # resolved on the strength of having resolved none.
                #
                # Only where the target would have been read at all. A
                # fragment on a `.png`, or on a directory, is the host's
                # business and is skipped even when the target is there --
                # so recording it as unanswered claims a question this
                # harness never asks, and the spurious record would take a
                # genuinely resolving anchor's pass down with it.
                errors.append(
                    attribute(
                        "reference.internal_anchor",
                        reference,
                        owners,
                        f"{_where(reference.source, reference.line)}: not checked "
                        f"-- `{reference.target}` names a heading in "
                        f"`{_shown(target, root)}`, which does not exist.",
                        status=checks.INCOMPLETE,
                    )
                )
            continue

        if not fragment or _LINE_ANCHOR.match(fragment):
            continue
        if target.is_dir() or target.suffix.lower() not in MARKDOWN_SUFFIXES:
            # Only markdown declares anchors this check can see. A fragment on
            # anything else is the host's business.
            continue
        if target not in cache:
            try:
                cache[target] = anchors(target.read_text(encoding="utf-8"))
            except (OSError, UnicodeDecodeError):
                cache[target] = None
        available = cache[target]
        if available is None:
            # The file is there but would not open, so which headings it
            # declares is unknown. `collect`'s `unreadable` list does not
            # cover this: it sees the files this run read as sources, and a
            # link can point at a file outside the scanned scope entirely.
            # Carrying on quietly recorded the anchor check as passed for a
            # file nobody could read, which is the one claim this record
            # exists to stop a green run making.
            errors.append(
                attribute(
                    "reference.internal_anchor",
                    reference,
                    owners,
                    f"{_where(reference.source, reference.line)}: not checked "
                    f"-- `{reference.target}` points into "
                    f"`{_shown(target, root)}`, which could not be read.",
                    status=checks.INCOMPLETE,
                )
            )
            continue
        if fragment not in available:
            errors.append(
                attribute(
                    "reference.internal_anchor",
                    reference,
                    owners,
                    f"{_where(reference.source, reference.line)}: `{reference.target}` "
                    f"points at a heading `#{fragment}` that "
                    f"`{_shown(target, root)}` does not have.",
                )
            )
    return errors


def _result(
    check: str,
    reference: Reference,
    owners: dict[Path, str | None],
    message: str,
    *,
    status: str = checks.FAILED,
    scope: list[str] | None = None,
) -> CheckResult:
    """One reference's record, with the file and line it was written on."""
    return CheckResult(
        check=check,
        skill=_owner(reference, owners, scope),
        status=status,
        message=message,
        file=_shown(reference.source, config.active().root),
        line=reference.line,
    )


def shown(path: Path) -> str:
    """`path` as the repo under test sees it, for a message or a record."""
    return _shown(path, config.active().root)


def _shown(path: Path, root: Path) -> str:
    """`path` as the repo sees it, measured without following links.

    `_where`, which builds the sentence, does not resolve either, so a
    symlinked file used to be named two ways in one record: `file` said
    where the link pointed and `message` said where the link is. The scan
    walked the link, so the link is the honest answer in both.
    """
    try:
        return path.relative_to(root).as_posix()
    except ValueError:
        pass
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def external_errors(
    found: list[Reference],
    *,
    exclude: tuple[str, ...] | list[str] = (),
    jobs: int = DEFAULT_JOBS,
    timeout: float = DEFAULT_TIMEOUT_S,
    retries: int = DEFAULT_RETRIES,
    probe: Callable[[str], str] | None = None,
) -> list[str]:
    """URLs nobody answered for, as human-readable strings.

    The failing half of :func:`external_results`.
    """
    return checks.failed(
        external_results(
            found, exclude=exclude, jobs=jobs, timeout=timeout, retries=retries, probe=probe
        )
    )


def external_results(
    found: list[Reference],
    *,
    exclude: tuple[str, ...] | list[str] = (),
    jobs: int = DEFAULT_JOBS,
    timeout: float = DEFAULT_TIMEOUT_S,
    retries: int = DEFAULT_RETRIES,
    probe: Callable[[str], str] | None = None,
) -> list[CheckResult]:
    """URLs nobody answered for, reported once each with where they came from.

    Recorded repo-wide rather than per skill: one URL is often written in
    several skills, and a record filed under one of them would say link rot
    was that skill's doing.

    `probe` answers "" for a reachable URL and a reason otherwise. It is a
    parameter so the tests can grade this logic without a network, which is
    also the only way they can grade it the same way twice.
    """
    patterns = [re.compile(pattern) for pattern in exclude]
    grouped: dict[str, list[Reference]] = {}
    skipped: set[str] = set()
    for reference in found:
        if not reference.is_external:
            continue
        url = reference.url
        if any(pattern.search(url) for pattern in patterns):
            skipped.add(url)
            continue
        grouped.setdefault(url, []).append(reference)

    # Every URL `--exclude-url` took out, whether it took all of them or
    # some. "Every external URL answered" is a claim about all of them, and
    # an excluded one was not asked -- so the record has to say how many
    # went unasked rather than let `fill` count them as answered. The
    # all-excluded case is the same fact with nothing left over, not a
    # different one.
    withdrawn = (
        [
            CheckResult(
                check="reference.external_url",
                skill=None,
                status=checks.INCOMPLETE,
                message=(
                    f"not checked -- {len(skipped)} external URL(s) are "
                    "excluded by `--exclude-url` and were not fetched: "
                    f"{', '.join(sorted(skipped))}."
                ),
            )
        ]
        if skipped
        else []
    )

    if not grouped:
        return withdrawn

    def check_url(url: str) -> str:
        wait = timeout
        bound = deadline.active()
        if bound is not None:
            leftover = bound.remaining()
            if leftover <= 0:
                return bound.message()
            wait = min(wait, leftover)
        return _probe(url, timeout=wait, retries=retries)

    check = probe or check_url
    # Hosts in parallel, but one request at a time within a host. A checker
    # that opens twenty connections to the same documentation site gets itself
    # throttled, and a throttled request is indistinguishable from link rot --
    # so the impolite version of this check is also the one that lies.
    hosts: dict[str, list[str]] = {}
    for url in sorted(grouped):
        hosts.setdefault(urllib.parse.urlsplit(url).netloc.lower(), []).append(url)

    def check_host(urls: list[str]) -> list[tuple[str, str]]:
        return [(url, check(url)) for url in urls]

    workers = max(1, min(jobs, len(hosts)))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        checked = [pair for batch in pool.map(check_host, hosts.values()) for pair in batch]

    errors: list[CheckResult] = list(withdrawn)
    for url, detail in sorted(checked):
        if not detail:
            continue
        seen = ", ".join(
            _where(reference.source, reference.line) for reference in grouped[url]
        )
        first = grouped[url][0]
        errors.append(
            CheckResult(
                check="reference.external_url",
                skill=None,
                status=checks.FAILED,
                message=f"{url} is unreachable ({detail}). Referenced from: {seen}.",
                # The first place it is written. The sentence names them all;
                # the fields name one, so an editor has somewhere to open.
                file=_shown(first.source, config.active().root),
                line=first.line,
            )
        )
    return errors


def external_urls(found: list[Reference]) -> list[str]:
    """The distinct URLs an external run would fetch. For reporting counts."""
    return sorted({reference.url for reference in found if reference.is_external})


def _probe(url: str, *, timeout: float, retries: int) -> str:
    """Empty when the URL answers, else why it did not."""
    detail = ""
    for attempt in range(retries + 1):
        if attempt:
            time.sleep(RETRY_WAIT_S * attempt)
        detail, retryable = _attempt(url, timeout)
        if not detail or not retryable:
            return detail
    return detail


def _attempt(url: str, timeout: float) -> tuple[str, bool]:
    """One look at a URL: ``(why it failed or "", whether to ask again)``.

    HEAD first because it is cheap, then GET, because a fair number of hosts
    answer HEAD with a refusal -- or with nothing at all until the clock runs
    out -- and the same URL with 200 on GET. Only a URL that neither method
    got an answer out of is reported, and what is reported is what GET said,
    which is the answer a reader following the link would have got.
    """
    detail, retryable = "", False
    for method in ("HEAD", "GET"):
        detail, retryable = _request(url, method, timeout)
        if not detail:
            return "", False
    return detail, retryable


def _request(url: str, method: str, timeout: float) -> tuple[str, bool]:
    """One round trip."""
    request = urllib.request.Request(url, method=method, headers=_HEADERS)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            status = getattr(response, "status", None) or response.getcode()
            if status in ACCEPTED_STATUS:
                return "", False
            return f"HTTP {status}", status in _RETRYABLE_STATUS
    except urllib.error.HTTPError as exc:
        if exc.code in ACCEPTED_STATUS:
            return "", False
        return f"HTTP {exc.code}", exc.code in _RETRYABLE_STATUS
    except urllib.error.URLError as exc:
        return f"{exc.reason}", True
    except ValueError as exc:  # a URL urllib will not even attempt
        return f"{exc}", False
    except OSError as exc:  # timeouts, resets, TLS failures
        return f"{exc}", True
