# Copyright Advanced Micro Devices, Inc.
#
# SPDX-License-Identifier: MIT

"""Check that every commit a pull request adds is signed off and signed.

    python tools/verify_commits.py --base origin/main
    python tools/verify_commits.py --base origin/main --head <sha> --github amd/skillgauge

Two properties, per commit in `<base>..<head>`:

* **Sign-off.** A `Signed-off-by:` trailer, as `git commit -s` writes it, by
  the commit's author or committer: whoever certifies the Developer
  Certificate of Origin (https://developercertificate.org) has to be someone
  who made the commit. Matched on email address, case-insensitively, and read
  with git's own trailer parser, so a line that merely looks like a trailer in
  the middle of a message does not count. A merge commit is exempt: the
  commits it brings in carry their own. The exemption is by parent count
  alone, so what a merge itself changes, such as a conflict resolution, is
  not held to a sign-off, and a squash merge folds that change into the
  commit that lands on `main`, which this check never sees because it runs
  on the pull request's range. A merge still needs a signature. This is not
  the DCO GitHub App's rule, which also matches the name, accepts the line
  anywhere in the message, and exempts bot authors; no commit is exempt here
  for being a bot's.
* **Signature.** Locally, the commit object has to carry one -- presence, not
  validity, because checking validity needs the signer's key, which a
  contributor's machine need not have. With `--github`, GitHub's own verdict
  is used instead (`verification.verified` on the commit), which is the one
  branch protection on `main` enforces at merge.

Exit 0 when every commit passes and 1 when any fails. Exit 2 when nothing
could be decided -- the range could not be read, or GitHub could not be asked
about a commit -- which is never reported as a pass, nor as a signing problem.

Standard library only, and no shell: the unit suite runs it on Windows.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import urllib.request
from dataclasses import dataclass, field
from typing import Callable

REMEDIATION = """\
To fix:
- Sign-off: `git commit --amend -s --no-edit` for the last commit, or
  `git rebase --signoff <base>` for the whole branch, then force-push. The
  sign-off has to carry the email address of the commit's author or committer.
- Signature: enable signing once, for example with an SSH key:
      git config --global gpg.format ssh
      git config --global user.signingkey ~/.ssh/id_ed25519.pub
      git config --global commit.gpgsign true
  then re-sign the branch with `git rebase --exec 'git commit --amend --no-edit -S' <base>`.
- GitHub "Verified": add the same key to your GitHub account as a signing key,
  and commit with an email address verified on that account.
"""

_CONTROL = re.compile(r"[\x00-\x1f\x7f]")
_EMAIL = re.compile(r"<([^<>]+)>\s*$")


class RangeError(Exception):
    """The commits to check could not be listed."""


@dataclass
class Commit:
    sha: str
    subject: str
    is_merge: bool
    signoffs: list[str]
    signed: bool
    author_email: str = ""
    committer_email: str = ""
    verified: bool | None = None  # GitHub's verdict, when asked for
    reason: str = ""  # GitHub's reason, when not verified
    unknown: str = ""  # why GitHub could not be asked, when it could not
    problems: list[str] = field(default_factory=list)


def clean(text: str) -> str:
    """One printable line that the runner reads as text, never as a command.

    Control characters would let a subject start a line of its own, and a
    line starting `::` is a workflow command. The runner's older syntax,
    `##[command]`, is matched anywhere in a line, so it is broken up as well.
    """
    return _CONTROL.sub(" ", text).replace("##[", "# #[")


def escape_data(text: str) -> str:
    """A workflow command's message, as `@actions/core` escapes it."""
    return text.replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")


def escape_property(text: str) -> str:
    """A workflow command's property: the runner splits them on `,`."""
    return escape_data(text).replace(":", "%3A").replace(",", "%2C")


def signoff_emails(commit: Commit) -> set[str]:
    emails = set()
    for line in commit.signoffs:
        match = _EMAIL.search(line)
        if match:
            emails.add(match.group(1).strip().lower())
    return emails


def evaluate(commits: list[Commit], *, github: bool) -> list[Commit]:
    """Fill in each commit's problems; return the commits that have any.

    A commit GitHub could not be asked about has no signature problem: it is
    undecided (`commit.unknown`), which the caller reports on its own.
    """
    failing = []
    for commit in commits:
        commit.problems = []
        if not commit.is_merge:
            emails = signoff_emails(commit)
            if not commit.signoffs:
                commit.problems.append("no Signed-off-by trailer")
            elif not emails:
                commit.problems.append("Signed-off-by carries no <email address>")
            elif not emails & {
                commit.author_email.lower(),
                commit.committer_email.lower(),
            }:
                commit.problems.append(
                    f"Signed-off-by is not the author ({commit.author_email}) or committer"
                )
        if github:
            if commit.unknown:
                pass
            elif commit.verified is not True:
                why = f" ({commit.reason})" if commit.reason else ""
                commit.problems.append(f"GitHub does not show it as Verified{why}")
        elif not commit.signed:
            commit.problems.append("not signed")
        if commit.problems:
            failing.append(commit)
    return failing


def git(*args: str, cwd: str | None = None) -> str:
    # `replace`: a message that is not UTF-8 is still a commit to check.
    done = subprocess.run(
        ["git", *args], cwd=cwd, capture_output=True, text=True, encoding="utf-8", errors="replace"
    )
    if done.returncode != 0:
        raise RangeError(f"git {' '.join(args)}: {done.stderr.strip()}")
    return done.stdout


def has_signature(sha: str, cwd: str | None = None) -> bool:
    """Whether the commit object carries a signature header at all."""
    headers = git("cat-file", "commit", sha, cwd=cwd).split("\n\n", 1)[0]
    return any(line.startswith("gpgsig") for line in headers.splitlines())


def collect(base: str, head: str, cwd: str | None = None) -> list[Commit]:
    """The commits in `base..head`, oldest first."""
    # `rev-list` would fail on a missing ref too, but with a message about the
    # range; this names the ref, and refuses one that is not a commit.
    for ref in (base, head):
        try:
            git("rev-parse", "--verify", "--quiet", f"{ref}^{{commit}}", cwd=cwd)
        except RangeError:
            raise RangeError(f"{ref!r} does not name a commit here") from None
    listing = git("rev-list", "--reverse", "--parents", f"{base}..{head}", cwd=cwd)
    commits = []
    for line in listing.splitlines():
        sha, *parents = line.split()
        fields = git("log", "-1", "--format=%ae%x00%ce%x00%s", sha, cwd=cwd)
        author_email, committer_email, subject = fields.rstrip("\n").split("\0", 2)
        trailers = git(
            "log", "-1", "--format=%(trailers:key=Signed-off-by,valueonly,unfold)", sha, cwd=cwd
        )
        commits.append(
            Commit(
                sha=sha,
                subject=clean(subject),
                is_merge=len(parents) > 1,
                signoffs=[t.strip() for t in trailers.splitlines() if t.strip()],
                signed=has_signature(sha, cwd=cwd),
                author_email=clean(author_email),
                committer_email=clean(committer_email),
            )
        )
    return commits


def github_verification(repo: str, sha: str, token: str | None) -> tuple[bool, str]:
    """GitHub's `(verified, reason)` for one commit."""
    request = urllib.request.Request(
        f"https://api.github.com/repos/{repo}/commits/{sha}",
        headers={"Accept": "application/vnd.github+json", "X-GitHub-Api-Version": "2022-11-28"},
    )
    if token:
        request.add_header("Authorization", f"Bearer {token}")
    with urllib.request.urlopen(request, timeout=30) as response:
        verification = json.load(response)["commit"]["verification"]
    return bool(verification.get("verified")), str(verification.get("reason") or "")


def table_cell(text: str) -> str:
    return text.replace("\\", "\\\\").replace("|", "\\|")


def state(commit: Commit) -> str:
    parts = list(commit.problems)
    if commit.unknown:
        parts.append(f"could not ask GitHub: {commit.unknown}")
    return "; ".join(parts)


def report(
    commits: list[Commit], failing: list[Commit], undecided: list[Commit], *, github: bool
) -> str:
    """The markdown table for the job summary."""
    signature = "GitHub Verified" if github else "Signed"
    rows = [
        f"| Commit | Subject | Sign-off | {signature} | Problems |",
        "| --- | --- | --- | --- | --- |",
    ]
    for c in commits:
        signoff = "merge (exempt)" if c.is_merge else ("yes" if c.signoffs else "**no**")
        if github and c.unknown:
            signature_cell = "unknown"
        else:
            signature_cell = "yes" if (c.verified if github else c.signed) else "**no**"
        cells = [f"`{c.sha[:10]}`", table_cell(c.subject), signoff, signature_cell,
                 table_cell(state(c))]
        rows.append("| " + " | ".join(cells) + " |")
    lines = []
    if failing:
        lines.append(f"**FAILED**: {len(failing)} of {len(commits)} commit(s) fail.")
    if undecided:
        lines.append(
            f"**UNDECIDED, re-run the job**: GitHub could not be asked about "
            f"{len(undecided)} commit(s)."
        )
    verdict = " ".join(lines) or f"**PASSED**: all {len(commits)} commit(s) are signed off and signed."
    return "## Commit sign-off and signatures\n\n" + verdict + "\n\n" + "\n".join(rows) + "\n"


def main(
    argv: list[str] | None = None,
    *,
    verify: Callable[[str, str, str | None], tuple[bool, str]] = github_verification,
) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--base", required=True, help="the commit or ref the branch starts from")
    parser.add_argument("--head", default="HEAD")
    parser.add_argument("--repo-dir", default=None, help="the git checkout (default: cwd)")
    parser.add_argument(
        "--github",
        metavar="OWNER/REPO",
        help="use GitHub's Verified status instead of local signature presence",
    )
    args = parser.parse_args(argv)
    # A subject in any script must print, whatever the console's encoding.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    try:
        commits = collect(args.base, args.head, cwd=args.repo_dir)
    except RangeError as error:
        print(f"Could not list the commits to check -- nothing was verified.\n{error}")
        return 2
    if not commits:
        print(f"No commits in {args.base}..{args.head}: nothing to check.")
        return 0

    github = bool(args.github)
    if github:
        token = os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN")
        for commit in commits:
            try:
                verified, reason = verify(args.github, commit.sha, token)
                commit.verified, commit.reason = verified, clean(reason)
            except Exception as error:  # noqa: BLE001 -- recorded and reported, never a pass
                commit.unknown = clean(str(error)) or type(error).__name__

    failing = evaluate(commits, github=github)
    on_actions = os.environ.get("GITHUB_ACTIONS") == "true"
    for commit in commits:
        text = state(commit) or "ok"
        print(f"{commit.sha[:10]} {commit.subject}: {text}")
        if text != "ok" and on_actions:
            # The title is what the Checks list shows: a finding and a gap in
            # what could be asked must not look alike there.
            verdict = "FAILED" if commit.problems else "UNDECIDED, re-run the job"
            title = escape_property(f"{verdict}: commit {commit.sha[:10]}")
            print(f"::error title={title}::{escape_data(text)}")

    undecided = [c for c in commits if c.unknown]
    # A definite problem on any commit outranks not knowing about another.
    definite = failing
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as handle:
            handle.write(report(commits, failing, undecided, github=github))
            if definite:
                handle.write("\n```text\n" + REMEDIATION + "```\n")

    if undecided:
        print(
            f"\nGitHub could not be asked about {len(undecided)} commit(s), so their "
            "signatures are unknown. Re-run the job; that part is not a finding about them."
        )
    if definite:
        print(f"\n{len(definite)} of {len(commits)} commit(s) fail.\n\n{REMEDIATION}")
        return 1
    if undecided:
        return 2
    print(f"\nAll {len(commits)} commit(s) are signed off and signed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
