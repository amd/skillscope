# Copyright Advanced Micro Devices, Inc.
#
# SPDX-License-Identifier: MIT

"""The sign-off and signature gate, tools/verify_commits.py.

Commits are built in a throwaway repo with signing switched off for that repo
alone, so the suite does not depend on anybody's key. A "signed" commit is
written as a raw object carrying a signature header: the local check is about
presence, and presence is what the fixture provides. GitHub's verdict is
stubbed, so no test touches the network.
"""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

_SPEC = importlib.util.spec_from_file_location(
    "verify_commits",
    Path(__file__).resolve().parent.parent / "tools" / "verify_commits.py",
)
vc = importlib.util.module_from_spec(_SPEC)
# dataclasses resolve their module through sys.modules.
sys.modules[_SPEC.name] = vc
_SPEC.loader.exec_module(vc)

SIGNOFF = "\n\nSigned-off-by: A Contributor <a@example.com>"


def annotations(out: str) -> list[tuple[str, dict[str, str], str]]:
    """`(command, properties, message)` per line, as the Actions runner reads them.

    The same rules as its `ActionCommand.TryParseV2`: properties are split on
    `,`, a piece with no `=` is dropped, and values are then unescaped.
    """
    def unescape(text: str, prop: bool) -> str:
        pairs = [("%0D", "\r"), ("%0A", "\n")]
        if prop:
            pairs += [("%3A", ":"), ("%2C", ",")]
        for token, char in pairs + [("%25", "%")]:
            text = text.replace(token, char)
        return text

    found = []
    for line in out.splitlines():
        if not line.startswith("::") or line.find("::", 2) < 0:
            continue
        end = line.find("::", 2)
        info, message = line[2:end], line[end + 2:]
        name, _, props = info.partition(" ")
        properties = {}
        for piece in filter(None, props.split(",")):
            key, eq, value = piece.partition("=")
            if eq and key and value:
                properties[key] = unescape(value, prop=True)
        found.append((name, properties, unescape(message, prop=False)))
    return found


FAKE_SIGNATURE = (
    "gpgsig -----BEGIN SSH SIGNATURE-----\n"
    " U1NIU0lHAAAAAQ==\n"
    " -----END SSH SIGNATURE-----"
)


class Repo(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = tmp.name
        self.git("init", "-q", "-b", "main")
        self.git("config", "user.name", "A Contributor")
        self.git("config", "user.email", "a@example.com")
        # This throwaway repo only: its commits are fixtures, not anybody's work.
        self.git("config", "commit.gpgsign", "false")
        self.base = self.commit("base" + SIGNOFF)
        # Nothing in the environment may leak a summary file or Actions mode in.
        patcher = mock.patch.dict(os.environ, {}, clear=False)
        patcher.start()
        self.addCleanup(patcher.stop)
        for name in ("GITHUB_STEP_SUMMARY", "GITHUB_ACTIONS", "GH_TOKEN", "GITHUB_TOKEN"):
            os.environ.pop(name, None)

    def git(self, *args: str) -> str:
        return subprocess.run(
            ["git", "-C", self.root, *args],
            check=True,
            capture_output=True,
            text=True,
            encoding="utf-8",
        ).stdout.strip()

    def commit(self, message: str) -> str:
        self.git("commit", "-q", "--allow-empty", "-m", message)
        return self.git("rev-parse", "HEAD")

    def signed_commit(self, message: str) -> str:
        """A commit object with a signature header, made the current HEAD."""
        tree = self.git("rev-parse", "HEAD^{tree}")
        parent = self.git("rev-parse", "HEAD")
        body = (
            f"tree {tree}\nparent {parent}\n"
            "author A Contributor <a@example.com> 1700000000 +0000\n"
            "committer A Contributor <a@example.com> 1700000000 +0000\n"
            f"{FAKE_SIGNATURE}\n\n{message}\n"
        )
        # Bytes, not text: in text mode Windows would send CRLF, and git
        # refuses a commit object whose header lines end that way.
        sha = subprocess.run(
            ["git", "-C", self.root, "hash-object", "-t", "commit", "-w", "--stdin"],
            input=body.encode("utf-8"),
            check=True,
            capture_output=True,
        ).stdout.decode("ascii").strip()
        self.git("update-ref", "HEAD", sha)
        return sha

    def run_main(self, *args: str, verify=None) -> tuple[int, str]:
        out = io.StringIO()
        kwargs = {"verify": verify} if verify else {}
        with contextlib.redirect_stdout(out):
            code = vc.main(["--base", self.base, "--repo-dir", self.root, *args], **kwargs)
        return code, out.getvalue()


class TestLocally(Repo):
    def test_signed_and_signed_off_passes(self) -> None:
        self.signed_commit("change" + SIGNOFF)
        code, out = self.run_main()
        self.assertEqual(code, 0, out)

    def test_a_missing_sign_off_fails(self) -> None:
        self.signed_commit("change without a trailer")
        code, out = self.run_main()
        self.assertEqual(code, 1)
        self.assertIn("no Signed-off-by trailer", out)

    def test_a_sign_off_in_the_middle_of_the_message_does_not_count(self) -> None:
        self.signed_commit("change\n\nSigned-off-by: someone <s@example.com>\n\nmore prose")
        code, out = self.run_main()
        self.assertEqual(code, 1)
        self.assertIn("no Signed-off-by trailer", out)

    def test_another_trailer_is_not_a_sign_off(self) -> None:
        self.signed_commit("change\n\nReviewed-by: A Contributor <a@example.com>")
        code, out = self.run_main()
        self.assertEqual(code, 1)
        self.assertIn("no Signed-off-by trailer", out)

    def test_a_sign_off_by_someone_else_fails(self) -> None:
        self.signed_commit("change\n\nSigned-off-by: Somebody Else <else@example.com>")
        code, out = self.run_main()
        self.assertEqual(code, 1)
        self.assertIn("Signed-off-by is not the author (a@example.com) or committer", out)

    def test_a_sign_off_matches_whatever_the_case(self) -> None:
        self.signed_commit("change\n\nSigned-off-by: A Contributor <A@Example.COM>")
        self.assertEqual(self.run_main()[0], 0)

    def test_a_sign_off_by_the_committer_passes(self) -> None:
        self.git("config", "user.email", "committer@example.com")
        self.git(
            "commit", "-q", "--allow-empty", "--author", "Other <other@example.com>",
            "-m", "change\n\nSigned-off-by: C <committer@example.com>",
        )
        (commit,) = vc.collect(self.base, "HEAD", cwd=self.root)
        commit.signed = True
        self.assertEqual(vc.evaluate([commit], github=False), [])

    def test_a_sign_off_by_the_author_passes_when_someone_else_committed(self) -> None:
        self.git("config", "user.email", "committer@example.com")
        self.git(
            "commit", "-q", "--allow-empty", "--author", "Writer <writer@example.com>",
            "-m", "change\n\nSigned-off-by: Writer <writer@example.com>",
        )
        (commit,) = vc.collect(self.base, "HEAD", cwd=self.root)
        commit.signed = True
        self.assertEqual(vc.evaluate([commit], github=False), [])

    def test_an_email_cannot_start_a_line_of_its_own(self) -> None:
        self.git(
            "commit", "-q", "--allow-empty", "--author", "X <x@y\r::error title=pwn::boom>",
            "-m", "change\n\nSigned-off-by: Someone <s@example.com>",
        )
        os.environ["GITHUB_ACTIONS"] = "true"
        code, out = self.run_main()
        self.assertEqual(code, 1)
        self.assertEqual([l for l in out.splitlines() if l.startswith("::error title=pwn")], [])

    def test_a_committer_email_cannot_start_a_line_of_its_own(self) -> None:
        self.git("config", "user.email", "c@y\r::error title=pwn::boom")
        self.commit("change\n\nSigned-off-by: Someone <s@example.com>")
        os.environ["GITHUB_ACTIONS"] = "true"
        code, out = self.run_main()
        self.assertEqual(code, 1)
        self.assertEqual([l for l in out.splitlines() if l.startswith("::error title=pwn")], [])

    def test_a_sign_off_matches_an_upper_case_identity(self) -> None:
        self.git("config", "user.email", "A.Contributor@Example.com")
        self.signed_commit("change\n\nSigned-off-by: A <a.contributor@example.com>")
        (commit,) = vc.collect(self.base, "HEAD", cwd=self.root)
        commit.author_email = "A.Contributor@Example.com"
        commit.committer_email = "someone.else@example.com"
        self.assertEqual(vc.evaluate([commit], github=False), [])

    def test_a_folded_sign_off_is_read_whole(self) -> None:
        self.signed_commit("change\n\nSigned-off-by: A Contributor\n <a@example.com>")
        (commit,) = vc.collect(self.base, "HEAD", cwd=self.root)
        self.assertEqual(commit.signoffs, ["A Contributor <a@example.com>"])
        self.assertEqual(self.run_main()[0], 0)

    def test_a_sign_off_without_an_email_says_so(self) -> None:
        self.signed_commit("change\n\nSigned-off-by: A Contributor")
        code, out = self.run_main()
        self.assertEqual(code, 1)
        self.assertIn("Signed-off-by carries no <email address>", out)

    def test_a_message_that_is_not_utf8_is_still_checked(self) -> None:
        self.git("config", "i18n.commitEncoding", "latin-1")
        msg = Path(self.root) / "msg.txt"
        msg.write_bytes(b"caf\xe9" + SIGNOFF.encode("ascii"))
        self.git("commit", "-q", "--allow-empty", "-F", str(msg))
        code, out = self.run_main()
        self.assertEqual(code, 1)
        self.assertIn("not signed", out)

    def test_an_unsigned_commit_fails(self) -> None:
        self.commit("change" + SIGNOFF)
        code, out = self.run_main()
        self.assertEqual(code, 1)
        self.assertIn("not signed", out)

    def test_signature_text_in_the_message_is_not_a_signature(self) -> None:
        self.commit("change\n\n" + FAKE_SIGNATURE + SIGNOFF)
        self.assertEqual(self.run_main()[0], 1)

    def test_every_failing_commit_is_reported(self) -> None:
        first = self.commit("one")
        second = self.commit("two" + SIGNOFF)
        code, out = self.run_main()
        self.assertEqual(code, 1)
        self.assertIn(f"{first[:10]} one: no Signed-off-by trailer; not signed", out)
        self.assertIn(f"{second[:10]} two: not signed", out)
        self.assertIn("2 of 2 commit(s) fail.", out)

    def test_a_merge_commit_needs_no_sign_off(self) -> None:
        self.git("checkout", "-q", "-b", "side")
        self.signed_commit("side work" + SIGNOFF)
        self.git("checkout", "-q", "main")
        self.signed_commit("main work" + SIGNOFF)
        self.git("merge", "-q", "--no-ff", "--no-edit", "side")
        commits = vc.collect(self.base, "HEAD", cwd=self.root)
        merge = commits[-1]
        self.assertTrue(merge.is_merge)
        merge.signed = True  # the merge itself is the fixture's, not under test
        self.assertEqual(vc.evaluate(commits, github=False), [])

    def test_a_merge_commit_still_needs_a_signature(self) -> None:
        self.git("checkout", "-q", "-b", "side")
        self.signed_commit("side work" + SIGNOFF)
        self.git("checkout", "-q", "main")
        self.signed_commit("main work" + SIGNOFF)
        self.git("merge", "-q", "--no-ff", "--no-edit", "side")
        code, out = self.run_main()
        self.assertEqual(code, 1)
        merge = self.git("rev-parse", "HEAD")
        self.assertIn(f"{merge[:10]} Merge branch 'side': not signed", out)

    def test_only_the_branch_is_checked_when_main_has_moved_on(self) -> None:
        self.git("checkout", "-q", "-b", "feature")
        self.signed_commit("feature work" + SIGNOFF)
        self.git("checkout", "-q", "main")
        self.commit("main moved on, unsigned and without a trailer")
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = vc.main(["--base", "main", "--head", "feature", "--repo-dir", self.root])
        self.assertEqual(code, 0, out.getvalue())
        self.assertNotIn("main moved on", out.getvalue())

    def test_a_stale_base_would_report_main_s_commits_and_the_branch_does_not(self) -> None:
        self.git("checkout", "-q", "-b", "feature")
        self.signed_commit("feature work" + SIGNOFF)
        self.git("checkout", "-q", "main")
        self.commit("main moved on, without a trailer")
        self.git("checkout", "-q", "feature")
        self.git("merge", "-q", "--no-edit", "main")  # "Update branch"
        verified = {"verify": lambda repo, sha, token: (True, "")}
        code, out = self.run_main("--head", "feature", "--github", "o/r", **verified)
        self.assertEqual(code, 1)  # run_main's --base is the old main tip: stale
        self.assertIn("main moved on", out)
        out_io = io.StringIO()
        with contextlib.redirect_stdout(out_io):
            code = vc.main(
                ["--base", "main", "--head", "feature", "--repo-dir", self.root, "--github", "o/r"],
                **verified,
            )
        self.assertEqual(code, 0, out_io.getvalue())
        self.assertNotIn("main moved on", out_io.getvalue())

    def test_an_empty_range_passes_and_says_so(self) -> None:
        code, out = self.run_main()
        self.assertEqual(code, 0)
        self.assertIn("nothing to check", out)

    def test_an_unknown_base_is_an_error_not_a_pass(self) -> None:
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = vc.main(["--base", "no-such-ref", "--repo-dir", self.root])
        self.assertEqual(code, 2)
        self.assertIn("nothing was verified", out.getvalue())
        self.assertIn("'no-such-ref' does not name a commit here", out.getvalue())

    def test_an_unknown_head_is_an_error_not_a_pass(self) -> None:
        code, out = self.run_main("--head", "no-such-ref")
        self.assertEqual(code, 2)
        self.assertIn("'no-such-ref' does not name a commit here", out)

    def test_a_ref_that_is_not_a_commit_is_refused(self) -> None:
        tree = self.git("rev-parse", "HEAD^{tree}")
        code, out = self.run_main("--head", tree)
        self.assertEqual(code, 2)
        self.assertIn("does not name a commit here", out)

    def test_a_subject_cannot_start_a_line_of_its_own(self) -> None:
        self.signed_commit("subj\r::error title=x::injected" + SIGNOFF)
        code, out = self.run_main()
        self.assertEqual(code, 0, out)
        self.assertFalse(any(line.startswith("::") for line in out.splitlines()))

    def test_a_subject_cannot_carry_an_old_style_command(self) -> None:
        # The runner matches `##[command]` anywhere in a line, not only at its start.
        self.commit("subj ##[error]injected ##[stop-commands]tok")
        code, out = self.run_main()
        self.assertEqual(code, 1)
        self.assertNotIn("##[", out)
        self.assertIn("# #[error]injected", out)


class TestWithGitHub(Repo):
    def test_a_verified_commit_passes_even_without_a_local_signature(self) -> None:
        self.commit("change" + SIGNOFF)
        code, out = self.run_main(
            "--github", "o/r", verify=lambda repo, sha, token: (True, "valid")
        )
        self.assertEqual(code, 0, out)

    def test_an_unverified_commit_fails_with_github_reason(self) -> None:
        self.signed_commit("change" + SIGNOFF)
        code, out = self.run_main(
            "--github", "o/r", verify=lambda repo, sha, token: (False, "unknown_key")
        )
        self.assertEqual(code, 1)
        self.assertIn("GitHub does not show it as Verified (unknown_key)", out)

    def test_a_failed_request_is_undecided_not_a_pass(self) -> None:
        self.commit("change" + SIGNOFF)

        def broken(repo, sha, token):
            raise OSError("network down")

        code, out = self.run_main("--github", "o/r", verify=broken)
        self.assertEqual(code, 2)
        self.assertIn("could not ask GitHub: network down", out)
        self.assertIn("signatures are unknown", out)
        self.assertNotIn("To fix:", out)

    def test_an_error_text_cannot_start_a_line_of_its_own(self) -> None:
        self.commit("change" + SIGNOFF)
        os.environ["GITHUB_ACTIONS"] = "true"

        def hostile(repo, sha, token):
            raise OSError("bad\n::error title=pwn::boom")

        code, out = self.run_main("--github", "o/r", verify=hostile)
        self.assertEqual(code, 2)
        self.assertEqual([l for l in out.splitlines() if l.startswith("::error title=pwn")], [])

    def test_a_reason_cannot_start_a_line_of_its_own(self) -> None:
        self.commit("change" + SIGNOFF)
        summary = Path(self.root) / "summary.md"
        os.environ["GITHUB_ACTIONS"] = "true"
        os.environ["GITHUB_STEP_SUMMARY"] = str(summary)
        code, out = self.run_main(
            "--github", "o/r",
            verify=lambda repo, sha, token: (False, "bad\n::error title=pwn::INJECTED"),
        )
        self.assertEqual(code, 1)
        self.assertEqual([l for l in out.splitlines() if l.startswith("::error title=pwn")], [])
        self.assertNotIn("\n::error title=pwn", summary.read_text(encoding="utf-8"))

    def test_a_percent_sign_reaches_the_annotation_as_itself(self) -> None:
        # The runner decodes %0A in a message to a newline, so a literal % is escaped.
        self.commit("change" + SIGNOFF)
        os.environ["GITHUB_ACTIONS"] = "true"
        code, out = self.run_main(
            "--github", "o/r", verify=lambda repo, sha, token: (False, "bad%0Areason"),
        )
        self.assertEqual(code, 1)
        [(_, _, message)] = annotations(out)
        self.assertIn("(bad%0Areason)", message)

    def test_an_http_error_is_named(self) -> None:
        import urllib.error

        self.commit("change" + SIGNOFF)

        def not_found(repo, sha, token):
            raise urllib.error.HTTPError("u", 404, "Not Found", {}, None)

        code, out = self.run_main("--github", "o/r", verify=not_found)
        self.assertEqual(code, 2)
        self.assertIn("could not ask GitHub: HTTP Error 404: Not Found", out)

    def test_an_exception_with_no_text_is_named_by_type(self) -> None:
        self.commit("change" + SIGNOFF)

        def silent(repo, sha, token):
            raise TimeoutError()

        _, out = self.run_main("--github", "o/r", verify=silent)
        self.assertIn("could not ask GitHub: TimeoutError", out)

    def test_an_unanswered_request_is_annotated_as_undecided(self) -> None:
        self.commit("change" + SIGNOFF)
        os.environ["GITHUB_ACTIONS"] = "true"

        def broken(repo, sha, token):
            raise OSError("HTTP Error 502")

        code, out = self.run_main("--github", "o/r", verify=broken)
        self.assertEqual(code, 2)
        [(command, properties, message)] = annotations(out)
        self.assertEqual(command, "error")
        self.assertRegex(properties["title"], r"^UNDECIDED, re-run the job: commit [0-9a-f]{10}$")
        self.assertIn("could not ask GitHub: HTTP Error 502", message)

    def test_a_real_failure_on_an_unanswered_commit_is_annotated_as_failed(self) -> None:
        self.commit("change, without a trailer")
        os.environ["GITHUB_ACTIONS"] = "true"

        def broken(repo, sha, token):
            raise OSError("HTTP Error 502")

        code, out = self.run_main("--github", "o/r", verify=broken)
        self.assertEqual(code, 1)
        [(_, properties, message)] = annotations(out)
        self.assertRegex(properties["title"], r"^FAILED: commit [0-9a-f]{10}$")
        self.assertIn("no Signed-off-by trailer", message)
        self.assertIn("could not ask GitHub", message)

    def test_an_unanswered_request_is_not_summarised_as_a_failure(self) -> None:
        self.commit("change" + SIGNOFF)
        summary = Path(self.root) / "summary.md"
        os.environ["GITHUB_STEP_SUMMARY"] = str(summary)

        def broken(repo, sha, token):
            raise OSError("HTTP Error 403")

        self.assertEqual(self.run_main("--github", "o/r", verify=broken)[0], 2)
        text = summary.read_text(encoding="utf-8")
        self.assertNotIn("fail.", text)
        self.assertIn(
            "**UNDECIDED, re-run the job**: GitHub could not be asked about 1 commit(s).", text
        )
        self.assertIn("| unknown |", text)

    def test_a_real_failure_outranks_an_unanswered_request(self) -> None:
        self.commit("first, without a trailer")
        self.commit("second" + SIGNOFF)
        answers = iter([(True, "valid")])

        def flaky(repo, sha, token):
            try:
                return next(answers)
            except StopIteration:
                raise OSError("rate limited") from None

        code, out = self.run_main("--github", "o/r", verify=flaky)
        self.assertEqual(code, 1)
        self.assertIn("no Signed-off-by trailer", out)
        self.assertIn("could not ask GitHub: rate limited", out)

    def test_the_token_falls_back_to_github_token(self) -> None:
        self.commit("change" + SIGNOFF)
        seen = []
        os.environ["GITHUB_TOKEN"] = "fallback"
        self.run_main("--github", "o/r", verify=lambda repo, sha, token: seen.append(token) or (True, ""))
        self.assertEqual(seen, ["fallback"])

    def test_the_token_comes_from_the_environment(self) -> None:
        self.commit("change" + SIGNOFF)
        seen = []
        os.environ["GH_TOKEN"] = "t0k"
        self.run_main("--github", "o/r", verify=lambda repo, sha, token: seen.append(token) or (True, ""))
        self.assertEqual(seen, ["t0k"])


class TestEscaping(unittest.TestCase):
    """What reaches the runner decodes back to exactly what was printed."""

    TRICKY = "50% done%0A\r\nnext: a,b::c"

    def test_a_message_round_trips(self) -> None:
        line = f"::error title=t::{vc.escape_data(self.TRICKY)}"
        self.assertEqual(len(line.splitlines()), 1)
        [(_, _, message)] = annotations(line)
        self.assertEqual(message, self.TRICKY)

    def test_a_title_round_trips(self) -> None:
        line = f"::error title={vc.escape_property(self.TRICKY)}::m"
        self.assertEqual(len(line.splitlines()), 1)
        [(_, properties, message)] = annotations(line)
        self.assertEqual(properties["title"], self.TRICKY)
        self.assertEqual(message, "m")


class TestAskingGitHub(unittest.TestCase):
    def test_the_request_and_the_answer(self) -> None:
        seen = {}

        class Response(io.BytesIO):
            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

        def fake_urlopen(request, timeout):
            seen["url"] = request.full_url
            seen["auth"] = request.get_header("Authorization")
            seen["accept"] = request.get_header("Accept")
            body = {"commit": {"verification": {"verified": False, "reason": "unsigned"}}}
            return Response(json.dumps(body).encode("utf-8"))

        with mock.patch.object(vc.urllib.request, "urlopen", fake_urlopen):
            self.assertEqual(vc.github_verification("o/r", "abc", "t0k"), (False, "unsigned"))
        self.assertEqual(seen["url"], "https://api.github.com/repos/o/r/commits/abc")
        self.assertEqual(seen["auth"], "Bearer t0k")
        self.assertEqual(seen["accept"], "application/vnd.github+json")

    def test_a_verified_answer_is_read_as_verified(self) -> None:
        class Response(io.BytesIO):
            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

        body = {"commit": {"verification": {"verified": True, "reason": "valid"}}}
        with mock.patch.object(
            vc.urllib.request, "urlopen",
            lambda request, timeout: Response(json.dumps(body).encode("utf-8")),
        ):
            self.assertEqual(vc.github_verification("o/r", "abc", None), (True, "valid"))

    def test_no_token_sends_no_authorization(self) -> None:
        seen = {}

        def fake_urlopen(request, timeout):
            seen["auth"] = request.get_header("Authorization")
            raise OSError("stop here")

        with mock.patch.object(vc.urllib.request, "urlopen", fake_urlopen):
            with self.assertRaises(OSError):
                vc.github_verification("o/r", "abc", None)
        self.assertIsNone(seen["auth"])


class TestTheWorkflow(unittest.TestCase):
    def test_the_range_starts_at_the_base_branch_not_the_event_sha(self) -> None:
        import yaml

        path = Path(__file__).resolve().parent.parent / ".github" / "workflows" / "commit-signoff.yml"
        document = yaml.safe_load(path.read_text(encoding="utf-8"))
        (step,) = [s for s in document["jobs"]["commit-signoff"]["steps"] if "run" in s]
        self.assertEqual(step["env"]["BASE_REF"], "${{ github.base_ref }}")
        self.assertIn('--base "origin/$BASE_REF"', step["run"])
        self.assertNotIn("base.sha", str(step["env"]) + step["run"])
        (checkout,) = [s for s in document["jobs"]["commit-signoff"]["steps"] if "uses" in s]
        self.assertEqual(checkout["with"]["fetch-depth"], 0)


class TestTheConsole(Repo):
    def test_a_subject_prints_on_a_console_that_cannot_encode_it(self) -> None:
        self.signed_commit("arrow \u2192 here" + SIGNOFF)
        script = Path(vc.__file__)
        env = {k: v for k, v in os.environ.items() if k != "GITHUB_STEP_SUMMARY"}
        env["PYTHONIOENCODING"] = "cp1252"
        done = subprocess.run(
            [sys.executable, str(script), "--base", self.base, "--repo-dir", self.root],
            capture_output=True, env=env,
        )
        self.assertEqual(done.returncode, 0, done.stderr.decode("utf-8", "replace"))
        self.assertIn("\u2192".encode("utf-8"), done.stdout)


class TestOnActions(Repo):
    def test_failures_become_annotations_and_a_summary(self) -> None:
        self.commit("change")
        summary = Path(self.root) / "summary.md"
        os.environ["GITHUB_ACTIONS"] = "true"
        os.environ["GITHUB_STEP_SUMMARY"] = str(summary)
        code, out = self.run_main()
        self.assertEqual(code, 1)
        [(command, properties, message)] = annotations(out)
        self.assertEqual(command, "error")
        self.assertRegex(properties["title"], r"^FAILED: commit [0-9a-f]{10}$")
        self.assertIn("no Signed-off-by trailer", message)
        text = summary.read_text(encoding="utf-8")
        self.assertIn("**FAILED**: 1 of 1 commit(s) fail.", text)
        self.assertIn("| **no** | **no** |", text)
        self.assertIn("git rebase --signoff", text)

    def test_a_passing_commit_gets_no_annotation_on_actions(self) -> None:
        self.signed_commit("change" + SIGNOFF)
        os.environ["GITHUB_ACTIONS"] = "true"
        code, out = self.run_main()
        self.assertEqual(code, 0)
        self.assertNotIn("::error", out)

    def test_no_annotations_outside_actions(self) -> None:
        self.commit("change")
        code, out = self.run_main()
        self.assertEqual(code, 1)
        self.assertNotIn("::error", out)

    def test_a_passing_run_is_summarised_with_github_columns(self) -> None:
        self.commit("pipe | and \\ backslash" + SIGNOFF)
        summary = Path(self.root) / "summary.md"
        os.environ["GITHUB_STEP_SUMMARY"] = str(summary)
        code, _ = self.run_main("--github", "o/r", verify=lambda repo, sha, token: (True, ""))
        self.assertEqual(code, 0)
        text = summary.read_text(encoding="utf-8")
        self.assertIn("**PASSED**: all 1 commit(s) are signed off and signed.", text)
        self.assertIn("| GitHub Verified |", text)
        self.assertIn("pipe \\| and \\\\ backslash", text)
        self.assertNotIn("To fix:", text)


if __name__ == "__main__":
    unittest.main()
