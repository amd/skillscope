# Copyright Advanced Micro Devices, Inc.
#
# SPDX-License-Identifier: MIT

"""What still works for someone who set skillgauge up under its old name.

skillgauge was skillscope until 0.2.0. A runner that still exports
`SKILLSCOPE_*` keeps its settings, and stderr says what to rename. The command
and the import name have no alias: an unrelated project owns `skillscope` on
PyPI.
"""

from __future__ import annotations

import contextlib
import io
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from skillgauge import envvars
from skillgauge.engine import sandbox


class EnvVarRename(unittest.TestCase):
    def setUp(self) -> None:
        envvars._warned.clear()
        self.addCleanup(envvars._warned.clear)

    def requested(self, env: dict[str, str]) -> tuple[str | None, str]:
        stderr = io.StringIO()
        with mock.patch.dict(os.environ, env, clear=False), contextlib.redirect_stderr(stderr):
            for name in ("SKILLGAUGE_SANDBOX", "SKILLSCOPE_SANDBOX"):
                if name not in env:
                    os.environ.pop(name, None)
            return sandbox.requested(), stderr.getvalue()

    def test_the_old_spelling_is_still_honoured(self) -> None:
        asked, stderr = self.requested({"SKILLSCOPE_SANDBOX": "podman"})
        self.assertEqual(asked, "podman")
        self.assertIn("SKILLGAUGE_SANDBOX", stderr)

    def test_the_new_spelling_wins_when_both_are_set(self) -> None:
        asked, stderr = self.requested(
            {"SKILLGAUGE_SANDBOX": "docker", "SKILLSCOPE_SANDBOX": "podman"}
        )
        self.assertEqual(asked, "docker")
        self.assertEqual(stderr, "")

    def test_an_empty_new_spelling_is_a_choice_not_a_gap(self) -> None:
        # The workflows pass every input through, empty when the caller left
        # it unset; that must mean the default, not "go and read the old one".
        asked, _ = self.requested({"SKILLGAUGE_SANDBOX": "", "SKILLSCOPE_SANDBOX": "podman"})
        self.assertIsNone(asked)

    def test_the_notice_is_printed_once_per_variable(self) -> None:
        stderr = io.StringIO()
        with mock.patch.dict(os.environ, {"SKILLSCOPE_REPO": "fixture"}), \
                contextlib.redirect_stderr(stderr):
            os.environ.pop("SKILLGAUGE_REPO", None)
            for _ in range(3):
                self.assertEqual(envvars.get("SKILLGAUGE_REPO"), "fixture")
            # A second variable gets its own notice: once per variable, not
            # once per process.
            os.environ["SKILLSCOPE_SKILLS"] = "catalogue/*"
            os.environ.pop("SKILLGAUGE_SKILLS", None)
            self.assertEqual(envvars.get("SKILLGAUGE_SKILLS"), "catalogue/*")
        self.assertEqual(stderr.getvalue().count("SKILLSCOPE_REPO"), 1)
        self.assertEqual(stderr.getvalue().count("SKILLSCOPE_SKILLS"), 1)

    def test_only_skillgauge_names_have_an_old_spelling(self) -> None:
        with self.assertRaises(ValueError):
            envvars.get("ANTHROPIC_API_KEY")


class EveryReaderHonoursTheOldSpelling(unittest.TestCase):
    """Each place that reads a SKILLGAUGE_* variable, given only the old one.

    Driven through the code that consumes the variable rather than through
    `envvars.get`, so a reader that went back to `os.environ` fails here.
    """

    OLD = (
        "SKILLSCOPE_HARNESS", "SKILLSCOPE_ENGINE", "SKILLSCOPE_REPO",
        "SKILLSCOPE_SKILLS", "SKILLSCOPE_MODEL_PRICING",
    )

    def setUp(self) -> None:
        envvars._warned.clear()
        self.addCleanup(envvars._warned.clear)
        patcher = mock.patch.dict(os.environ)
        patcher.start()
        self.addCleanup(patcher.stop)
        for old in self.OLD:
            os.environ.pop(old, None)
            os.environ.pop(envvars.PREFIX + old[len(envvars.OLD_PREFIX):], None)
        quiet = contextlib.redirect_stderr(io.StringIO())
        quiet.__enter__()
        self.addCleanup(quiet.__exit__, None, None, None)

    def test_harness(self) -> None:
        from skillgauge import cli

        os.environ["SKILLSCOPE_HARNESS"] = "copilot"
        self.assertEqual(cli.resolve_leg(None, None)[1].name, "copilot")

    def test_harness_for_staleness(self) -> None:
        import argparse

        from skillgauge import cli

        os.environ["SKILLSCOPE_HARNESS"] = "copilot"
        with self.assertRaises(SystemExit) as raised:
            cli.cmd_staleness(argparse.Namespace(harness=None))
        self.assertIn("copilot", str(raised.exception))

    def test_engine(self) -> None:
        from skillgauge import cli

        os.environ["SKILLSCOPE_ENGINE"] = "sandbox"
        self.assertEqual(cli.resolve_leg(None, None)[0], "claude-code")

    def test_repo(self) -> None:
        from skillgauge import config

        with tempfile.TemporaryDirectory() as tmp:
            os.environ["SKILLSCOPE_REPO"] = tmp
            self.assertEqual(config.find_root(), Path(tmp).resolve())

    def test_skills(self) -> None:
        from skillgauge import config

        with tempfile.TemporaryDirectory() as tmp:
            os.environ["SKILLSCOPE_SKILLS"] = "catalogue/*"
            self.assertEqual(config.build(Path(tmp)).skill_globs, ("catalogue/*",))

    def test_model_pricing(self) -> None:
        from skillgauge.engine import pricing

        os.environ["SKILLSCOPE_MODEL_PRICING"] = "neither a file nor JSON"
        with self.assertRaises(SystemExit) as raised:
            pricing.load()
        self.assertIn("SKILLGAUGE_MODEL_PRICING", str(raised.exception))


if __name__ == "__main__":
    unittest.main()
