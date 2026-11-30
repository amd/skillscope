# Copyright Advanced Micro Devices, Inc.
#
# SPDX-License-Identifier: MIT

"""The licence-header gate's contract: what the workflow and licenserc.toml promise.

hawkeye itself is not run here -- the licence-headers workflow runs it. These
tests fail when a change quietly removes what makes that run trustworthy: the
pinned version and SHA-256, the checksum verification, `--fail-on-unknown`,
and a header that is still the one this repo's files carry.

Standard library only (tomllib is 3.11+; the 3.10 legs skip the config test).
"""

from __future__ import annotations

import re
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
WORKFLOW = REPO_ROOT / ".github" / "workflows" / "licence-headers.yml"
CONFIG = REPO_ROOT / "licenserc.toml"


def env_value(text: str, name: str) -> str | None:
    match = re.search(rf"^\s+{name}:[ \t]*(.+?)[ \t]*$", text, re.MULTILINE)
    return match.group(1) if match else None


def header_of(path: Path) -> str:
    """The header a `#`-commented file in this repo opens with, comment marks removed."""
    lines = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.startswith("#"):
            break
        lines.append(line[2:] if line.startswith("# ") else "")
    return "\n".join(lines).strip("\n")


class TestTheWorkflowPinsHawkeye(unittest.TestCase):
    def setUp(self) -> None:
        self.text = WORKFLOW.read_text(encoding="utf-8")

    def test_the_version_is_pinned(self) -> None:
        self.assertRegex(env_value(self.text, "HAWKEYE_VERSION") or "", r"^v\d+\.\d+\.\d+$")

    def test_the_checksum_is_pinned(self) -> None:
        self.assertRegex(env_value(self.text, "HAWKEYE_SHA256") or "", r"^[0-9a-f]{64}$")

    def test_the_download_is_verified_before_it_is_unpacked(self) -> None:
        verify = self.text.find('echo "${HAWKEYE_SHA256}  ${tarball}" | sha256sum -c -')
        unpack = self.text.find('tar -xJf "${tarball}"')
        self.assertNotEqual(verify, -1, "the tarball is not checked against HAWKEYE_SHA256")
        self.assertNotEqual(unpack, -1)
        self.assertLess(verify, unpack)

    def test_the_download_is_the_pinned_version(self) -> None:
        self.assertIn("releases/download/${HAWKEYE_VERSION}/${tarball}", self.text)

    def test_the_cache_key_names_both_pins(self) -> None:
        self.assertIn("${{ env.HAWKEYE_VERSION }}-${{ env.HAWKEYE_SHA256 }}", self.text)

    def test_the_check_fails_on_unknown_file_types(self) -> None:
        self.assertIn('"${HAWKEYE_INSTALL_DIR}/hawkeye" check --fail-on-unknown', self.text)

    def test_the_install_directory_is_ignored(self) -> None:
        # Otherwise hawkeye checks the files of the binary it was unpacked from.
        gitignore = (REPO_ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
        self.assertIn("/.hawkeye-bin/", gitignore)
        self.assertEqual(
            env_value(self.text, "HAWKEYE_INSTALL_DIR"), "${{ github.workspace }}/.hawkeye-bin"
        )


@unittest.skipUnless(sys.version_info >= (3, 11), "tomllib is 3.11+; the 3.12 legs run this")
class TestTheConfigKeepsTheHeader(unittest.TestCase):
    def test_the_header_is_the_one_pyproject_carries(self) -> None:
        import tomllib

        config = tomllib.loads(CONFIG.read_text(encoding="utf-8"))
        self.assertEqual(
            config["header"]["text"].strip("\n"), header_of(REPO_ROOT / "pyproject.toml")
        )

    def test_every_file_is_selected_unless_excluded(self) -> None:
        import tomllib

        config = tomllib.loads(CONFIG.read_text(encoding="utf-8"))
        self.assertEqual(config["files"]["includes"], [])


if __name__ == "__main__":
    unittest.main()
