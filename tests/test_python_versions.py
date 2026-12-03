# Copyright Advanced Micro Devices, Inc.
#
# SPDX-License-Identifier: MIT

"""The drift checker that keeps declared, tested and upstream-supported Python
versions in agreement (tools/check_python_versions.py)."""

import importlib.util
import unittest
from pathlib import Path

_PATH = Path(__file__).resolve().parent.parent / "tools" / "check_python_versions.py"
_spec = importlib.util.spec_from_file_location("check_python_versions", _PATH)
checker = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(checker)

TODAY = "2026-11-30"


def cycle(name, released, eol):
    return {"cycle": name, "releaseDate": released, "eol": eol}


class SupportedUpstream(unittest.TestCase):
    def test_a_release_is_supported_until_its_end_of_life_date(self) -> None:
        cycles = [
            cycle("3.10", "2021-10-04", "2026-10-31"),
            cycle("3.11", "2022-10-24", "2027-10-31"),
            cycle("3.12", "2023-10-02", "2028-10-31"),
        ]
        self.assertEqual(checker.supported_upstream(cycles, TODAY), {"3.11", "3.12"})

    def test_the_last_day_of_support_is_not_yet_dead(self) -> None:
        self.assertEqual(
            checker.supported_upstream([cycle("3.11", "2022-10-24", TODAY)], TODAY), set()
        )
        self.assertEqual(
            checker.supported_upstream([cycle("3.11", "2022-10-24", "2026-12-01")], TODAY),
            {"3.11"},
        )

    def test_a_boolean_eol_is_not_compared_as_text(self) -> None:
        # `true` means ended with no date; a string comparison would call it alive.
        cycles = [cycle("3.8", "2019-10-14", True), cycle("3.13", "2024-10-07", False)]
        self.assertEqual(checker.supported_upstream(cycles, TODAY), {"3.13"})

    def test_an_unreleased_or_undated_release_is_not_supported(self) -> None:
        cycles = [
            cycle("3.99", "2030-10-01", False),
            {"cycle": "3.98", "eol": False},
            cycle("4.0", "2020-01-01", False),
        ]
        self.assertEqual(checker.supported_upstream(cycles, TODAY), set())


class Problems(unittest.TestCase):
    ok = ("3.11", {"3.11", "3.12"}, {"3.11", "3.12"}, "3.11")

    def test_agreement_is_clean(self) -> None:
        self.assertEqual(checker.problems(*self.ok), [])
        self.assertEqual(checker.problems(*self.ok, alive={"3.11", "3.12"}), [])

    def test_each_source_that_disagrees_is_named(self) -> None:
        self.assertIn("CI matrix", checker.problems("3.11", {"3.11", "3.12"}, {"3.11"}, "3.11")[0])
        self.assertIn("badge", checker.problems("3.11", {"3.11"}, {"3.11"}, "3.10")[0])
        self.assertIn("floor", checker.problems("3.11", {"3.12"}, {"3.12"}, "3.11")[0])

    def test_a_floor_past_end_of_life_is_caught(self) -> None:
        errors = checker.problems(*self.ok, alive={"3.12"})
        self.assertTrue(any("end-of-life" in e for e in errors))

    def test_a_pending_version_is_allowed_to_be_undeclared_but_not_declared(self) -> None:
        alive = {"3.11", "3.12", "3.13"}
        self.assertEqual(checker.problems(*self.ok, alive=alive, pending={"3.13": "x"}), [])
        declared = ("3.11", {"3.11", "3.13"}, {"3.11", "3.13"}, "3.11")
        errors = checker.problems(*declared, alive=alive, pending={"3.13": "x"})
        self.assertTrue(any("pending" in e and "3.13" in e for e in errors))

    def test_a_supported_version_that_is_not_declared_is_caught(self) -> None:
        errors = checker.problems(*self.ok, alive={"3.11", "3.12", "3.13"}, pending={})
        self.assertTrue(any("not declared" in e and "3.13" in e for e in errors))


class RepositoryAgrees(unittest.TestCase):
    def test_the_declared_versions_are_consistent_here(self) -> None:
        self.assertEqual(checker.problems(*checker.declared()), [])


if __name__ == "__main__":
    unittest.main()
