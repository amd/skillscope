# Copyright Advanced Micro Devices, Inc.
#
# SPDX-License-Identifier: MIT

"""Tests for the harness itself. No agent, no tokens, no network.

    python -m unittest discover -s tests -t .

Three jobs. First, guard the parts that decide whether a paid run is
trustworthy: routing verdicts, activation detection, and the rules that reject
a malformed dataset. Second, keep the JSON Schema in lockstep with the parser
-- the schema is the field reference skill owners read, and one that has
quietly drifted from what the runner enforces is worse than no schema at all.
Third, hold the harness to being repo-agnostic, which is the whole reason it
lives in its own repo: every test that needs a repo builds a throwaway one in a
temp directory rather than reading whatever happens to be checked out here.
"""

from __future__ import annotations

import argparse
import sys
import asyncio
import inspect
import contextlib
import io
import json
import os
import re
import runpy
import shutil
import subprocess
import tempfile
import threading
import time
import types
import unittest
from dataclasses import asdict
import urllib.error
from pathlib import Path, PurePosixPath
from unittest import mock

import skillscope
from skillscope import (
    agent,
    behavior,
    checks,
    cli,
    config,
    credentials,
    datasets,
    deadline,
    engine as engine_module,
    references,
    routing,
    staleness,
    structure,
)
from skillscope import selection as select_module
from skillscope.datasets import EVALUATIONS_KEY, TRIGGER_KEY
from skillscope.engine import behavioral as engine_behavioral
from skillscope.engine import hooks as engine_hooks
from skillscope.engine import no_sandbox as engine_no_sandbox
from skillscope.engine import behavioral as engine_behavioral
from skillscope.engine import judge as engine_judge
from skillscope.engine import models as engine_models
from skillscope.engine import sandbox as engine_sandbox
from skillscope.engine import verify as engine_verify
from skillscope.engine import routing as engine_routing
from skillscope.engine import no_sandbox as engine_no_sandbox
from skillscope.engine import behavioral as engine_behavioral
from skillscope.engine import tools as engine_tools
from skillscope.engine import convert as engine_convert
from skillscope.engine import scorers as engine_scorers
from skillscope.engine import stats as engine_stats
from skillscope.engine import pricing as engine_pricing
from skillscope.engine import prerequisites as engine_prerequisites
from skillscope import usage

REPO_ROOT = datasets.PACKAGE_DIR.parent
SCHEMA_DIR = datasets.PACKAGE_DIR / "schema"
TRIGGERING = "triggeringEvaluation"
NON_TRIGGERING = "nonTriggeringEvaluation"


def parse(
    payload: dict, skill: str | None = "demo-skill", extended: bool = False
) -> tuple[list, list[str]]:
    """Run the dataset parser over an in-memory payload."""
    errors: list[datasets.CheckResult] = []
    with tempfile.TemporaryDirectory() as tmp:
        name = "extended_evals.json" if extended else "evals.json"
        source = Path(tmp) / name
        source.write_text(json.dumps(payload), encoding="utf-8")
        cases = datasets._parse_cases(payload, skill, source, errors, extended)
    return cases, [problem.message for problem in errors]


def triggers(**case) -> dict:
    """A dataset holding one evaluation that should fire the skill."""
    return {EVALUATIONS_KEY: [{TRIGGER_KEY: True, **case}]}


def triggers_nothing(**case) -> dict:
    """A dataset holding one evaluation where nothing should fire."""
    return {EVALUATIONS_KEY: [{TRIGGER_KEY: False, **case}]}


def tier0_dataset(slug: str, **extra) -> dict:
    """The smallest dataset that clears the mandatory coverage bar."""
    evaluations = [
        {"id": f"{slug}-yes-{i}", TRIGGER_KEY: True, "prompt": f"please do {slug} work {i}"}
        for i in range(config.DEFAULT_MIN_POSITIVE)
    ]
    evaluations += [
        {"id": f"{slug}-no-{i}", TRIGGER_KEY: False, "prompt": f"nothing to do with {slug} {i}"}
        for i in range(config.DEFAULT_MIN_NEGATIVE)
    ]
    return {EVALUATIONS_KEY: evaluations, **extra}


class Repo:
    """A throwaway repo laid out the way skillscope expects one.

    Every test that needs "a repo with skills in it" builds one of these. The
    harness is supposed to work against any repo, so reading the checkout it
    happens to be running from would test one repo's contents instead of the
    harness -- and would break the moment this code moved.
    """

    def __init__(self, test: unittest.TestCase) -> None:
        tmp = tempfile.TemporaryDirectory()
        test.addCleanup(tmp.cleanup)
        # Resolved, because the config does the same to whatever root it is
        # given: a Windows runner's temp directory arrives in its 8.3 form
        # (`RUNNER~1`), so an unresolved root here would compare unequal to the
        # very path the harness derived from it.
        self.root = Path(tmp.name).resolve()
        self.test = test
        self.settings: dict = {}

    def skill(
        self,
        name: str,
        *,
        dataset: dict | None = None,
        extended: dict | None = None,
        machine: str | None = None,
        hooks: str | None = None,
        workspace: dict[str, str] | None = None,
        description: str = "",
        where: str = ".",
    ) -> Path:
        folder = self.root / where / name
        (folder / "evals").mkdir(parents=True, exist_ok=True)
        (folder / "SKILL.md").write_text(
            f"---\nname: {name}\ndescription: {description or f'Does {name} things.'}\n---\n",
            encoding="utf-8",
        )
        if dataset is not None:
            (folder / "evals" / "evals.json").write_text(
                json.dumps(dataset, indent=2), encoding="utf-8"
            )
        if extended is not None:
            (folder / "evals" / "extended_evals.json").write_text(
                json.dumps(extended, indent=2), encoding="utf-8"
            )
        if machine is not None:
            (folder / "evals" / "machine.yml").write_text(machine, encoding="utf-8")
        if hooks is not None:
            (folder / "evals" / "hooks.py").write_text(hooks, encoding="utf-8")
        for relative, text in (workspace or {}).items():
            path = folder / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")
        # Skills added after activate() should be visible without re-activating:
        # the config resolves its globs on every read, and several tests grow
        # the repo mid-test to see what the structural checks make of the result.
        return folder

    def chdir(self, relative: str = ".") -> None:
        """Run the rest of the test from a directory inside this repo.

        Registered after the temp directory's own cleanup, so it is undone
        first: Windows will not remove a directory that is the cwd.
        """
        self.test.addCleanup(os.chdir, os.getcwd())
        os.chdir(self.root / relative)

    def activate(self, **settings) -> config.Config:
        """Configure the harness for this repo the way the CLI's flags would."""
        self.settings = settings
        cfg = config.build(self.root, **settings)
        previous = config.use(cfg)
        self.test.addCleanup(config.use, previous)
        return cfg

    def reactivate(self, **overrides) -> config.Config:
        """Re-activate with `overrides` applied, for a test that changes one setting."""
        return self.activate(**{**self.settings, **overrides})


class TestTheVersionIsOneNumber(unittest.TestCase):
    """The version a run reports has to be the version that was packaged.

    The `uses:` pin decides which harness runs, and the workflows derive that
    pin rather than repeating it, so there is no list of refs to keep in step.
    What is left is the label: the action reads `__version__` out of the
    checkout it ran from and reports it, and that is how a caller confirms the
    pin did what they meant. If `__version__` and the packaging metadata can
    disagree, the label is a guess.
    """

    def test_the_packaged_version_matches_the_module(self) -> None:
        declared = re.search(
            r'(?m)^version\s*=\s*"([^"]+)"',
            (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"),
        )
        self.assertIsNotNone(declared, "pyproject.toml declares no version")
        self.assertEqual(declared.group(1), skillscope.__version__)

    def test_the_launcher_reads_the_version_it_reports(self) -> None:
        # The launcher cannot import skillscope -- it runs before anything is
        # installed -- so it scrapes `__version__` with a regex. This is what
        # says the regex still matches the file it is aimed at. Run without
        # `__main__`, so loading it does not launch anything.
        launcher = runpy.run_path(str(REPO_ROOT / "bootstrap" / "launch.py"))
        self.assertEqual(launcher["packaged_version"](REPO_ROOT), skillscope.__version__)


class TestEveryRunStepIsPortable(unittest.TestCase):
    """Nothing that grades a skill may assume the runner's shell.

    A workflow step with no `shell:` gets the runner's default -- bash on Linux
    and macOS, PowerShell on Windows -- so it runs anywhere. A composite action
    has no such option: GitHub requires a shell on every `run:`, and naming
    `bash` is a bet that every runner has it. Hosted Windows does, having Git
    Bash on PATH; a self-hosted Windows box need not, and there the bet loses
    as `bash: command not found` on a step that had nothing to do with bash.

    Which platforms a run lands on is the caller's to decide -- `runner` here,
    `behavior_os` and a skill's own `machine.yml` in the full pipeline -- so
    every step that can reach one of them either names Python as its shell or,
    in a workflow, names none. That is not a taste in scripting languages; it
    is the only shell all three platforms are guaranteed to agree on, and this
    test is what keeps the next step honest.
    """

    # Every runner in these three is a caller's input -- `runner`,
    # `behavior_runner`, `scoped_runner`, and `coordinator_runner` all default
    # to something but none is ours to assume. selftest.yml is left out on
    # purpose: it runs on this repo's own matrix, so it may use bash.
    CI_FILES = (
        Path("action.yml"),
        Path(".github") / "workflows" / "reusable.yml",
        Path(".github") / "workflows" / "skill-evals.yml",
    )

    def steps(self, document: object) -> list[dict]:
        """Every step in a workflow or an action, wherever it is nested."""
        if isinstance(document, dict):
            found = []
            for key, value in document.items():
                if key == "steps" and isinstance(value, list):
                    found += [item for item in value if isinstance(item, dict)]
                found += self.steps(value)
            return found
        if isinstance(document, list):
            return [step for item in document for step in self.steps(item)]
        return []

    def test_no_run_step_names_a_shell_a_runner_might_not_have(self) -> None:
        import yaml

        for relative in self.CI_FILES:
            path = REPO_ROOT / relative
            self.assertTrue(path.is_file(), f"{relative} is missing")
            # A workflow step may leave `shell:` unset and get the runner's
            # default; a composite action step has no default to fall back on.
            portable = {"python"} if relative.name == "action.yml" else {"python", ""}
            document = yaml.safe_load(path.read_text(encoding="utf-8"))
            for step in self.steps(document):
                if "run" not in step:
                    continue
                shell = step.get("shell", "")
                name = step.get("name", step.get("id", "<unnamed>"))
                self.assertIn(
                    shell,
                    portable,
                    f"{relative}: step {name!r} runs under {shell!r}. A step that "
                    f"can land on a runner a caller chose must use one of {sorted(portable)}.",
                )


class TestTheResultsJobReadsWhyALegWasHeldBack(unittest.TestCase):
    """skill-evals.yml's `results` step, run on the plan's `skipped` list.

    A leg is held back for a missing gate label, which is deliberate and only
    warned about, or because its machine.yml could not be planned, which is
    not and must not be reported as a missing label.
    """

    def run_results(self, skipped: list[dict]) -> subprocess.CompletedProcess:
        import yaml

        workflow = yaml.safe_load(
            (REPO_ROOT / ".github" / "workflows" / "skill-evals.yml").read_text(encoding="utf-8")
        )
        [step] = [s for s in workflow["jobs"]["results"]["steps"] if s.get("shell") == "python"]
        env = {
            **os.environ,
            "DISCOVER": "success",
            "ROUTING_WANTED": "false",
            "BEHAVIOR_WANTED": "false",
            "SCOPED_WANTED": "false",
            "SKIPPED": json.dumps(skipped),
        }
        return subprocess.run(
            [sys.executable, "-c", step["run"]], env=env,
            capture_output=True, text=True, timeout=60, check=False,
        )

    def test_a_missing_gate_label_is_a_warning(self) -> None:
        result = self.run_results([{"skill": "alpha", "gate": "enable_gpu_ci"}])
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("::warning::", result.stdout)
        self.assertIn("missing gate label", result.stdout)
        self.assertIn("alpha", result.stdout)

    def test_a_machine_yml_that_could_not_be_planned_fails_with_its_error(self) -> None:
        result = self.run_results([
            {"skill": "alpha", "gate": "enable_gpu_ci"},
            {"skill": "gamma", "gate": "", "error": "gamma/evals/machine.yml is not valid YAML"},
        ])
        self.assertNotEqual(result.returncode, 0)
        output = result.stdout + result.stderr
        self.assertIn("::error::gamma: gamma/evals/machine.yml is not valid YAML", output)
        [warning] = [line for line in output.splitlines() if "missing gate label" in line]
        self.assertIn("alpha", warning)
        self.assertNotIn("gamma", warning)

    def test_an_error_over_several_lines_stays_one_annotation(self) -> None:
        # A workflow command ends at the first newline, and a YAML error has
        # several; `%` is the escape character, so it is escaped too.
        result = self.run_results([
            {"skill": "gamma", "gate": "", "error": "line one\r\nline two at 100%"},
        ])
        self.assertIn(
            "::error::gamma: line one%0D%0Aline two at 100%25",
            result.stdout.splitlines(),
        )

    def test_an_empty_error_is_still_not_a_missing_label(self) -> None:
        result = self.run_results([{"skill": "gamma", "gate": "", "error": ""}])
        self.assertNotEqual(result.returncode, 0)
        self.assertNotIn("missing gate label", result.stdout)

    def test_what_select_holds_back_is_read_as_select_wrote_it(self) -> None:
        repo = Repo(self)
        graded = tier0_dataset("gamma")
        graded[EVALUATIONS_KEY].append(
            {"id": "gamma-graded", TRIGGER_KEY: True, "prompt": "do it",
             "logs_contain": ["gamma.py"]}
        )
        folder = repo.skill("gamma", dataset=graded)
        repo.activate()
        (folder / "evals" / "machine.yml").write_text("os: [\n", encoding="utf-8")
        with contextlib.redirect_stderr(io.StringIO()):
            skipped = select_module.plan(["gamma"], routing=False, labels=set())["skipped"]

        result = self.run_results(skipped)
        self.assertNotEqual(result.returncode, 0)
        [line] = [line for line in result.stdout.splitlines() if line.startswith("::error::")]
        self.assertTrue(line.startswith("::error::gamma: "), line)
        self.assertIn("machine.yml is not valid YAML", line)
        self.assertNotIn("error: ", line)
        self.assertIn("gamma's behavioral cases could not be planned", result.stderr)


class TestSchemaStaysInSyncWithParser(unittest.TestCase):
    """The schema is documentation; these tests stop it becoming fiction."""

    def setUp(self) -> None:
        self.schema = json.loads(
            (SCHEMA_DIR / "evals.schema.json").read_text(encoding="utf-8")
        )

    def defs(self, name: str) -> dict:
        return self.schema["$defs"][name]

    def test_top_level_properties_match_parser(self) -> None:
        self.assertEqual(set(self.schema["properties"]), datasets.DATASET_KEYS)

    def test_a_removed_harness_pin_is_an_unknown_key(self) -> None:
        _, errors = parse(tier0_dataset("demo", skillscope_version="v1.2.0"))
        self.assertTrue(any("unknown top-level key" in e for e in errors), errors)

    def test_triggering_properties_match_parser(self) -> None:
        self.assertEqual(
            set(self.defs(TRIGGERING)["properties"]), datasets.TRIGGER_CASE_KEYS
        )

    def test_non_triggering_properties_match_parser(self) -> None:
        self.assertEqual(
            set(self.defs(NON_TRIGGERING)["properties"]), datasets.NO_TRIGGER_CASE_KEYS
        )

    def test_the_flag_is_required_and_discriminates_the_two_shapes(self) -> None:
        for name, value in ((TRIGGERING, True), (NON_TRIGGERING, False)):
            with self.subTest(name):
                self.assertEqual(self.defs(name)["required"], ["id", "prompt", TRIGGER_KEY])
                self.assertEqual(self.defs(name)["properties"][TRIGGER_KEY]["const"], value)

    def test_unknown_keys_are_rejected_by_both(self) -> None:
        for name in (TRIGGERING, NON_TRIGGERING):
            with self.subTest(name):
                self.assertFalse(self.defs(name)["additionalProperties"])
        _, errors = parse(triggers(id="a", prompt="p", expect_skill="demo-skill"))
        self.assertTrue(any("unknown key" in e for e in errors), errors)


class TestMachineSchema(unittest.TestCase):
    """A bad machine.yml means a job that never schedules, so catch it here."""

    def setUp(self) -> None:
        self.schema = json.loads(
            (SCHEMA_DIR / "machine.schema.json").read_text(encoding="utf-8")
        )
        self.repo = Repo(self)
        self.repo.skill("plain-skill", dataset=tier0_dataset("plain"))
        self.repo.skill(
            "gpu-skill",
            dataset=tier0_dataset("gpu"),
            machine="os: [Linux]\nlabels: [mi300x]\n",
        )
        self.repo.activate(
            behavior_runner=["self-hosted", "strix_halo"],
            behavior_os=["Linux", "Windows"],
            scoped_runner=["self-hosted"],
            scoped_gate="enable_mi_ci",
            scoped_environment="behavioral-instinct",
        )

    def test_documented_keys_match_the_parser(self) -> None:
        self.assertEqual(set(self.schema["properties"]), datasets.MACHINE_KEYS)
        item = self.schema["properties"]["prerequisites"]["items"]
        self.assertEqual(set(item["properties"]), datasets.PREREQUISITE_KEYS)
        per_platform = self.schema["$defs"]["command"]["oneOf"][1]["properties"]
        self.assertEqual(set(per_platform), set(datasets.COMMAND_PLATFORMS))

    def test_no_list_key_is_enumerated_in_the_schema(self) -> None:
        # Neither `os` nor `labels` can be: a label means whatever a repo
        # registered its runners with, so the schema documents what the key is
        # for and the workflow supplies the labels around it. Scoped to the
        # list-valued keys, since `sandbox` names a file rather than a set.
        for key, spec in self.schema["properties"].items():
            if spec.get("type") != "array":
                continue
            with self.subTest(key=key):
                self.assertNotIn("enum", spec["items"])

    def test_a_retired_key_says_what_replaced_it(self) -> None:
        # "unknown key" alone sends the reader to the schema to work out that
        # the key used to be valid and what took its place.
        self.repo.skill(
            "old-key-skill",
            dataset=tier0_dataset("oldkey"),
            machine="runner_type: instinct\n",
        )
        with self.assertRaises(SystemExit) as raised:
            datasets.machine_plan("old-key-skill")
        message = str(raised.exception)
        self.assertIn("runner_type", message)
        self.assertIn("`labels`", message)

    def test_every_machine_yml_in_the_repo_resolves(self) -> None:
        for skill in datasets.declared_skills():
            with self.subTest(skill=skill):
                self.assertTrue(datasets.machine_plan(skill)["os"])

    def test_a_skill_without_the_file_gets_the_everyday_runners(self) -> None:
        plan = datasets.machine_plan("plain-skill")
        self.assertEqual(plan["os"], ["Linux", "Windows"])
        self.assertEqual(plan["labels"], [])
        self.assertEqual(
            select_module.runs_on(plan, "Windows"),
            ["self-hosted", "strix_halo", "Windows"],
        )

    def test_asking_for_a_label_lands_the_leg_on_the_scoped_pool(self) -> None:
        # The skill names the hardware it needs and nothing else. The base
        # labels, the label rationing the pool, and the environment holding its
        # key belong to the repo that owns the machines.
        self.assertEqual(
            datasets._read_machine("gpu-skill"), {"os": ["Linux"], "labels": ["mi300x"]}
        )
        plan = datasets.machine_plan("gpu-skill")
        self.assertEqual(plan["os"], ["Linux"])
        self.assertEqual(
            select_module.runs_on(plan, "Linux"), ["self-hosted", "mi300x", "Linux"]
        )

    def test_a_label_is_not_repeated(self) -> None:
        # A pool registered with the platform in its label set keeps exactly the
        # labels it has.
        plan = {"os": ["Linux"], "labels": ["Linux", "mi300x"]}
        self.assertEqual(
            select_module.runs_on(plan, "Linux"), ["self-hosted", "Linux", "mi300x"]
        )


class TestMachineRejections(unittest.TestCase):
    """Failing at planning beats scheduling a job onto a pool that has no runners."""

    def setUp(self) -> None:
        self.repo = Repo(self)
        self.repo.skill("demo-skill", dataset=tier0_dataset("demo"))
        self.repo.activate(behavior_os=["Linux", "Windows"])

    def plan(self, text: str) -> dict:
        path = self.repo.root / "demo-skill" / "evals" / "machine.yml"
        path.write_text(text, encoding="utf-8")
        return datasets.machine_plan("demo-skill")

    def test_a_retired_key_is_rejected_rather_than_ignored(self) -> None:
        # `runner_type`, `runner`, `gate`, `environment`, and `reason` all used
        # to live here. Silently dropping one would leave a skill on the wrong
        # hardware, or run scarce hardware with no gate.
        for text in (
            "runner_type: instinct\n",
            "gate: enable_mi_ci\n",
            "environment: behavioral-instinct\n",
            "reason: because\n",
            "runner: [a, b]\n",
        ):
            with self.subTest(text.strip()), self.assertRaises(SystemExit) as caught:
                self.plan(text)
            self.assertIn("unknown key", str(caught.exception))

    def test_an_empty_os_list(self) -> None:
        with self.assertRaises(SystemExit) as caught:
            self.plan("os: []\n")
        self.assertIn("`os`", str(caught.exception))

    def test_an_empty_label_list(self) -> None:
        # Asking for hardware and naming none is a leg that would silently land
        # back on the everyday pool.
        with self.assertRaises(SystemExit) as caught:
            self.plan("labels: []\n")
        self.assertIn("`labels`", str(caught.exception))

    def test_a_label_that_is_not_a_string(self) -> None:
        with self.assertRaises(SystemExit) as caught:
            self.plan("labels: mi300x\n")
        self.assertIn("`labels`", str(caught.exception))

    def test_the_minimum_useful_files(self) -> None:
        self.assertEqual(self.plan("os: [Linux]\n")["os"], ["Linux"])
        labelled = self.plan("labels: [mi300x]\n")
        self.assertEqual(labelled["labels"], ["mi300x"])
        # Saying nothing about platforms still means the repo's platforms.
        self.assertEqual(labelled["os"], ["Linux", "Windows"])

    def test_structural_checks_report_a_broken_machine_file_rather_than_raising(self) -> None:
        # `skillscope structural` has to survey every skill, so one bad file is
        # a reported error, not an abandoned run.
        (self.repo.root / "demo-skill" / "evals" / "machine.yml").write_text(
            "labels: nope\n", encoding="utf-8"
        )
        self.assertTrue(any("`labels`" in e for e in datasets.structural_errors()))


class TestConfig(unittest.TestCase):
    """The repo under test is data, and this is how the flags describe it."""

    def test_a_repo_that_configures_nothing_still_works(self) -> None:
        repo = Repo(self)
        repo.skill("demo-skill", dataset=tier0_dataset("demo"))
        repo.chdir()
        cfg = repo.activate()
        self.assertEqual(cfg.skill_globs, config.DEFAULT_SKILL_GLOBS)
        self.assertEqual(cfg.routing_room, ())
        self.assertEqual(datasets.declared_skills(), ["demo-skill"])

    def test_skills_can_live_anywhere_the_globs_say(self) -> None:
        repo = Repo(self)
        repo.skill("shipped", dataset=tier0_dataset("shipped"), where="agents/skills")
        repo.activate(skills_dir="agents/skills/*")
        self.assertEqual(datasets.declared_skills(), ["shipped"])
        self.assertTrue(datasets.dataset_path("shipped").is_file())

    def test_the_default_looks_one_level_down_and_no_further(self) -> None:
        # Deep enough for a repo that keeps its skills where you are standing,
        # shallow enough that a vendored copy further down is not found and
        # silently graded.
        repo = Repo(self)
        repo.skill("at-the-root", dataset=tier0_dataset("root"))
        repo.skill("buried", dataset=tier0_dataset("buried"), where="vendor/skills")
        repo.chdir()
        repo.activate()
        self.assertEqual(datasets.declared_skills(), ["at-the-root"])

    def test_the_default_is_the_directory_the_command_was_run_from(self) -> None:
        # A repo whose skills sit a level down is the usual layout, and
        # `cd skills && skillscope structural` is what a person does about it.
        # The glob is still reported against the root, which is the base every
        # other path in a run is measured from.
        repo = Repo(self)
        repo.skill("shipped", dataset=tier0_dataset("shipped"), where="skills")
        repo.chdir("skills")
        cfg = repo.activate()
        self.assertEqual(cfg.skill_globs, ("skills/*",))
        self.assertEqual(datasets.declared_skills(), ["shipped"])

    def test_a_command_run_from_outside_the_repo_gets_that_repos_root(self) -> None:
        # `--repo somewhere-else` is not standing anywhere in it, so the only
        # directory it can mean is the root it was handed.
        repo = Repo(self)
        repo.skill("at-the-root", dataset=tier0_dataset("root"))
        self.assertEqual(repo.activate().skill_globs, config.DEFAULT_SKILL_GLOBS)
        self.assertEqual(datasets.declared_skills(), ["at-the-root"])

    def test_a_glob_that_was_passed_is_relative_to_the_root_not_the_cwd(self) -> None:
        # Every other path flag is root-relative, and a workflow that names
        # `skills/*` means the same thing wherever its runner happens to be.
        repo = Repo(self)
        repo.skill("shipped", dataset=tier0_dataset("shipped"), where="skills")
        repo.chdir("skills")
        repo.activate(skills_dir="skills/*")
        self.assertEqual(datasets.declared_skills(), ["shipped"])

    def test_a_directory_without_a_skill_file_is_not_a_skill(self) -> None:
        repo = Repo(self)
        repo.skill("real-skill", dataset=tier0_dataset("real"))
        (repo.root / "notes").mkdir(parents=True)
        repo.activate()
        self.assertEqual(datasets.declared_skills(), ["real-skill"])

    def test_an_unknown_skill_names_what_is_available(self) -> None:
        repo = Repo(self)
        repo.skill("real-skill", dataset=tier0_dataset("real"))
        repo.activate()
        with self.assertRaises(SystemExit) as caught:
            datasets.skill_path("ghost")
        self.assertIn("real-skill", str(caught.exception))

    def test_a_list_can_be_json_or_comma_separated(self) -> None:
        # runs-on labels are a JSON array everywhere else in a workflow, so
        # making the caller translate them on the way in is how a label ends up
        # with a stray bracket in it.
        repo = Repo(self)
        for value in ('["self-hosted", "strix_halo"]', "self-hosted,strix_halo"):
            with self.subTest(value=value):
                cfg = config.build(repo.root, behavior_runner=value)
                self.assertEqual(cfg.behavior_runner, ("self-hosted", "strix_halo"))

    def test_a_malformed_list_names_the_flag_that_was_wrong(self) -> None:
        repo = Repo(self)
        for value in ("[oops", '{"a": 1}', "[1, 2]", "a,,b"):
            with self.subTest(value=value):
                with self.assertRaises(SystemExit) as caught:
                    config.build(repo.root, behavior_runner=value)
                self.assertIn("--behavior-runner", str(caught.exception))

    def test_the_skill_globs_can_come_from_the_environment(self) -> None:
        # The action passes the same globs the CLI would take as --skills-dir.
        repo = Repo(self)
        repo.skill("shipped", dataset=tier0_dataset("shipped"), where="agents/skills")
        with mock.patch.dict(os.environ, {config.SKILLS_ENV: "agents/skills/*"}):
            self.assertEqual(config.build(repo.root).skill_globs, ("agents/skills/*",))
            self.assertEqual(
                config.build(repo.root, skills_dir="skills/*").skill_globs,
                ("skills/*",),
            )


class TestRoutingSet(unittest.TestCase):
    """Who a skill competes against is listed, never inferred."""

    def setUp(self) -> None:
        self.repo = Repo(self)
        self.repo.skill("one", dataset=tier0_dataset("one"))
        self.repo.skill("two", dataset=tier0_dataset("two"))

    def test_the_listed_skills_are_what_gets_installed(self) -> None:
        cfg = self.repo.activate(routing_room="one,two")
        self.assertEqual(list(cfg.routing_set), ["one", "two"])
        self.assertEqual(cfg.routing_set["one"], self.repo.root / "one")

    def test_an_unlisted_skill_is_not_in_the_room(self) -> None:
        cfg = self.repo.activate(routing_room="one")
        self.assertEqual(list(cfg.routing_set), ["one"])

    def test_listing_nothing_where_there_is_a_choice_means_no_routing_run(self) -> None:
        cfg = self.repo.activate(dataset_skills=["one", "two"])
        self.assertEqual(cfg.routing_set, {})
        plan = select_module.plan(["one"], routing=True, labels=set())
        self.assertFalse(plan["routing"])

    def test_all_stands_for_every_skill_with_a_dataset(self) -> None:
        # Resolved by the CLI, which is where "has a dataset" can be answered.
        cfg = config.build(
            self.repo.root,
            routing_room="all",
            dataset_skills=["one", "two"],
        )
        self.assertEqual(cfg.routing_room, ("one", "two"))

    def test_none_says_no_routing_run_outright(self) -> None:
        # The one way to turn routing off, and it survives a repo having only
        # one skill -- which is otherwise enough to infer a room.
        for available in (["one"], ["one", "two"]):
            with self.subTest(available=available):
                cfg = config.build(
                    self.repo.root, routing_room="none", dataset_skills=available
                )
                self.assertEqual(cfg.routing_room, ())

    def test_a_skill_that_does_not_exist_is_refused(self) -> None:
        cfg = self.repo.activate(routing_room="one,ghost")
        with self.assertRaises(SystemExit) as caught:
            cfg.routing_set  # noqa: B018 -- the property is the assertion
        self.assertIn("ghost", str(caught.exception))

    def test_the_listed_order_is_kept(self) -> None:
        cfg = self.repo.activate(routing_room="two,one")
        self.assertEqual(list(cfg.routing_set), ["two", "one"])


class TestASingleSkillIsItsOwnRoom(unittest.TestCase):
    """One skill with a dataset is not a choice, so nothing has to be made."""

    def setUp(self) -> None:
        self.repo = Repo(self)
        self.repo.skill("only-skill", dataset=tier0_dataset("only"))

    def resolve(self, **settings) -> config.Config:
        """Configure in two passes, the way the CLI does.

        Which skills ship a dataset is a question about the repo, so it can
        only be answered once the repo is readable.
        """
        self.repo.activate(**settings)
        return self.repo.reactivate(dataset_skills=datasets.skills_with_datasets())

    def test_the_only_skill_with_a_dataset_is_the_room(self) -> None:
        self.assertEqual(list(self.resolve().routing_set), ["only-skill"])

    def test_it_is_the_room_for_planning_too(self) -> None:
        # Otherwise the flag would be redundant on the runner and still
        # required for CI to schedule the job that runs it.
        self.resolve(infra_paths=".github/workflows/evals.yml")
        self.assertTrue(select_module.routing_needed({"only-skill/SKILL.md"}))
        self.assertTrue(
            select_module.plan(["only-skill"], routing=True, labels=set())["routing"]
        )

    def test_a_second_skill_makes_it_a_choice_again(self) -> None:
        self.repo.skill("neighbour", dataset=tier0_dataset("neighbour"))
        self.assertEqual(self.resolve().routing_set, {})

    def test_a_skill_without_a_dataset_is_not_a_candidate(self) -> None:
        # It has no prompts, so it could not be graded in the room it would
        # otherwise make ambiguous.
        self.repo.skill("undocumented")
        self.assertEqual(list(self.resolve().routing_set), ["only-skill"])

    def test_saying_none_still_turns_routing_off(self) -> None:
        cfg = self.resolve(routing_room="none")
        self.assertEqual(cfg.routing_set, {})
        self.assertFalse(
            select_module.plan(["only-skill"], routing=True, labels=set())["routing"]
        )

    def test_the_cli_resolves_the_room_before_the_command_runs(self) -> None:
        # Through the flags, because the two-pass configure in the CLI is what
        # turns "said nothing" into the one skill there is.
        self.repo.activate()  # registers the cleanup that restores the config
        cli._configure(
            cli.build_parser().parse_args(
                ["--repo", str(self.repo.root), "routing"]
            )
        )
        self.assertEqual(config.active().routing_room, ("only-skill",))


class TestARoutingRunWithNobodyInTheRoom(unittest.TestCase):
    """What `routing` does when the routing set comes out empty."""

    def setUp(self) -> None:
        self.repo = Repo(self)
        self.repo.skill("one", dataset=tier0_dataset("one"))
        self.repo.skill("two", dataset=tier0_dataset("two"))
        self.repo.activate()

    def args(self, *argv) -> argparse.Namespace:
        return cli.build_parser().parse_args(["routing", *argv])

    def test_a_repo_with_a_choice_to_make_is_told_what_its_options_are(self) -> None:
        with self.assertRaises(SystemExit) as caught:
            cli._empty_room(self.args())
        message = str(caught.exception)
        for expected in ("all", "one, two"):
            self.assertIn(expected, message)

    def test_asking_for_routing_and_emptying_the_room_is_a_contradiction(self) -> None:
        with self.assertRaises(SystemExit) as caught:
            cli._empty_room(self.args("--routing-room", "none"))
        self.assertIn("--routing-room none", str(caught.exception))

    def configure(self, *argv) -> None:
        cli._configure(
            cli.build_parser().parse_args(
                ["--repo", str(self.repo.root), "routing", *argv]
            )
        )

    def test_skill_names_the_room_when_the_room_was_not(self) -> None:
        self.configure("--skill", "one")
        self.assertEqual(config.active().routing_room, ("one",))

    def test_skill_can_name_several_as_the_room(self) -> None:
        self.configure("--skill", "two,one")
        self.assertEqual(config.active().routing_room, ("two", "one"))

    def test_an_explicit_room_wins_over_skill(self) -> None:
        self.configure("--routing-room", "two", "--skill", "one")
        self.assertEqual(config.active().routing_room, ("two",))

    def test_none_is_an_explicit_room_and_stays_empty(self) -> None:
        self.configure("--routing-room", "none", "--skill", "one")
        self.assertEqual(config.active().routing_room, ())


class TestCommands(unittest.TestCase):
    """The three graders are commands, not modes of run."""

    def test_structural_routing_and_behavioral_are_commands(self) -> None:
        parser = cli.build_parser()
        for command in ("structural", "routing", "behavioral"):
            with self.subTest(command):
                self.assertEqual(parser.parse_args([command]).command, command)

    def test_run_is_not_a_command(self) -> None:
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                cli.build_parser().parse_args(["run"])

    def test_neither_grader_has_a_mode_flag(self) -> None:
        for command in ("routing", "behavioral"):
            with self.subTest(command):
                self.assertFalse(hasattr(cli.build_parser().parse_args([command]), "mode"))

    def test_behavioral_does_not_take_routing_flags(self) -> None:
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                cli.build_parser().parse_args(["behavioral", "--routing-room", "all"])
            with self.assertRaises(SystemExit):
                cli.build_parser().parse_args(["behavioral", "--min-accuracy", "0"])

    def test_the_three_graders_share_a_timeout(self) -> None:
        parser = cli.build_parser()
        for command in ("structural", "routing", "behavioral"):
            with self.subTest(command):
                args = parser.parse_args([command])
                self.assertEqual(args.timeout, 900.0)

    def test_routing_keeps_a_separate_case_timeout(self) -> None:
        args = cli.build_parser().parse_args(["routing"])
        self.assertEqual(args.timeout, 900.0)
        self.assertEqual(args.case_timeout, 240.0)

    def test_select_does_not_take_a_timeout(self) -> None:
        args = cli.build_parser().parse_args(["select", "--all"])
        self.assertFalse(hasattr(args, "timeout"))

    def test_select_takes_a_commit_pair_or_a_list_of_paths_but_not_both(self) -> None:
        args = cli.build_parser().parse_args(["select", "--since", "base", "head"])
        self.assertEqual(args.since, ["base", "head"])
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                cli.build_parser().parse_args(
                    ["select", "--since", "base", "head", "--changed"]
                )


class TestDeadline(unittest.TestCase):
    """The command-level --timeout, distinct from a routing case's own cap."""

    def test_cap_is_the_tighter_bound(self) -> None:
        bound = deadline.Deadline(10, command="routing", start=time.perf_counter() - 6)
        self.assertAlmostEqual(bound.cap(30), 4, places=1)
        self.assertAlmostEqual(bound.cap(2), 2, places=1)

    def test_an_elapsed_bound_is_expired(self) -> None:
        bound = deadline.Deadline(1, command="routing", start=time.perf_counter() - 2)
        self.assertTrue(bound.expired())
        self.assertEqual(bound.cap(240), 0.0)
        self.assertIn("--timeout of 1s", bound.message())




class TestCredentialResolution(unittest.TestCase):
    """Which credential a graded job runs with, and what it refuses to do."""

    # What a runner exposes to a job that was granted `id-token: write`.
    RUNNER = {
        "ACTIONS_ID_TOKEN_REQUEST_URL": "https://pipelines.example/idtoken?api-version=2.0",
        "ACTIONS_ID_TOKEN_REQUEST_TOKEN": "runner-token",
    }
    RULE = {
        "FEDERATION_RULE_ID": "fdrl_rule",
        "FEDERATION_ORGANIZATION_ID": "0000-org",
        "FEDERATION_SERVICE_ACCOUNT_ID": "svac_account",
    }

    def recorder(self, calls: list[dict]):
        """A stand-in for both HTTP calls the federation path makes."""

        def fetch(url, *, data=None, headers=None):
            calls.append({"url": url, "data": data, "headers": dict(headers or {})})
            if "idtoken" in url:
                return json.dumps({"value": "the.jwt.value"}).encode("utf-8")
            return json.dumps(
                {"access_token": "sk-ant-oat01-minted", "expires_in": 600}
            ).encode("utf-8")

        return fetch

    def test_a_key_is_exported_as_the_key(self) -> None:
        exported = credentials.resolve({"API_KEY": " sk-ant-a-key ", "SECRET_NAME": "K"})
        self.assertEqual(exported, {"ANTHROPIC_API_KEY": "sk-ant-a-key"})

    def test_a_gateway_key_carries_its_base_url_and_headers(self) -> None:
        exported = credentials.resolve(
            {
                "API_KEY": "the-key",
                "SECRET_NAME": "K",
                "API_BASE_URL": "https://gateway.example/Anthropic",
                "API_CUSTOM_HEADERS": "Ocp-Apim-Subscription-Key: $API_KEY",
            }
        )
        self.assertEqual(exported["ANTHROPIC_BASE_URL"], "https://gateway.example/Anthropic")
        self.assertEqual(
            exported["ANTHROPIC_CUSTOM_HEADERS"], "Ocp-Apim-Subscription-Key: the-key"
        )

    def test_an_empty_secret_names_the_secret_and_the_environment(self) -> None:
        with self.assertRaises(credentials.CredentialError) as raised:
            credentials.resolve(
                {"API_KEY": "", "SECRET_NAME": "MY_KEY", "ENVIRONMENT": "behavioral-instinct"}
            )
        self.assertIn("MY_KEY", str(raised.exception))
        self.assertIn("behavioral-instinct", str(raised.exception))

    def test_federation_trades_an_oidc_token_for_a_bearer_token(self) -> None:
        calls: list[dict] = []
        exported = credentials.resolve(
            # A caller that federates one leg keeps `api_key_secret` at its
            # default, so the key is present and must still be ignored.
            {**self.RUNNER, **self.RULE, "API_KEY": "a-key-that-must-not-win"},
            fetch=self.recorder(calls),
        )
        self.assertEqual(exported, {"ANTHROPIC_AUTH_TOKEN": "sk-ant-oat01-minted"})

        asked, traded = calls
        self.assertIn("audience=https%3A%2F%2Fapi.anthropic.com", asked["url"])
        self.assertEqual(asked["headers"]["Authorization"], "Bearer runner-token")
        self.assertEqual(traded["url"], credentials.TOKEN_URL)
        body = json.loads(traded["data"])
        self.assertEqual(body["grant_type"], credentials.GRANT_TYPE)
        self.assertEqual(body["assertion"], "the.jwt.value")
        self.assertEqual(body["federation_rule_id"], "fdrl_rule")

    def test_a_workspace_is_sent_only_when_the_caller_named_one(self) -> None:
        calls: list[dict] = []
        credentials.resolve({**self.RUNNER, **self.RULE}, fetch=self.recorder(calls))
        self.assertNotIn("workspace_id", json.loads(calls[1]["data"]))

        calls.clear()
        credentials.resolve(
            {**self.RUNNER, **self.RULE, "FEDERATION_WORKSPACE_ID": "wrkspc_one"},
            fetch=self.recorder(calls),
        )
        self.assertEqual(json.loads(calls[1]["data"])["workspace_id"], "wrkspc_one")

    def test_a_job_without_the_permission_is_told_which_one(self) -> None:
        with self.assertRaises(credentials.CredentialError) as raised:
            credentials.resolve(dict(self.RULE), fetch=self.recorder([]))
        self.assertIn("id-token: write", str(raised.exception))

    def test_federation_needs_the_whole_triple(self) -> None:
        with self.assertRaises(credentials.CredentialError) as raised:
            credentials.resolve(
                {**self.RUNNER, "FEDERATION_RULE_ID": "fdrl_rule"}, fetch=self.recorder([])
            )
        self.assertIn("federation_organization_id", str(raised.exception))
        self.assertIn("federation_service_account_id", str(raised.exception))

    def test_federation_refuses_to_hand_a_gateway_an_anthropic_token(self) -> None:
        for contradiction in ("API_BASE_URL", "API_CUSTOM_HEADERS"):
            with self.subTest(contradiction=contradiction):
                with self.assertRaises(credentials.CredentialError) as raised:
                    credentials.resolve(
                        {**self.RUNNER, **self.RULE, contradiction: "https://gateway.example"},
                        fetch=self.recorder([]),
                    )
                self.assertIn("api.anthropic.com", str(raised.exception))

    def test_a_refused_exchange_says_where_the_reason_is_recorded(self) -> None:
        def refuse(url, *, data=None, headers=None):
            if "idtoken" in url:
                return json.dumps({"value": "the.jwt.value"}).encode("utf-8")
            raise credentials.CredentialError(f"{url} returned 401: Authentication failed")

        with self.assertRaises(credentials.CredentialError) as raised:
            credentials.resolve({**self.RUNNER, **self.RULE}, fetch=refuse)
        self.assertIn("authentication history", str(raised.exception))
        self.assertIn("match_subject_prefix", str(raised.exception))

    def test_the_minted_token_is_masked_before_anything_can_log_it(self) -> None:
        calls: list[dict] = []
        with tempfile.TemporaryDirectory() as tmp:
            github_env = Path(tmp) / "github.env"
            github_env.touch()
            environment = {**self.RUNNER, **self.RULE, "GITHUB_ENV": str(github_env)}
            stdout = io.StringIO()
            with mock.patch.dict(os.environ, environment, clear=True), mock.patch.object(
                credentials, "_http", self.recorder(calls)
            ), contextlib.redirect_stdout(stdout):
                self.assertEqual(credentials.main(), 0)

            printed = stdout.getvalue()
            self.assertIn("::add-mask::sk-ant-oat01-minted", printed)
            written = github_env.read_text(encoding="utf-8")
            self.assertIn("ANTHROPIC_AUTH_TOKEN", written)
            self.assertIn("sk-ant-oat01-minted", written)
            self.assertNotIn("ANTHROPIC_API_KEY", written)

    def test_a_gateway_key_reaches_the_env_file_but_never_stdout(self) -> None:
        # GitHub masks the key only because it arrived as a secret, so nothing
        # printed may carry it, substituted into a header or otherwise.
        with tempfile.TemporaryDirectory() as tmp:
            github_env = Path(tmp) / "github.env"
            github_env.touch()
            environment = {
                "EXPECT_KEY": "true",
                "ANTHROPIC_API_KEY": "the-gateway-key",
                "API_BASE_URL": "https://gateway.example/anthropic",
                "API_CUSTOM_HEADERS": "Ocp-Apim-Subscription-Key: $API_KEY",
                "GITHUB_ENV": str(github_env),
            }
            stdout, stderr = io.StringIO(), io.StringIO()
            with mock.patch.dict(os.environ, environment, clear=True), contextlib.redirect_stdout(
                stdout
            ), contextlib.redirect_stderr(stderr):
                self.assertEqual(credentials.main(["--reusable"]), 0)

            self.assertNotIn("the-gateway-key", stdout.getvalue() + stderr.getvalue())
            written = github_env.read_text(encoding="utf-8")
            self.assertIn("ANTHROPIC_BASE_URL<<", written)
            self.assertIn("Ocp-Apim-Subscription-Key: the-gateway-key", written)

    def test_a_gateway_without_a_key_is_refused(self) -> None:
        with self.assertRaises(credentials.CredentialError) as raised:
            credentials.resolve_for_reusable(
                {"EXPECT_KEY": "false", "API_BASE_URL": "https://gateway.example"}
            )
        self.assertIn("no key is configured", str(raised.exception))
        self.assertEqual(credentials.resolve_for_reusable({"EXPECT_KEY": "false"}), {})

    def test_running_credentials_as_a_script_does_not_shadow_stdlib_select(self) -> None:
        # Graded jobs run this file by path, which puts the package directory on
        # sys.path. A module named select.py would shadow the stdlib and this
        # import would die.
        import sys

        script = Path(credentials.__file__).resolve()
        with tempfile.TemporaryDirectory() as tmp:
            github_env = Path(tmp) / "github.env"
            github_env.touch()
            completed = subprocess.run(
                [sys.executable, str(script)],
                capture_output=True,
                text=True,
                encoding="utf-8",
                env={
                    **os.environ,
                    "API_KEY": "sk-ant-a-key",
                    "SECRET_NAME": "K",
                    "GITHUB_ENV": str(github_env),
                    "FEDERATION_RULE_ID": "",
                },
            )
        self.assertEqual(
            completed.returncode, 0, completed.stderr or completed.stdout
        )


class TestActionLauncher(unittest.TestCase):
    """The composite action runs the checkout it was pinned at."""

    def setUp(self) -> None:
        import importlib.util

        path = Path(__file__).resolve().parent.parent / "bootstrap" / "launch.py"
        spec = importlib.util.spec_from_file_location("skillscope_launch", path)
        self.module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.module)

    def test_it_installs_from_the_action_checkout(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            (root / "pyproject.toml").write_text("[project]\nname = 'x'\n", encoding="utf-8")
            with mock.patch.dict(os.environ, {"SKILLSCOPE_ACTION_PATH": str(root)}):
                self.assertEqual(self.module.action_root(), root)


class TestSelection(unittest.TestCase):
    """What CI runs for a change, and what it is right to skip."""

    def setUp(self) -> None:
        self.repo = Repo(self)
        self.graded = tier0_dataset("alpha")
        self.graded[EVALUATIONS_KEY].append(
            {
                "id": "alpha-graded",
                TRIGGER_KEY: True,
                "prompt": "do it",
                "logs_contain": ["alpha.py"],
            }
        )
        self.repo.skill("alpha", dataset=self.graded)
        self.repo.skill("beta", dataset=tier0_dataset("beta"))
        self.repo.activate(
            routing_room="alpha,beta",
            infra_paths=".github/workflows/evals.yml",
        )

    def gpu(self, skill: str = "alpha") -> None:
        """Give `skill` a machine.yml asking for hardware this repo rations."""
        (self.repo.root / skill / "evals" / "machine.yml").write_text(
            "labels: [gpu]\n", encoding="utf-8"
        )
        self.repo.reactivate(
            scoped_runner="self-hosted",
            scoped_gate="enable_gpu_ci",
            scoped_environment="gpu-evals",
        )

    def test_only_skills_with_gradeable_behavior_get_a_leg(self) -> None:
        plan = select_module.plan(["alpha", "beta"], routing=True, labels=set())
        self.assertEqual([leg["skill"] for leg in plan["default"]], ["alpha"])
        self.assertNotIn("version", plan)
        for leg in plan["default"]:
            self.assertNotIn("version", leg)

    def test_a_touched_skill_is_selected(self) -> None:
        self.assertEqual(
            select_module.select_from_changes({"alpha/SKILL.md"}), ["alpha"]
        )

    def test_an_infra_path_selects_everything(self) -> None:
        # The workflow holds the routing set, so a change to it can move any
        # result.
        self.assertEqual(
            select_module.select_from_changes({".github/workflows/evals.yml"}),
            ["alpha", "beta"],
        )

    def test_an_unrelated_change_selects_nothing(self) -> None:
        self.assertEqual(select_module.select_from_changes({"README.md"}), [])

    def test_a_description_change_buys_a_routing_run(self) -> None:
        self.assertTrue(select_module.routing_needed({"alpha/SKILL.md"}))

    def test_a_dataset_change_buys_a_routing_run(self) -> None:
        self.assertTrue(select_module.routing_needed({"beta/evals/evals.json"}))

    def test_a_reference_file_under_a_skill_does_not(self) -> None:
        self.assertFalse(select_module.routing_needed({"alpha/reference.md"}))

    def test_an_unlisted_skills_description_is_not_a_routing_input(self) -> None:
        self.repo.skill("draft", dataset=tier0_dataset("draft"))
        self.assertFalse(select_module.routing_needed({"draft/SKILL.md"}))

    def test_with_no_routing_set_nothing_buys_a_routing_run(self) -> None:
        self.repo.reactivate(routing_room="")
        self.assertFalse(select_module.routing_needed({"alpha/SKILL.md"}))
        self.assertFalse(
            select_module.routing_needed({".github/workflows/evals.yml"})
        )

    def test_a_gated_leg_is_reported_rather_than_run(self) -> None:
        self.gpu()

        held = select_module.plan(["alpha"], routing=False, labels=set())
        self.assertEqual(held["default"], [])
        self.assertEqual(held["scoped"], [])
        self.assertEqual(held["skipped"], [{"skill": "alpha", "gate": "enable_gpu_ci"}])
        self.assertEqual(held["gates"], ["enable_gpu_ci"])

        labelled = select_module.plan(["alpha"], routing=False, labels={"enable_gpu_ci"})
        self.assertEqual(labelled["skipped"], [])
        self.assertEqual(len(labelled["scoped"]), 1)
        self.assertEqual(labelled["scoped"][0]["environment"], "gpu-evals")
        self.assertEqual(
            json.loads(labelled["scoped"][0]["runner"]),
            ["self-hosted", "gpu", "Linux"],
        )

        forced = select_module.plan(["alpha"], routing=False, labels=set(), ignore_gates=True)
        self.assertEqual(len(forced["scoped"]), 1)

    def test_credentials_split_the_two_matrices(self) -> None:
        # A job's credentials are fixed before its matrix expands, so legs that
        # read a scoped environment cannot share a job with legs that do not.
        self.gpu()
        plan = select_module.plan(["alpha", "beta"], routing=True, labels={"enable_gpu_ci"})
        self.assertTrue(all("environment" not in leg for leg in plan["default"]))
        self.assertTrue(all("environment" in leg for leg in plan["scoped"]))
        self.assertEqual([leg["skill"] for leg in plan["scoped"]], ["alpha"])

    def test_hardware_with_no_environment_stays_in_one_matrix(self) -> None:
        # Only credentials force a second job. A repo that rations a pool but
        # pays for it out of the same key should not get an extra one.
        (self.repo.root / "alpha" / "evals" / "machine.yml").write_text(
            "labels: [gpu]\n", encoding="utf-8"
        )
        self.repo.reactivate(scoped_runner="self-hosted", scoped_gate="enable_gpu_ci")
        plan = select_module.plan(["alpha"], routing=False, labels={"enable_gpu_ci"})
        self.assertEqual(plan["scoped"], [])
        self.assertEqual(len(plan["default"]), 1)
        self.assertEqual(
            json.loads(plan["default"][0]["runner"]), ["self-hosted", "gpu", "Linux"]
        )

    def test_one_bad_machine_yml_does_not_drop_the_matrix(self) -> None:
        self.repo.skill("gamma", dataset=self.graded)
        (self.repo.root / "gamma" / "evals" / "machine.yml").write_text(
            "os: [\n", encoding="utf-8"
        )
        with contextlib.redirect_stderr(io.StringIO()):
            plan = select_module.plan(["alpha", "gamma"], routing=False, labels=set())
        self.assertIn("alpha", [leg["skill"] for leg in plan["default"]])
        [broken] = [item for item in plan["skipped"] if item["skill"] == "gamma"]
        self.assertEqual(broken["gate"], "")
        self.assertIn("not valid YAML", broken["error"])
        self.assertNotIn("", plan["gates"])

    def test_a_gate_shared_by_two_held_skills_is_named_once(self) -> None:
        # `gates` is what a person has to add, and one label releases both.
        # This pins the set: an earlier revision of this change built `gates`
        # as a list and named the label once per skill. That the empty gate
        # of an unplanned leg is left out is
        # `test_one_bad_machine_yml_does_not_drop_the_matrix`'s.
        self.repo.skill("gamma", dataset=self.graded)
        self.gpu("alpha")
        self.gpu("gamma")
        plan = select_module.plan(["alpha", "gamma"], routing=False, labels=set())
        self.assertEqual([item["skill"] for item in plan["skipped"]], ["alpha", "gamma"])
        self.assertEqual(plan["gates"], ["enable_gpu_ci"])

    def unreadable_machine_yml(self) -> None:
        """Give gamma a machine.yml that exists and is not UTF-8."""
        self.repo.skill("gamma", dataset=self.graded)
        (self.repo.root / "gamma" / "evals" / "machine.yml").write_bytes(
            b"labels: [\xff\xfe]\n"
        )

    def test_a_machine_yml_that_is_not_utf8_does_not_drop_the_matrix(self) -> None:
        self.unreadable_machine_yml()
        with contextlib.redirect_stderr(io.StringIO()):
            plan = select_module.plan(["alpha", "gamma"], routing=False, labels=set())
        self.assertIn("alpha", [leg["skill"] for leg in plan["default"]])
        [broken] = [item for item in plan["skipped"] if item["skill"] == "gamma"]
        self.assertIn("could not be read", broken["error"])
        self.assertIn("machine.yml", broken["error"])

    @unittest.skipIf(
        os.name == "nt" or (hasattr(os, "geteuid") and os.geteuid() == 0),
        "file modes do not stop this process reading the file",
    )
    def test_a_machine_yml_that_cannot_be_opened_does_not_drop_the_matrix(self) -> None:
        self.repo.skill("gamma", dataset=self.graded)
        path = self.repo.root / "gamma" / "evals" / "machine.yml"
        path.write_text("labels: [gpu]\n", encoding="utf-8")
        path.chmod(0)
        self.addCleanup(path.chmod, 0o600)
        with contextlib.redirect_stderr(io.StringIO()):
            plan = select_module.plan(["alpha", "gamma"], routing=False, labels=set())
        self.assertIn("alpha", [leg["skill"] for leg in plan["default"]])
        [broken] = [item for item in plan["skipped"] if item["skill"] == "gamma"]
        self.assertIn("could not be read", broken["error"])

    def test_a_machine_yml_the_runner_may_not_open_does_not_drop_the_matrix(self) -> None:
        # The same OSError as the file-mode test above, on every platform and
        # as root, where file modes do not stop the read.
        self.repo.skill("gamma", dataset=self.graded)
        machine = self.repo.root / "gamma" / "evals" / "machine.yml"
        machine.write_text("labels: [gpu]\n", encoding="utf-8")
        read_text = Path.read_text

        def denied(path, *args, **kwargs):
            if path == machine:
                raise PermissionError(13, "Permission denied", str(path))
            return read_text(path, *args, **kwargs)

        with mock.patch.object(Path, "read_text", denied), \
                contextlib.redirect_stderr(io.StringIO()):
            plan = select_module.plan(["alpha", "gamma"], routing=False, labels=set())
        self.assertIn("alpha", [leg["skill"] for leg in plan["default"]])
        [broken] = [item for item in plan["skipped"] if item["skill"] == "gamma"]
        self.assertIn("could not be read", broken["error"])
        self.assertIn("Permission denied", broken["error"])

    def test_yaml_the_parser_rejects_without_a_yaml_error_does_not_drop_the_matrix(self) -> None:
        # Each of these is rejected with something other than a YAMLError:
        # ValueError, AttributeError, KeyError, and RecursionError for nesting
        # deeper than the interpreter allows.
        for name, text in (("date", "labels: 2001-13-45\n"),
                           ("timestamp tag", "labels: !!timestamp x\n"),
                           ("bool tag", "labels: !!bool x\n"),
                           ("nesting", "labels: " + "[" * 2_000 + "\n")):
            with self.subTest(name):
                self.repo.skill("gamma", dataset=self.graded)
                (self.repo.root / "gamma" / "evals" / "machine.yml").write_text(
                    text, encoding="utf-8"
                )
                with contextlib.redirect_stderr(io.StringIO()):
                    plan = select_module.plan(["alpha", "gamma"], routing=False, labels=set())
                self.assertIn("alpha", [leg["skill"] for leg in plan["default"]])
                [broken] = [item for item in plan["skipped"] if item["skill"] == "gamma"]
                self.assertIn("not valid YAML", broken["error"])

    def test_a_machine_yml_that_cannot_be_read_is_a_structural_error(self) -> None:
        # Reported against its skill, and the skill checked after it is still
        # checked: zeta's broken file is reported as well.
        self.unreadable_machine_yml()
        self.repo.skill("zeta", dataset=tier0_dataset("zeta"))
        (self.repo.root / "zeta" / "evals" / "machine.yml").write_text(
            "os: [\n", encoding="utf-8"
        )
        errors = datasets.structural_errors(["gamma", "zeta"])
        self.assertTrue(any("gamma" in e and "could not be read" in e for e in errors), errors)
        self.assertTrue(any("zeta" in e and "not valid YAML" in e for e in errors), errors)


class TestWhatABranchChanged(unittest.TestCase):
    """Selection is planned from the merge base, not from the base branch tip.

    A pull request names two commits, and the difference between their trees is
    not the same question as what the branch did. As soon as the base moves on
    without the branch, everything merged into it comes back in that diff, in
    reverse -- so a change to one skill re-runs its neighbours, and a base
    commit that touched an infra path re-runs the whole catalog.
    """

    def setUp(self) -> None:
        self.repo = Repo(self)
        self.repo.skill("alpha", dataset=tier0_dataset("alpha"))
        self.repo.skill("beta", dataset=tier0_dataset("beta"))
        self.repo.activate(
            routing_room="alpha,beta",
            infra_paths=".github/workflows/evals.yml",
        )
        self.git("init", "--quiet", "--initial-branch", "main")
        self.git("config", "user.email", "selftest@example.invalid")
        self.git("config", "user.name", "skillscope selftest")
        self.base = self.commit("everything so far")

    def git(self, *args: str) -> str:
        done = subprocess.run(
            ["git", "-C", str(self.repo.root), *args],
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=True,
        )
        return done.stdout.strip()

    def commit(self, message: str) -> str:
        self.git("add", "--all")
        self.git("commit", "--quiet", "--allow-empty", "-m", message)
        return self.git("rev-parse", "HEAD")

    def write(self, relative: str, text: str) -> None:
        path = self.repo.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")

    def branch_behind_an_advanced_base(self) -> tuple[str, str]:
        """A branch off `main`, with `main` moving on after it left.

        Returns the base branch's new tip and the branch's head -- the pair a
        pull request event hands CI.
        """
        self.git("checkout", "--quiet", "-b", "touches-alpha")
        self.write("alpha/SKILL.md", "---\nname: alpha\ndescription: Does alpha things now.\n---\n")
        head = self.commit("edit one skill")

        self.git("checkout", "--quiet", "main")
        self.write(".github/workflows/evals.yml", "name: evals\n")
        base = self.commit("something else lands on the base branch")
        return base, head

    def test_a_branch_is_planned_for_its_own_commits(self) -> None:
        base, head = self.branch_behind_an_advanced_base()
        self.assertEqual(select_module.changed_paths(base, head), ["alpha/SKILL.md"])

    def test_the_base_branchs_own_commits_are_not_this_branchs(self) -> None:
        # The regression this pins: the plain diff between the two commits
        # names a file only the base branch touched, and that file is an infra
        # path, so planning from it re-runs every skill in the repo.
        base, head = self.branch_behind_an_advanced_base()
        self.assertIn(
            ".github/workflows/evals.yml",
            self.git("diff", "--name-only", base, head).splitlines(),
        )
        self.assertEqual(
            select_module.select_from_changes(set(select_module.changed_paths(base, head))),
            ["alpha"],
        )

    def test_a_branch_that_does_touch_an_infra_path_still_re_runs_everything(self) -> None:
        self.git("checkout", "--quiet", "-b", "touches-the-harness")
        self.write(".github/workflows/evals.yml", "name: evals\n")
        head = self.commit("edit the harness")
        self.assertEqual(
            select_module.select_from_changes(
                set(select_module.changed_paths(self.base, head))
            ),
            ["alpha", "beta"],
        )

    def test_unrelated_histories_fall_back_to_the_plain_diff(self) -> None:
        # No common ancestor to diff from -- a clone too shallow to hold one,
        # or histories that really are unrelated. Selecting too much costs a
        # slow run; selecting too little ships an untested change.
        self.git("checkout", "--quiet", "--orphan", "elsewhere")
        self.git("rm", "-rq", "--cached", ".")
        self.write("beta/SKILL.md", "---\nname: beta\ndescription: Does beta things now.\n---\n")
        head = self.commit("a history of its own")

        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr):
            changed = select_module.changed_paths(self.base, head)
        self.assertIn("no merge base", stderr.getvalue())
        self.assertIn("beta/SKILL.md", changed)


class TestCaseExpectations(unittest.TestCase):
    """`skill_should_trigger` is the whole expectation."""

    def test_a_triggering_evaluation_targets_the_owning_skill(self) -> None:
        cases, errors = parse(triggers(id="a", prompt="p"))
        self.assertEqual(errors, [])
        self.assertEqual(cases[0].expect_skill, "demo-skill")
        self.assertEqual(cases[0].category, "positive")

    def test_a_non_triggering_evaluation_is_a_near_miss_for_the_owning_skill(self) -> None:
        cases, errors = parse(triggers_nothing(id="a", prompt="p"))
        self.assertEqual(errors, [])
        self.assertIsNone(cases[0].expect_skill)
        self.assertEqual(cases[0].category, "near_miss")

    def test_shared_pool_cases_are_unrelated(self) -> None:
        cases, errors = parse(triggers_nothing(id="a", prompt="p"), skill=None)
        self.assertEqual(errors, [])
        self.assertIsNone(cases[0].expect_skill)
        self.assertEqual(cases[0].category, "unrelated")

    def test_both_kinds_live_in_one_array(self) -> None:
        cases, errors = parse(
            {
                EVALUATIONS_KEY: [
                    {"id": "a", TRIGGER_KEY: True, "prompt": "p"},
                    {"id": "b", TRIGGER_KEY: False, "prompt": "q"},
                ]
            }
        )
        self.assertEqual(errors, [])
        self.assertEqual([c.skill_should_trigger for c in cases], [True, False])

    def test_has_behavior_only_when_something_is_asserted(self) -> None:
        cases, _ = parse(
            {
                EVALUATIONS_KEY: [
                    {"id": "a", TRIGGER_KEY: True, "prompt": "p"},
                    {
                        "id": "b",
                        TRIGGER_KEY: True,
                        "prompt": "p",
                        "expected_behavior": ["do the thing"],
                    },
                ]
            }
        )
        self.assertFalse(cases[0].has_behavior)
        self.assertTrue(cases[1].has_behavior)


class TestDatasetRejections(unittest.TestCase):
    def test_missing_id(self) -> None:
        _, errors = parse(triggers(prompt="p"))
        self.assertTrue(any("`id`" in e for e in errors), errors)

    def test_missing_prompt(self) -> None:
        _, errors = parse(triggers(id="a"))
        self.assertTrue(any("`prompt`" in e for e in errors), errors)

    def test_the_trigger_flag_is_required(self) -> None:
        # Defaulting it would recreate the hazard the flag exists to remove:
        # an omitted field silently deciding the routing expectation.
        _, errors = parse({EVALUATIONS_KEY: [{"id": "a", "prompt": "p"}]})
        self.assertTrue(any(TRIGGER_KEY in e for e in errors), errors)

    def test_the_trigger_flag_must_be_a_boolean(self) -> None:
        for value in ("yes", "true", 1, None):
            with self.subTest(value=value):
                _, errors = parse(
                    {EVALUATIONS_KEY: [{"id": "a", "prompt": "p", TRIGGER_KEY: value}]}
                )
                self.assertTrue(any(TRIGGER_KEY in e for e in errors), errors)

    def test_an_empty_dataset(self) -> None:
        _, errors = parse({EVALUATIONS_KEY: []})
        self.assertTrue(any("non-empty array" in e for e in errors), errors)

    def test_evaluations_must_be_an_array(self) -> None:
        _, errors = parse({EVALUATIONS_KEY: {"id": "a", "prompt": "p"}})
        self.assertTrue(any("non-empty array" in e for e in errors), errors)

    def test_a_non_triggering_evaluation_takes_a_prompt_and_nothing_else(self) -> None:
        # No skill is ever loaded for these, so there is no behavioral phase for
        # an assertion to be graded in or a workspace to be staged into.
        for key, value in (
            ("expected_behavior", ["x"]),
            ("unexpected_behavior", ["x"]),
            ("logs_contain", ["x"]),
            ("files_exist", ["x"]),
            ("workspace", "evals/files/thing"),
        ):
            with self.subTest(key):
                _, errors = parse(triggers_nothing(id="a", prompt="p", **{key: value}))
                self.assertTrue(
                    any(f"`{key}`" in e and TRIGGER_KEY in e for e in errors), errors
                )

    def test_a_non_triggering_evaluation_never_reaches_behavioral(self) -> None:
        cases, errors = parse(triggers_nothing(id="a", prompt="p", note="why"))
        self.assertEqual(errors, [])
        self.assertFalse(cases[0].has_behavior)

    def test_the_shared_pool_cannot_expect_a_trigger(self) -> None:
        _, errors = parse(triggers(id="a", prompt="p"), skill=None)
        self.assertEqual(len(errors), 1, errors)
        self.assertIn("belongs to no skill", errors[0])

    def test_string_lists_reject_a_bare_string(self) -> None:
        _, errors = parse(triggers(id="a", prompt="p", expected_behavior="do the thing"))
        self.assertTrue(any("array of non-empty strings" in e for e in errors), errors)

    def test_duplicate_ids_are_found(self) -> None:
        cases, _ = parse(
            {
                EVALUATIONS_KEY: [
                    {"id": "a", TRIGGER_KEY: True, "prompt": "p"},
                    {"id": "a", TRIGGER_KEY: False, "prompt": "q"},
                ]
            }
        )
        self.assertEqual(datasets.duplicate_ids(cases), ["a"])


class TestTier0(unittest.TestCase):
    def setUp(self) -> None:
        self.repo = Repo(self)
        self.repo.skill("demo-skill", dataset=tier0_dataset("demo"))
        self.repo.activate()

    def test_thin_dataset_is_rejected(self) -> None:
        cases, _ = parse(triggers(id="a", prompt="p"))
        errors = datasets.tier0_errors("demo-skill", cases)
        self.assertTrue(any(f"{TRIGGER_KEY}: true" in e for e in errors), errors)
        self.assertTrue(any(f"{TRIGGER_KEY}: false" in e for e in errors), errors)

    def test_the_minimum_dataset_passes(self) -> None:
        cases, errors = parse(tier0_dataset("demo"), skill="demo-skill")
        self.assertEqual(errors, [])
        self.assertEqual(datasets.tier0_errors("demo-skill", cases), [])

    def test_a_skill_with_no_dataset_is_reported(self) -> None:
        self.repo.skill("bare-skill")
        errors = datasets.tier0_errors("bare-skill", [])
        self.assertEqual(len(errors), 1)
        self.assertIn("no eval dataset", errors[0])


class TestTheDatasetBarIsTheRepos(unittest.TestCase):
    """The coverage bar is configuration, and only the command line sets it.

    A repo adopting these checks over a catalogue written before them has to be
    able to lower the bar, or it runs none of the checks at all. What that must
    never become is a number the skill under review can move: the point of the
    bar is that something outside the skill decides it.
    """

    def setUp(self) -> None:
        self.repo = Repo(self)

    def test_a_lowered_bar_accepts_what_the_default_rejects(self) -> None:
        self.repo.skill("demo-skill", dataset=tier0_dataset("demo"))
        self.repo.activate()
        thin, _ = parse(
            {
                EVALUATIONS_KEY: [
                    {"id": "yes", TRIGGER_KEY: True, "prompt": "do demo work"},
                    {"id": "no", TRIGGER_KEY: False, "prompt": "unrelated"},
                ]
            },
            skill="demo-skill",
        )
        self.assertNotEqual(datasets.tier0_errors("demo-skill", thin), [])
        self.repo.reactivate(min_positive=1, min_negative=1)
        self.assertEqual(datasets.tier0_errors("demo-skill", thin), [])

    def test_a_raised_bar_rejects_what_the_default_accepts(self) -> None:
        self.repo.skill("demo-skill", dataset=tier0_dataset("demo"))
        self.repo.activate(min_positive=99)
        cases, _ = parse(tier0_dataset("demo"), skill="demo-skill")
        errors = datasets.tier0_errors("demo-skill", cases)
        self.assertTrue(any("at least 99" in e for e in errors), errors)

    def test_zero_for_both_stops_requiring_a_dataset(self) -> None:
        self.repo.skill("bare-skill")
        self.repo.activate()
        self.assertNotEqual(datasets.tier0_errors("bare-skill", []), [])
        self.repo.reactivate(min_positive=0, min_negative=0)
        self.assertEqual(datasets.tier0_errors("bare-skill", []), [])

    def test_one_bar_still_standing_still_requires_a_dataset(self) -> None:
        """Only *both* at zero means "not required"; one of them does not."""
        self.repo.skill("bare-skill")
        self.repo.activate(min_positive=0, min_negative=1)
        errors = datasets.tier0_errors("bare-skill", [])
        self.assertEqual(len(errors), 1)
        self.assertIn("no eval dataset", errors[0])

    def test_a_dataset_that_exists_is_read_even_with_the_bar_off(self) -> None:
        """Off means "not required of every skill", not "unread where present"."""
        self.repo.skill("demo-skill", dataset=tier0_dataset("demo"))
        self.repo.activate(min_positive=0, min_negative=0)
        self.assertIn("demo-skill", datasets.skills_with_datasets())
        cases = datasets.routing_cases(["demo-skill"])
        self.assertTrue(cases)

    def test_the_bar_is_not_settable_from_inside_a_skill(self) -> None:
        """The governance property, asserted rather than assumed.

        A file a skill author can edit must not move the number their own
        skill is judged by, whatever it is called or wherever in the skill it
        sits. Nothing reads these; the test exists so that stays true.
        """
        folder = self.repo.skill("bare-skill")
        for name in ("skillscope.json", "config.yml", "evals/skillscope.yml"):
            path = folder / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(
                '{"min_positive": 0, "min_negative": 0}', encoding="utf-8"
            )
        self.repo.activate()
        errors = datasets.tier0_errors("bare-skill", [])
        self.assertEqual(len(errors), 1)
        self.assertIn("no eval dataset", errors[0])

    def test_the_bar_is_not_settable_from_the_environment(self) -> None:
        """No environment fallback, unlike SKILLSCOPE_SKILLS.

        A self-hosted runner's environment is set by whoever administers the
        machine, who is not the person reviewing the workflow diff. Adding a
        fallback here would quietly widen who can lower the bar.
        """
        self.repo.skill("bare-skill")
        for key in ("SKILLSCOPE_MIN_POSITIVE", "SKILLSCOPE_MIN_NEGATIVE"):
            os.environ[key] = "0"
            self.addCleanup(os.environ.pop, key, None)
        self.repo.activate()
        errors = datasets.tier0_errors("bare-skill", [])
        self.assertEqual(len(errors), 1)
        self.assertIn("no eval dataset", errors[0])

    def test_a_bar_that_is_not_a_count_is_refused(self) -> None:
        for value in ("-1", "two", "1.5"):
            with self.subTest(value=value):
                with self.assertRaises(SystemExit) as caught:
                    config.build(self.repo.root, min_positive=value)
                self.assertIn("--min-positive", str(caught.exception))

    def test_a_blank_bar_is_the_default(self) -> None:
        """A workflow input nobody filled in is the same as no flag at all."""
        cfg = config.build(self.repo.root, min_positive="", min_negative=None)
        self.assertEqual(cfg.min_positive, config.DEFAULT_MIN_POSITIVE)
        self.assertEqual(cfg.min_negative, config.DEFAULT_MIN_NEGATIVE)

    def _structural_stdout(self, *flags: str) -> str:
        """Run `structural` the way CI does, through argparse, and read stdout."""
        previous = config.use(None)
        self.addCleanup(config.use, previous)
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            code = cli.main(["--repo", str(self.repo.root), "structural", *flags])
        self.assertEqual(code, 0, stdout.getvalue())
        return stdout.getvalue()

    def test_the_applied_bar_is_printed_whether_it_is_on_or_off(self) -> None:
        """The one test here that goes in at the flags rather than the config.

        Every other test in this class calls `config.build` directly, so all
        of them would keep passing if the flags stopped reaching it. This one
        takes the path CI takes, and reads back the line that tells a reviewer
        which bar a given run was holding its skills to.
        """
        self.repo.skill("demo-skill", dataset=tier0_dataset("demo"))
        self.assertIn(
            f"dataset bar: {config.DEFAULT_MIN_POSITIVE} positive, "
            f"{config.DEFAULT_MIN_NEGATIVE} negative",
            self._structural_stdout(),
        )
        self.assertIn(
            "dataset bar: off",
            self._structural_stdout("--min-positive", "0", "--min-negative", "0"),
        )


class TestExtendedDataset(unittest.TestCase):
    """The optional second dataset: same format, no bar, opt-in run."""

    def setUp(self) -> None:
        self.repo = Repo(self)
        self.repo.activate()

    def extra(self) -> dict:
        return {
            EVALUATIONS_KEY: [
                {
                    "id": "extended-one",
                    TRIGGER_KEY: True,
                    "prompt": "p",
                    "expected_behavior": ["do the thing"],
                }
            ]
        }

    def load(self, payload: dict | None, *, extended: bool) -> list:
        name = f"skill-{int(payload is not None)}{int(extended)}"
        self.repo.skill(name, dataset=tier0_dataset(name), extended=payload)
        return datasets.load_dataset(name, extended=extended)

    def test_cases_are_added_only_when_asked_for(self) -> None:
        required = {c.id for c in self.load(self.extra(), extended=False)}
        both = {c.id for c in self.load(self.extra(), extended=True)}
        self.assertNotIn("extended-one", required)
        self.assertIn("extended-one", both)

    def test_extended_cases_are_marked_and_others_are_not(self) -> None:
        cases = {c.id: c for c in self.load(self.extra(), extended=True)}
        self.assertTrue(cases["extended-one"].extended)
        self.assertFalse(any(c.extended for c in cases.values() if c.id != "extended-one"))

    def test_a_missing_file_is_not_an_error(self) -> None:
        self.assertTrue(self.load(None, extended=True))

    def test_extended_cases_do_not_count_towards_tier0(self) -> None:
        # Otherwise a skill could clear the mandatory bar with prompts this
        # repo never runs.
        self.repo.skill("demo-skill", dataset=tier0_dataset("demo"))
        cases, errors = parse(tier0_dataset("demo"), skill="demo-skill", extended=True)
        self.assertEqual(errors, [])
        self.assertTrue(all(c.extended for c in cases))
        self.assertTrue(
            datasets.tier0_errors("demo-skill", [c for c in cases if not c.extended])
        )

    def test_the_format_is_the_same_one(self) -> None:
        # No separate parser, so an extended dataset is rejected for the same
        # reasons the required one is.
        _, errors = parse(triggers(prompt="p"), extended=True)
        self.assertTrue(any("`id`" in e for e in errors), errors)


class TestWholeRepoStructure(unittest.TestCase):
    """What `skillscope structural` guarantees about a repo, whichever repo it is."""

    def setUp(self) -> None:
        self.repo = Repo(self)
        self.hooks = "def check(run, case, ctx):\n    pass\n"
        self.repo.skill(
            "alpha",
            dataset=tier0_dataset("alpha"),
            hooks=self.hooks,
            workspace={"evals/files/stub/main.py": "print('hi')\n"},
        )
        self.repo.skill("beta", dataset=tier0_dataset("beta"))
        self.repo.activate(routing_room="alpha,beta")

    def test_a_healthy_repo_checks_out_clean(self) -> None:
        self.assertEqual(datasets.structural_errors(), [])

    def test_a_skill_without_a_dataset_fails_the_structural_checks(self) -> None:
        self.repo.skill("undocumented")
        self.assertTrue(any("undocumented" in e for e in datasets.structural_errors()))

    def test_duplicate_ids_across_skills_are_caught(self) -> None:
        # Ids are repo-wide because routing pools every listed skill's cases.
        self.repo.skill("gamma", dataset=tier0_dataset("alpha"))
        self.assertTrue(any("duplicate case id" in e for e in datasets.structural_errors()))

    def test_a_workspace_pointing_nowhere_is_caught(self) -> None:
        dataset = tier0_dataset("delta")
        dataset[EVALUATIONS_KEY].append(
            {
                "id": "delta-staged",
                TRIGGER_KEY: True,
                "prompt": "edit it",
                "workspace": "evals/files/missing",
                "files_exist": ["main.py"],
            }
        )
        self.repo.skill("delta", dataset=dataset)
        self.assertTrue(any("`workspace`" in e for e in datasets.structural_errors()))

    def test_every_skill_with_a_dataset_is_a_declared_skill(self) -> None:
        self.assertEqual(
            sorted(datasets.declared_skills()), sorted(datasets.skills_with_datasets())
        )

    def test_every_listed_skill_brings_prompts_to_the_routing_run(self) -> None:
        # A skill in the room with no gradeable prompt of its own would silently
        # drop out of the score rather than failing.
        listed = config.active().routing_room
        cases = datasets.routing_cases(list(listed))
        covered = {case.expect_skill for case in cases if case.expect_skill}
        self.assertEqual(sorted(covered), sorted(listed))


    def test_the_shipped_negatives_pool_parses(self) -> None:
        shared = datasets.load_shared_negatives()
        self.assertTrue(shared)
        self.assertTrue(all(c.category == "unrelated" for c in shared))

    def test_template_is_a_valid_dataset(self) -> None:
        # New owners copy this file, so a template the parser rejects would
        # greet every one of them with an error they did not cause.
        template = json.loads(datasets.TEMPLATE.read_text(encoding="utf-8"))
        cases, errors = parse(template, skill="alpha")
        self.assertEqual(errors, [])
        self.assertEqual(datasets.tier0_errors("alpha", cases), [])


class TestTheGateAPaidRunPassesFirst(unittest.TestCase):
    """Which skills the structural checks cover before any tokens are spent.

    A run asked for one skill is gated on that skill. Holding it back for a
    neighbour's mistake would make one skill's malformed file everybody else's
    problem, and the repo-wide answer is what `structural` is for.
    """

    def setUp(self) -> None:
        self.repo = Repo(self)
        self.repo.skill("alpha", dataset=tier0_dataset("alpha"))
        # The neighbour, with a machine.yml naming a key that does not exist.
        self.repo.skill(
            "beta", dataset=tier0_dataset("beta"), machine="runner_type: mi300x\n"
        )
        self.repo.activate(routing_room="alpha,beta")

    def args(self, *argv) -> argparse.Namespace:
        return cli.build_parser().parse_args([*argv, "--skip-preflight"])

    def fails(self, call, *arguments) -> str:
        """The stderr of a gate that stopped the run."""
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr), self.assertRaises(SystemExit):
            call(*arguments)
        return stderr.getvalue()

    def test_a_neighbours_mistake_does_not_stop_a_run_of_one_skill(self) -> None:
        selected = cli._prepare_graded_run(self.args("behavioral", "--skill", "alpha"))
        self.assertEqual(selected, ["alpha"])

    def test_the_selected_skills_own_mistake_still_stops_it(self) -> None:
        stderr = self.fails(
            cli._prepare_graded_run, self.args("behavioral", "--skill", "beta")
        )
        self.assertIn("runner_type", stderr)

    def test_routing_is_gated_on_everyone_in_the_room(self) -> None:
        # A routing score is about all of them, so all of them are read --
        # whichever one --skill narrows the report to.
        stderr = self.fails(
            cli._prepare_graded_run,
            self.args("routing", "--skill", "alpha"),
            ["alpha", "beta"],
        )
        self.assertIn("runner_type", stderr)

    def test_routing_reads_the_room_and_not_the_repo(self) -> None:
        # A routing run leaves --skill off, so the gate has to take its scope
        # from the room rather than from "every skill that has a dataset".
        self.repo.reactivate(routing_room="alpha")
        args = self.args("routing", "--routing-room", "alpha")
        self.assertEqual(cli._prepare_graded_run(args, ["alpha"]), ["alpha", "beta"])

    def test_the_repo_wide_check_still_covers_the_repo(self) -> None:
        self.assertIn("runner_type", self.fails(cli._structural_or_exit))

    def test_a_neighbours_broken_link_is_not_this_runs_problem(self) -> None:
        (self.repo.root / "beta" / "reference.md").write_text(
            "[gone](./nowhere.md)\n", encoding="utf-8"
        )
        self.assertIn("nowhere.md", self.fails(cli._structural_or_exit))
        self.assertEqual(cli._structural_or_exit(["alpha"]), [])

    def test_the_docs_tree_waits_for_the_repo_wide_check(self) -> None:
        # --docs is a repo's own markdown, so it belongs to no skill's run.
        self.repo.reactivate(docs="*.md")
        (self.repo.root / "README.md").write_text("[gone](./nowhere.md)\n", encoding="utf-8")
        self.assertIn("README.md", self.fails(cli._structural_or_exit))
        self.assertEqual(cli._structural_or_exit(["alpha"]), [])

    def test_a_duplicate_id_outside_the_scope_is_the_repo_wide_checks_business(self) -> None:
        self.repo.skill("gamma", dataset=tier0_dataset("alpha"))
        self.assertEqual(datasets.structural_errors(["alpha"]), [])
        self.assertTrue(
            any("duplicate case id" in e for e in datasets.structural_errors())
        )


class TestSkillStructure(unittest.TestCase):
    """The skill folder itself: what the format requires, and what a repo adds."""

    def setUp(self) -> None:
        self.repo = Repo(self)
        self.folder = self.repo.skill("demo-skill", dataset=tier0_dataset("demo"))
        self.repo.activate()

    def write(self, text: str, skill: str = "demo-skill") -> None:
        (self.repo.root / skill / "SKILL.md").write_text(text, encoding="utf-8")

    def declares(self, frontmatter: str, body: str = "\n# Demo\n") -> None:
        self.write(f"---\n{frontmatter}\n---\n{body}")

    def test_a_skill_in_shape_reports_nothing(self) -> None:
        self.assertEqual(structure.errors(), [])

    def test_a_skill_md_without_frontmatter_is_never_loaded_by_an_agent(self) -> None:
        self.write("# Demo\n\nNo frontmatter at all.\n")
        errors = structure.errors()
        self.assertEqual(len(errors), 1, errors)
        self.assertIn("frontmatter", errors[0])

    def test_frontmatter_that_is_not_yaml_is_reported_as_such(self) -> None:
        self.declares("name: [demo-skill\ndescription: broken")
        self.assertTrue(any("not valid YAML" in e for e in structure.errors()))

    def test_yaml_the_parser_rejects_without_a_yaml_error_is_reported_too(self) -> None:
        # Each of these is rejected with something other than a YAMLError:
        # ValueError, AttributeError, KeyError, and RecursionError for nesting
        # deeper than the interpreter allows. Each used to end the structural
        # check with a traceback.
        for name, frontmatter in (
            ("date", "name: demo-skill\ndescription: d\nupdated: 2001-13-45"),
            ("timestamp tag", "name: demo-skill\ndescription: d\nupdated: !!timestamp x"),
            ("bool tag", "name: demo-skill\ndescription: d\ndraft: !!bool x"),
            ("nesting", "name: demo-skill\ndescription: " + "[" * 2_000),
        ):
            with self.subTest(name):
                self.declares(frontmatter)
                errors = structure.errors()
                self.assertEqual(len(errors), 1, errors)
                self.assertIn("not valid YAML", errors[0])

    def test_frontmatter_that_is_not_a_mapping_is_reported(self) -> None:
        self.declares("- demo-skill\n- a list, not a mapping")
        self.assertTrue(any("must be a mapping" in e for e in structure.errors()))

    def test_a_missing_name_or_description_is_reported_separately(self) -> None:
        self.declares("summary: neither field is here")
        errors = structure.errors()
        self.assertEqual(len(errors), 2, errors)
        self.assertTrue(any("`name`" in e for e in errors))
        self.assertTrue(any("`description`" in e for e in errors))

    def test_a_name_that_disagrees_with_the_folder_is_reported(self) -> None:
        # The folder name is the skill's identity in its dataset, in a routing
        # verdict, and in the report, so a frontmatter name that differs makes
        # every one of those about a skill that does not exist.
        self.declares("name: other-skill\ndescription: Does things.")
        self.assertTrue(any("`demo-skill`" in e for e in structure.errors()))

    def test_a_name_that_is_not_lowercase_with_hyphens_is_reported(self) -> None:
        self.repo.skill("Demo_Skill", dataset=tier0_dataset("odd"))
        self.assertTrue(
            any("lowercase-with-hyphens" in e for e in structure.errors())
        )

    def test_a_name_longer_than_the_format_allows_is_reported(self) -> None:
        long_name = "a" * (structure.MAX_NAME_LENGTH + 1)
        self.repo.skill(long_name, dataset=tier0_dataset("long"))
        self.assertTrue(
            any(f"{len(long_name)} characters" in e for e in structure.errors())
        )

    def test_a_name_claiming_a_reserved_word_is_reported(self) -> None:
        self.repo.skill("claude-helper", dataset=tier0_dataset("helper"))
        self.assertTrue(any("`claude`" in e for e in structure.errors()))

    def test_a_description_longer_than_the_format_allows_is_reported(self) -> None:
        self.declares(
            f"name: demo-skill\ndescription: {'d' * (structure.MAX_DESCRIPTION_LENGTH + 1)}"
        )
        self.assertTrue(any("`description` is" in e for e in structure.errors()))

    def test_a_body_past_the_limit_is_reference_material_in_the_wrong_file(self) -> None:
        lines = "\n".join(f"line {i}" for i in range(structure.MAX_BODY_LINES + 1))
        self.declares("name: demo-skill\ndescription: Does things.", f"\n{lines}\n")
        self.assertTrue(any("sibling files" in e for e in structure.errors()))

    def test_blank_lines_around_the_body_do_not_count_against_it(self) -> None:
        lines = "\n".join(f"line {i}" for i in range(structure.MAX_BODY_LINES))
        self.declares("name: demo-skill\ndescription: Does things.", f"\n\n{lines}\n\n\n")
        self.assertEqual(structure.errors(), [])

    def test_a_globbed_directory_with_no_skill_file_is_passed_over(self) -> None:
        # A directory holding no SKILL.md is not a skill, and the default glob
        # matches every directory in the repo, so reporting one would be a line
        # per README folder.
        (self.repo.root / "notes").mkdir(parents=True)
        self.assertEqual(structure.errors(), [])

    def test_a_repo_that_requires_nothing_extra_requires_nothing_extra(self) -> None:
        self.assertEqual(structure.errors(), [])

    def test_a_file_the_repo_requires_of_every_skill_has_to_be_there(self) -> None:
        self.repo.reactivate(skill_files="skill-card.md")
        errors = structure.errors()
        self.assertEqual(len(errors), 1, errors)
        self.assertIn("skill-card.md", errors[0])

    def test_a_required_card_has_to_carry_the_sections_it_is_for(self) -> None:
        self.repo.reactivate(
            skill_files="skill-card.md", skill_sections="Description,Owner,License"
        )
        (self.folder / "skill-card.md").write_text(
            "# Skill Card\n\n## Description\n\nWhat it does.\n\n## Owner\n\n", encoding="utf-8"
        )
        errors = structure.errors()
        self.assertEqual(len(errors), 2, errors)
        self.assertTrue(any("`## Owner` section is empty" in e for e in errors))
        self.assertTrue(any("no `## License` section" in e for e in errors))

    def test_a_complete_card_passes(self) -> None:
        self.repo.reactivate(
            skill_files="skill-card.md", skill_sections="Description,Owner,License"
        )
        (self.folder / "skill-card.md").write_text(
            "# Skill Card\n\n## Description\n\nWhat it does.\n\n"
            "## Owner\n\nA team.\n\n## License\n\nMIT\n",
            encoding="utf-8",
        )
        self.assertEqual(structure.errors(), [])

    def test_a_required_file_that_is_not_markdown_only_has_to_exist(self) -> None:
        self.repo.reactivate(
            skill_files="scripts/detect.py", skill_sections="Description"
        )
        path = self.folder / "scripts" / "detect.py"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("print('hi')\n", encoding="utf-8")
        self.assertEqual(structure.errors(), [])

    def test_a_malformed_skill_stops_a_run_before_it_spends_anything(self) -> None:
        self.declares("name: demo-skill")
        with self.assertRaises(SystemExit):
            cli._structural_or_exit()


class TestARepoWhereNoSkillWasFound(unittest.TestCase):
    """Grading nothing is reported, because a green check for it would lie."""

    def test_finding_no_skill_is_itself_the_finding(self) -> None:
        repo = Repo(self)
        repo.activate()
        errors = structure.errors()
        self.assertEqual(len(errors), 1, errors)
        self.assertIn("no skill found", errors[0])

    def test_the_globs_that_matched_nothing_are_named(self) -> None:
        # A glob pointing somewhere the skills are not is the usual cause, so
        # the message has to say which one was used.
        repo = Repo(self)
        repo.skill("shipped", dataset=tier0_dataset("shipped"), where="agents/skills")
        repo.activate(skills_dir="skills/*")
        self.assertIn("skills/*", structure.errors()[0])

    def test_an_example_glob_is_offered_only_to_a_caller_who_passed_none(self) -> None:
        # Suggesting one to a caller who just passed one would be suggesting
        # the glob that found nothing.
        repo = Repo(self)
        repo.activate()
        self.assertIn("such as", structure.errors()[0])
        repo.reactivate(skills_dir="skills/*")
        self.assertNotIn("such as", structure.errors()[0])

    def test_a_run_asked_for_docs_still_has_work_to_do(self) -> None:
        # --docs is a repo checking its own prose, which is a real run in a
        # repo that ships no skill at all.
        repo = Repo(self)
        repo.activate(docs="*.md")
        self.assertEqual(structure.errors(), [])


class TestAStructuralRunLeavesARecord(unittest.TestCase):
    """What a structural run writes down, which used to be nothing at all.

    Routing and behavioral have always left one JSON file per run under
    `.skillscope/runs/`. Structural left prose on stderr when it failed and
    silence when it passed, so nothing could be rendered, aggregated, or
    compared against the run before it.

    The three statuses are the point. `failed` is everything the old
    `list[str]` carried. `passed` is what a clean run could not say. And
    `incomplete` is what neither could: a check that got no answer, as against
    one that found nothing -- which is the only way a green run can lie.
    """

    def setUp(self) -> None:
        self.repo = Repo(self)
        self.repo.skill("alpha", dataset=tier0_dataset("alpha"))
        self.repo.skill("beta", dataset=tier0_dataset("beta"))
        self.repo.activate()

    def run_structural(self, *argv) -> tuple[int, str, str]:
        """`skillscope structural`, with its two streams captured."""
        args = cli.build_parser().parse_args(["structural", *argv])
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = cli.cmd_structural(args)
        return code, out.getvalue(), err.getvalue()

    def report_dict(self, *argv) -> tuple[int, dict]:
        """`skillscope structural`, with its record parsed."""
        output = self.repo.root / "parsed.json"
        code, _, _ = self.run_structural("--output", str(output), *argv)
        return code, json.loads(output.read_text(encoding="utf-8"))

    def reports(self) -> list[Path]:
        return sorted((self.repo.root / cli.RUNS_DIRNAME).glob("structural-*.json"))

    def gate_reports(self) -> list[Path]:
        return sorted((self.repo.root / cli.RUNS_DIRNAME).glob(f"{cli.GATE_LABEL}-*.json"))

    def record(self, path: Path) -> dict:
        return json.loads(path.read_text(encoding="utf-8"))

    def status_of(self, report: dict, check: str, skill: str | None) -> list[str]:
        return [
            result["status"]
            for result in report["cases"]
            if result["check"] == check and result["skill"] == skill
        ]

    # -- Scenario 1 ------------------------------------------------------
    def test_a_clean_run_still_leaves_a_record(self) -> None:
        code, _, _ = self.run_structural()
        self.assertEqual(code, 0)

        [path] = self.reports()
        report = self.record(path)
        # Every check the registry names, against every skill the run covered.
        # Not a sample of them: the whole reason the ids exist is that a report
        # can be asked which checks ran.
        for skill in ("alpha", "beta"):
            for check in structure.FORMAT_CHECKS:
                self.assertEqual(
                    self.status_of(report, check, skill), ["passed"], f"{check} {skill}"
                )
        self.assertEqual(report["totals"]["failed"], 0)
        self.assertEqual(report["totals"]["checks_known"], len(checks.CHECKS))

    def test_every_recorded_check_is_one_the_registry_names(self) -> None:
        # A checker that invents an id produces a finding nothing can compare
        # between runs. `summarize` refuses it; this is what says the three
        # checkers stay inside the registry.
        self.run_structural()
        report = self.record(self.reports()[0])
        for result in report["cases"]:
            self.assertIn(result["check"], checks.BY_ID)
            self.assertIn(result["status"], checks.STATUSES)

    # -- Scenario 2 ------------------------------------------------------
    def test_a_failure_is_recorded_beside_the_checks_that_passed(self) -> None:
        (self.repo.root / "beta" / "SKILL.md").write_text(
            "---\nname: beta\n---\n\nbody\n", encoding="utf-8"
        )
        code, _, _ = self.run_structural()
        self.assertEqual(code, 1)

        # Written despite the failure. A run that found something is exactly
        # the run whose record is worth keeping, and the old code exited
        # before it could write one.
        [path] = self.reports()
        report = self.record(path)
        [bad] = [
            result
            for result in report["cases"]
            if result["check"] == "skill.description_present" and result["skill"] == "beta"
        ]
        self.assertEqual(bad["status"], "failed")
        self.assertEqual(bad["file"], "beta/SKILL.md")
        self.assertIn("`description` is missing", bad["message"])
        # And the checks that passed are still named, for beta as well as for
        # the skill that had nothing wrong with it.
        self.assertEqual(self.status_of(report, "skill.name_present", "beta"), ["passed"])
        self.assertEqual(
            self.status_of(report, "skill.description_present", "alpha"), ["passed"]
        )

    def test_a_broken_reference_records_the_line_it_was_written_on(self) -> None:
        # References have always carried file and line; the old string return
        # formatted them into a sentence and threw the parts away.
        (self.repo.root / "alpha" / "guide.md").write_text(
            "# Guide\n\nSee [the missing one](./nowhere.md).\n", encoding="utf-8"
        )
        self.assertEqual(self.run_structural()[0], 1)
        report = self.record(self.reports()[0])
        [bad] = [
            result
            for result in report["cases"]
            if result["check"] == "reference.internal_target"
            and result["status"] == "failed"
        ]
        self.assertEqual(bad["skill"], "alpha")
        self.assertEqual(bad["file"], "alpha/guide.md")
        self.assertEqual(bad["line"], 3)

    # -- Scenario 3 ------------------------------------------------------
    @unittest.skipIf(
        os.name == "nt" or (hasattr(os, "geteuid") and os.geteuid() == 0),
        "file modes do not stop this process reading the file",
    )
    def test_a_check_that_could_not_be_completed_is_never_recorded_as_passing(self) -> None:
        path = self.repo.root / "beta" / "SKILL.md"
        path.chmod(0)
        self.addCleanup(path.chmod, 0o600)

        self.assertEqual(self.run_structural()[0], 1)
        report = self.record(self.reports()[0])

        # The read itself is the finding, and it still fails the run.
        self.assertEqual(self.status_of(report, "skill.file_readable", "beta"), ["failed"])
        # Everything the file was going to answer is unanswered -- not passed,
        # which is what the old early return made it look like.
        for check in structure.FORMAT_CHECKS:
            if check == "skill.file_readable":
                continue
            self.assertEqual(
                self.status_of(report, check, "beta"), ["incomplete"], check
            )
        # Including the references in it: prose nobody could read is not prose
        # with no broken links in it.
        self.assertEqual(
            self.status_of(report, "reference.internal_target", "beta"), ["incomplete"]
        )
        # The neighbour is unaffected.
        self.assertEqual(self.status_of(report, "skill.name_present", "alpha"), ["passed"])

    def test_a_skill_with_no_dataset_does_not_record_a_coverage_pass(self) -> None:
        # Nothing to count, so the bar was not measured. Recording it as met
        # is the same lie in the dataset checker.
        self.repo.skill("gamma")
        (self.repo.root / "gamma" / "evals" / "evals.json").unlink(missing_ok=True)
        self.assertEqual(self.run_structural()[0], 1)
        report = self.record(self.reports()[0])
        self.assertEqual(self.status_of(report, "dataset.present", "gamma"), ["failed"])
        for check in ("dataset.tier0_positive", "dataset.tier0_negative"):
            self.assertEqual(self.status_of(report, check, "gamma"), ["incomplete"], check)

    # -- Scenario 4 ------------------------------------------------------
    def test_a_check_nobody_asked_for_is_told_apart_from_one_that_found_nothing(self) -> None:
        (self.repo.root / "alpha" / "links.md").write_text(
            "See <https://example.invalid/page>.\n", encoding="utf-8"
        )
        self.assertEqual(self.run_structural()[0], 0)
        report = self.record(self.reports()[0])
        [external] = [
            result
            for result in report["cases"]
            if result["check"] == "reference.external_url"
        ]
        self.assertEqual(external["status"], "incomplete")
        self.assertIn("not requested", external["message"])
        self.assertIn("--external", external["message"])

    def test_a_policy_this_repo_never_set_is_not_recorded_as_met(self) -> None:
        # `skill_files` and `skill_sections` are a repo's own policy, and this
        # repo has none. One repo-wide record each, rather than a pass under
        # every skill for a bar nobody set.
        self.assertEqual(self.run_structural()[0], 0)
        report = self.record(self.reports()[0])
        for check in (*structure.FILE_CHECKS, *structure.SECTION_CHECKS):
            self.assertEqual(self.status_of(report, check, None), ["incomplete"], check)
            self.assertEqual(
                [r for r in report["cases"] if r["check"] == check and r["skill"]], []
            )

    def test_a_policy_this_repo_did_set_is_checked_per_skill(self) -> None:
        self.repo.reactivate(skill_files="card.md", skill_sections="Owner")
        (self.repo.root / "alpha" / "card.md").write_text(
            "## Owner\n\nthe alpha team\n", encoding="utf-8"
        )
        self.assertEqual(self.run_structural()[0], 1)
        report = self.record(self.reports()[0])
        self.assertEqual(
            self.status_of(report, "skill.required_file_present", "alpha"), ["passed"]
        )
        self.assertEqual(
            self.status_of(report, "skill.required_file_present", "beta"), ["failed"]
        )
        # beta has no card, so its sections were never looked for.
        self.assertEqual(
            self.status_of(report, "skill.required_section_present", "beta"), ["incomplete"]
        )

    # -- Scenario 5 ------------------------------------------------------
    def test_the_person_running_it_sees_no_less_than_before(self) -> None:
        (self.repo.root / "beta" / "SKILL.md").write_text(
            "---\nname: beta\n---\n\nbody\n", encoding="utf-8"
        )
        code, stdout, stderr = self.run_structural()
        # The same words, on the same stream, with the same exit code.
        self.assertEqual(code, 1)
        self.assertIn("Structural checks failed:", stderr)
        self.assertIn("`description` is missing", stderr)
        # And the record is pointed at, so the reader can find it.
        self.assertIn("JSON report:", stdout)

    def test_the_gate_still_tells_a_reader_only_what_went_wrong(self) -> None:
        # `_structural_or_exit` is a turnstile. What it writes down changed;
        # what it says has not. Passing records must not reach its stderr.
        (self.repo.root / "beta" / "SKILL.md").write_text(
            "---\nname: beta\n---\n\nbody\n", encoding="utf-8"
        )
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr), contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(SystemExit):
                cli._structural_or_exit(command="behavioral")
        written = stderr.getvalue()
        self.assertIn("`description` is missing", written)
        # Asserted on the records themselves, not on the word "passed": no
        # passing message contains it, so a substring check here would hold
        # against a gate that dumped every record it had.
        reported = [line for line in written.splitlines() if line.startswith("  - ")]
        passing = {
            checks.passed_message(check.id, skill)
            for check in checks.CHECKS
            for skill in ("alpha", "beta", None)
        }
        self.assertTrue(reported, "the gate reported nothing")
        for line in reported:
            self.assertNotIn(line.removeprefix("  - "), passing, line)
        self.assertEqual(len(reported), len(structure.errors()) + 0)

    def test_the_gate_records_what_it_checked_before_it_stops_the_run(self) -> None:
        # A run stopped at the turnstile used to leave prose on stderr and
        # nothing else -- the same condition this whole record exists to end.
        (self.repo.root / "beta" / "SKILL.md").write_text(
            "---\nname: beta\n---\n\nbody\n", encoding="utf-8"
        )
        with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(
            io.StringIO()
        ):
            with self.assertRaises(SystemExit):
                cli._structural_or_exit(["beta"], command="behavioral")

        [path] = self.gate_reports()
        report = self.record(path)
        self.assertEqual(
            self.status_of(report, "skill.description_present", "beta"), ["failed"]
        )
        # Scoped, and saying so. The gate reads only the skills the run is
        # about to install, so alpha is absent rather than passing.
        self.assertTrue(report["meta"]["scoped"])
        self.assertTrue(report["meta"]["gate"])
        self.assertEqual(report["meta"]["command"], "behavioral")
        self.assertEqual(report["meta"]["skills"], ["beta"])
        self.assertEqual([r for r in report["cases"] if r["skill"] == "alpha"], [])

    def test_a_gate_that_passed_records_that_too(self) -> None:
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(cli._structural_or_exit(["alpha"], command="routing"), [])
        [path] = self.gate_reports()
        report = self.record(path)
        self.assertEqual(report["totals"]["failed"], 0)
        self.assertEqual(
            self.status_of(report, "skill.description_present", "alpha"), ["passed"]
        )

    def test_a_scoped_gate_report_is_not_mistaken_for_a_repo_wide_one(self) -> None:
        # The names have to keep them apart under a plain glob. A consumer
        # comparing repo-wide runs that picked up a two-skill gate report
        # would read every skill outside the room as having lost its checks.
        with contextlib.redirect_stdout(io.StringIO()):
            cli._structural_or_exit(["alpha"], command="routing")
        self.assertEqual(self.reports(), [])
        self.assertEqual(len(self.gate_reports()), 1)

        self.run_structural()
        self.assertEqual(len(self.reports()), 1)
        self.assertEqual(len(self.gate_reports()), 1)

    def test_a_scoped_gate_makes_no_claim_about_the_whole_repo(self) -> None:
        # Ids are pooled across every skill, so "no case id is used twice in
        # the repo" is an assertion about the catalogue. A gate loads the
        # skills it is about to install and nothing else, so it cannot make
        # one -- and nothing can withdraw it either, because nothing tried.
        duplicated = tier0_dataset("beta")
        duplicated[EVALUATIONS_KEY][0]["id"] = "alpha-yes-0"
        (self.repo.root / "beta" / "evals" / "evals.json").write_text(
            json.dumps(duplicated), encoding="utf-8"
        )
        with contextlib.redirect_stdout(io.StringIO()):
            cli._structural_or_exit(["alpha"], command="routing")
        report = self.record(self.gate_reports()[0])
        self.assertEqual(
            [r for r in report["cases"] if r["check"] == "dataset.case_ids_unique"], []
        )

    def test_a_duplicate_inside_the_scope_still_stops_the_run(self) -> None:
        # The other half: scoping out the repo-wide claim must not scope out
        # the finding.
        duplicated = tier0_dataset("beta")
        duplicated[EVALUATIONS_KEY][0]["id"] = "alpha-yes-0"
        (self.repo.root / "beta" / "evals" / "evals.json").write_text(
            json.dumps(duplicated), encoding="utf-8"
        )
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr), contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(SystemExit):
                cli._structural_or_exit(["alpha", "beta"], command="routing")
        self.assertIn("duplicate case id `alpha-yes-0`", stderr.getvalue())

    @unittest.skipIf(
        os.name == "nt" or (hasattr(os, "geteuid") and os.geteuid() == 0),
        "file modes do not stop this process writing the directory",
    )
    def test_a_repo_it_cannot_write_to_still_gets_its_findings(self) -> None:
        # A read-only repo root is ordinary CI hardening. Before this record
        # existed these commands wrote nothing and so could not care; losing
        # every finding to a traceback about a directory would trade the
        # thing the run is for against the way it is kept.
        (self.repo.root / "beta" / "SKILL.md").write_text(
            "---\nname: beta\n---\n\nbody\n", encoding="utf-8"
        )
        self.repo.root.chmod(0o555)
        self.addCleanup(self.repo.root.chmod, 0o755)

        code, stdout, stderr = self.run_structural()
        self.assertEqual(code, 1)
        self.assertIn("`description` is missing", stderr)
        self.assertIn("could not write the JSON report", stderr)
        # And stdout stops pointing at it. A run that says both "JSON
        # report: <path>" and "could not write the JSON report" sends a
        # reader to a file that is not there, which is worse than saying
        # nothing: the record exists to be read.
        self.assertNotIn("JSON report:", stdout)

    @unittest.skipIf(
        os.name == "nt" or (hasattr(os, "geteuid") and os.geteuid() == 0),
        "file modes do not stop this process writing the directory",
    )
    def test_a_gate_on_a_repo_it_cannot_write_to_still_stops_the_run(self) -> None:
        (self.repo.root / "beta" / "SKILL.md").write_text(
            "---\nname: beta\n---\n\nbody\n", encoding="utf-8"
        )
        self.repo.root.chmod(0o555)
        self.addCleanup(self.repo.root.chmod, 0o755)

        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr), contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(SystemExit) as caught:
                cli._structural_or_exit(["beta"], command="behavioral")
        self.assertEqual(caught.exception.code, 1)
        self.assertIn("`description` is missing", stderr.getvalue())

    @unittest.skipIf(
        os.name == "nt" or (hasattr(os, "geteuid") and os.geteuid() == 0),
        "file modes do not stop this process writing the directory",
    )
    def test_a_gate_whose_step_summary_will_not_open_still_stops_the_run(self) -> None:
        # The gate's JSON write was guarded and the step-summary append three
        # lines below it was not, so a `$GITHUB_STEP_SUMMARY` that would not
        # open took every finding and the exit code with it -- on the one
        # command whose entire purpose is to report them.
        (self.repo.root / "beta" / "SKILL.md").write_text(
            "---\nname: beta\n---\n\nbody\n", encoding="utf-8"
        )
        shut = self.repo.root / "shut"
        shut.mkdir()
        shut.chmod(0o500)
        self.addCleanup(shut.chmod, 0o755)

        stderr = io.StringIO()
        with mock.patch.dict(
            os.environ, {"GITHUB_STEP_SUMMARY": str(shut / "summary.md")}
        ):
            with contextlib.redirect_stderr(stderr), contextlib.redirect_stdout(
                io.StringIO()
            ):
                with self.assertRaises(SystemExit) as caught:
                    cli._structural_or_exit(["beta"], command="behavioral")
        self.assertEqual(caught.exception.code, 1)
        self.assertIn("`description` is missing", stderr.getvalue())
        self.assertIn("could not write the step summary", stderr.getvalue())
        # And not the other artifact. The gate writes two files in two
        # places; one message covering both would send a reader after a
        # JSON report that is sitting on disk.
        self.assertNotIn("could not write the JSON report", stderr.getvalue())

    @unittest.skipIf(
        os.name == "nt" or (hasattr(os, "geteuid") and os.geteuid() == 0),
        "file modes do not stop this process writing the directory",
    )
    def test_a_lost_step_summary_is_not_reported_as_a_lost_json_report(self) -> None:
        # Two artifacts in two places. One message covering both named
        # whichever was mentioned first, so a step summary that would not
        # open was reported as a JSON report that would not open -- on a run
        # with the JSON on disk and stdout saying so two lines above.
        shut = self.repo.root / "shut"
        shut.mkdir()
        shut.chmod(0o500)
        self.addCleanup(shut.chmod, 0o755)
        output = self.repo.root / "report.json"

        code, stdout, stderr = self.run_structural(
            "--output", str(output), "--summary", str(shut / "sum.md")
        )
        self.assertEqual(code, 0)
        self.assertTrue(output.is_file())
        self.assertIn(f"[evals] JSON report: {output}", stdout)
        self.assertIn("could not write the step summary", stderr)
        self.assertNotIn("could not write the JSON report", stderr)

    def test_a_repo_with_skills_records_that_it_found_them(self) -> None:
        # The passing side of `repo.skills_found`, which nothing asserted:
        # flipping it to `incomplete` left the whole suite green.
        code, report = self.report_dict()
        self.assertEqual(code, 0)
        self.assertEqual(self.status_of(report, "repo.skills_found", None), ["passed"])

    def test_the_two_coverage_shortfalls_keep_their_own_names(self) -> None:
        # Too few triggering cases and too few non-triggering ones are two
        # checks. Swapping the ids between them left the suite green, because
        # the only id-level assertion loops over both expecting the same
        # status.
        thin = {EVALUATIONS_KEY: tier0_dataset("alpha")[EVALUATIONS_KEY][:1]}
        (self.repo.root / "alpha" / "evals" / "evals.json").write_text(
            json.dumps(thin), encoding="utf-8"
        )
        code, report = self.report_dict()
        self.assertEqual(code, 1)
        [positive] = [
            r
            for r in report["cases"]
            if r["check"] == "dataset.tier0_positive" and r["skill"] == "alpha"
        ]
        [negative] = [
            r
            for r in report["cases"]
            if r["check"] == "dataset.tier0_negative" and r["skill"] == "alpha"
        ]
        self.assertIn(f"`{TRIGGER_KEY}: true`", positive["message"])
        self.assertIn(f"`{TRIGGER_KEY}: false`", negative["message"])

    def test_an_unrequested_check_says_which_setting_would_ask_for_it(self) -> None:
        # A reader who sees "not requested" has to be able to act on it.
        # Neither sentence was asserted anywhere, so they could be swapped.
        code, report = self.report_dict()
        self.assertEqual(code, 0)
        [files] = [
            r
            for r in report["cases"]
            if r["check"] == "skill.required_file_present" and r["skill"] is None
        ]
        [sections] = [
            r
            for r in report["cases"]
            if r["check"] == "skill.required_section_present" and r["skill"] is None
        ]
        self.assertIn("skill_files", files["message"])
        self.assertIn("skill_sections", sections["message"])
        self.assertNotIn("skill_sections", files["message"])

    def test_the_totals_say_how_much_of_the_registry_this_run_covered(self) -> None:
        # A repo-wide run over a plain repo records all 29, which is why this
        # is asserted on a gate: there `repo.skills_found` and
        # `dataset.case_ids_unique` are rightly absent, so the two numbers
        # differ and swapping them is visible. On the repo-wide fixture they
        # are equal and the swap is a no-op -- a fixture that cannot reach
        # the condition it claims to pin.
        with contextlib.redirect_stdout(io.StringIO()):
            cli._structural_or_exit(["alpha"], command="routing")
        report = self.record(self.gate_reports()[0])
        recorded = {r["check"] for r in report["cases"]}
        self.assertLess(len(recorded), len(checks.CHECKS))
        self.assertEqual(report["totals"]["checks_recorded"], len(recorded))
        self.assertEqual(report["totals"]["checks_known"], len(checks.CHECKS))

    def test_one_pair_asked_for_twice_is_recorded_once(self) -> None:
        # `fill` marks each pair as covered as it goes. Without that, an
        # `expected` list carrying a pair twice would produce two passing
        # records for one check, and every count derived from them doubles.
        filled = checks.fill(
            [], [("skill.name_present", "alpha"), ("skill.name_present", "alpha")]
        )
        self.assertEqual(len(filled), 1)

    # -- Scenario 6 ------------------------------------------------------
    def test_two_runs_can_be_told_apart(self) -> None:
        path = self.repo.root / "beta" / "SKILL.md"
        original = path.read_text(encoding="utf-8")
        path.write_text("---\nname: beta\n---\n\nbody\n", encoding="utf-8")

        before = self.repo.root / "before.json"
        after = self.repo.root / "after.json"
        self.assertEqual(self.run_structural("--output", str(before))[0], 1)
        path.write_text(original, encoding="utf-8")
        self.assertEqual(self.run_structural("--output", str(after))[0], 0)

        earlier, later = self.record(before), self.record(after)
        self.assertEqual(
            self.status_of(earlier, "skill.description_present", "beta"), ["failed"]
        )
        self.assertEqual(
            self.status_of(later, "skill.description_present", "beta"), ["passed"]
        )
        # Compared on (check, skill), which is what the ids are for.
        changed = {
            (r["check"], r["skill"])
            for r in later["cases"]
            if self.status_of(earlier, r["check"], r["skill"]) != [r["status"]]
        }
        self.assertEqual(
            changed,
            {("skill.description_present", "beta"), ("skill.description_length", "beta")},
        )


class TestNoCheckIsRecordedAsPassingWithoutHavingRun(unittest.TestCase):
    """The one lie a record can tell, hunted in every place it can be told.

    `incomplete` only earns its place if every code path that skips a check
    reaches for it. A path that skips quietly leaves `checks.fill` to write
    the gap down as a pass, and a fabricated pass is worse than the silence
    this whole artifact replaced: silence was obviously nothing, where a pass
    is a claim a reader will act on.

    Each test here is a path that used to skip quietly. They are grouped
    because they are one bug, not six.
    """

    def setUp(self) -> None:
        self.repo = Repo(self)
        self.repo.skill("alpha", dataset=tier0_dataset("alpha"))
        self.repo.activate()

    def run_structural(self, *argv) -> tuple[int, str, str]:
        args = cli.build_parser().parse_args(["structural", *argv])
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = cli.cmd_structural(args)
        return code, out.getvalue(), err.getvalue()

    def report(self, *argv) -> tuple[int, dict]:
        output = self.repo.root / "report.json"
        code, _, _ = self.run_structural("--output", str(output), *argv)
        return code, json.loads(output.read_text(encoding="utf-8"))

    def status_of(self, report: dict, check: str, skill: str | None) -> list[str]:
        return [
            result["status"]
            for result in report["cases"]
            if result["check"] == check and result["skill"] == skill
        ]

    # -- the dataset that never parsed ----------------------------------
    def test_a_dataset_that_is_not_json_has_no_schema_to_match(self) -> None:
        # The parser gave up before there was a document, so nothing in the
        # file matched or failed to match the schema. Reporting the schema as
        # met beside "invalid JSON" in the same report is the clearest form
        # of the lie: two records about one file that cannot both be true.
        (self.repo.root / "alpha" / "evals" / "evals.json").write_text(
            "{ this is not json", encoding="utf-8"
        )
        code, report = self.report()
        self.assertEqual(code, 1)
        self.assertEqual(self.status_of(report, "dataset.json_valid", "alpha"), ["failed"])
        self.assertEqual(self.status_of(report, "dataset.schema", "alpha"), ["incomplete"])
        self.assertEqual(
            self.status_of(report, "dataset.workspace_exists", "alpha"), ["incomplete"]
        )

    def test_a_case_the_schema_dropped_took_its_workspace_with_it(self) -> None:
        # `_parse_case` discards an entry it cannot read, and the discarded
        # entry's `workspace` is never looked at. A repo whose only bad
        # workspace sat in a malformed entry used to be told its workspaces
        # were fine -- a real defect, reported clean.
        (self.repo.root / "alpha" / "evals" / "evals.json").write_text(
            json.dumps(
                {
                    EVALUATIONS_KEY: [
                        {"prompt": "no id and no trigger", "workspace": "evals/missing"}
                    ]
                }
            ),
            encoding="utf-8",
        )
        code, report = self.report()
        self.assertEqual(code, 1)
        self.assertEqual(self.status_of(report, "dataset.schema", "alpha"), ["failed"])
        self.assertEqual(
            self.status_of(report, "dataset.workspace_exists", "alpha"), ["incomplete"]
        )

    def test_a_dataset_that_parsed_still_records_both_as_passed(self) -> None:
        # The other half of the same rule: a file that read cleanly has to
        # keep saying so, or the fix above has simply moved the lie.
        code, report = self.report()
        self.assertEqual(code, 0)
        for check in ("dataset.json_valid", "dataset.schema", "dataset.workspace_exists"):
            self.assertEqual(self.status_of(report, check, "alpha"), ["passed"], check)

    # -- the required file that has no sections to look for -------------
    def test_a_required_file_that_is_not_markdown_has_no_sections_to_check(self) -> None:
        # Sections are `##` markdown headings. A `.txt` card declares none,
        # so the check could not be made -- which is not the same as a card
        # that has every heading the repo asks for.
        self.repo.reactivate(skill_files="policy.txt", skill_sections="Owner")
        (self.repo.root / "alpha" / "policy.txt").write_text(
            "owner: nobody\n", encoding="utf-8"
        )
        code, report = self.report()
        self.assertEqual(code, 0)
        self.assertEqual(
            self.status_of(report, "skill.required_file_present", "alpha"), ["passed"]
        )
        # Including readability: nothing opens a file it will not look for
        # sections in, so that check was not made either.
        for check in ("skill.required_file_readable", *structure.SECTION_CHECKS):
            self.assertEqual(
                self.status_of(report, check, "alpha"), ["incomplete"], check
            )
            self.assertIn(
                "not markdown",
                [
                    r["message"]
                    for r in report["cases"]
                    if r["check"] == check and r["skill"] == "alpha"
                ][0],
            )

    def test_a_required_markdown_card_is_still_read_for_its_sections(self) -> None:
        self.repo.reactivate(skill_files="card.md", skill_sections="Owner")
        (self.repo.root / "alpha" / "card.md").write_text(
            "## Owner\n\nthe alpha team\n", encoding="utf-8"
        )
        code, report = self.report()
        self.assertEqual(code, 0)
        for check in structure.SECTION_CHECKS:
            self.assertEqual(self.status_of(report, check, "alpha"), ["passed"], check)

    def test_a_required_file_nobody_opens_is_not_recorded_as_readable(self) -> None:
        # Looking for `##` sections is the only reason this harness opens a
        # required file. A repo that names files and no sections never opens
        # one, so the readability check is not made -- and `fill` was writing
        # it down as a pass for every skill.
        self.repo.reactivate(skill_files="card.md")
        (self.repo.root / "alpha" / "card.md").write_text("anything\n", encoding="utf-8")
        code, report = self.report()
        self.assertEqual(code, 0)
        self.assertEqual(
            self.status_of(report, "skill.required_file_present", "alpha"), ["passed"]
        )
        # Not a pass under the skill; one record, repo-wide, saying nobody asked.
        self.assertEqual(
            self.status_of(report, "skill.required_file_readable", "alpha"), []
        )
        self.assertEqual(
            self.status_of(report, "skill.required_file_readable", None), ["incomplete"]
        )

    @unittest.skipIf(
        os.name == "nt" or (hasattr(os, "geteuid") and os.geteuid() == 0),
        "file modes do not stop this process reading the file",
    )
    def test_a_required_markdown_card_that_will_not_open_is_a_failure(self) -> None:
        # The one case this harness does open a required file, which is the
        # only case it can answer the readability check in.
        self.repo.reactivate(skill_files="card.md", skill_sections="Owner")
        card = self.repo.root / "alpha" / "card.md"
        card.write_text("## Owner\n\nthe alpha team\n", encoding="utf-8")
        card.chmod(0)
        self.addCleanup(card.chmod, 0o600)
        code, report = self.report()
        self.assertEqual(code, 1)
        self.assertEqual(
            self.status_of(report, "skill.required_file_readable", "alpha"), ["failed"]
        )
        for check in structure.SECTION_CHECKS:
            self.assertEqual(
                self.status_of(report, check, "alpha"), ["incomplete"], check
            )

    # -- the anchor whose target would not open -------------------------
    def test_an_anchor_into_a_file_that_would_not_open_is_not_a_resolved_anchor(self) -> None:
        # The target exists, so the link is not broken; but which headings it
        # declares is unknown. `collect`'s unreadable list cannot cover this
        # -- it sees the files this run read as sources, and a link can point
        # at a file outside the scanned scope entirely.
        (self.repo.root / "notes.md").write_bytes(b"# Title\n\xff\xfe not utf8\n")
        (self.repo.root / "alpha" / "SKILL.md").write_text(
            "---\nname: alpha\ndescription: Does alpha things.\n---\n\n"
            "See [notes](../notes.md#somewhere).\n",
            encoding="utf-8",
        )
        code, report = self.report()
        self.assertEqual(code, 0)
        self.assertEqual(
            self.status_of(report, "reference.internal_target", "alpha"), ["passed"]
        )
        self.assertEqual(
            self.status_of(report, "reference.internal_anchor", "alpha"), ["incomplete"]
        )

    def test_an_anchor_into_a_file_that_is_not_there_is_not_a_resolved_anchor(self) -> None:
        # The broken link is the finding, but the heading question went with
        # it: there is no file to look in. Recording only the link left
        # `fill` to write the anchor down as resolved, so a repo whose one
        # anchor is this one reported that every anchor resolved.
        (self.repo.root / "alpha" / "SKILL.md").write_text(
            "---\nname: alpha\ndescription: Does alpha things.\n---\n\n"
            "See [the guide](missing.md#nope).\n",
            encoding="utf-8",
        )
        code, report = self.report()
        self.assertEqual(code, 1)
        self.assertEqual(
            self.status_of(report, "reference.internal_target", "alpha"), ["failed"]
        )
        self.assertEqual(
            self.status_of(report, "reference.internal_anchor", "alpha"), ["incomplete"]
        )

    def test_a_broken_link_with_no_anchor_leaves_the_anchor_check_alone(self) -> None:
        # Only the links that named a heading withdraw the heading check.
        (self.repo.root / "alpha" / "SKILL.md").write_text(
            "---\nname: alpha\ndescription: Does alpha things.\n---\n\n"
            "See [the guide](missing.md).\n",
            encoding="utf-8",
        )
        code, report = self.report()
        self.assertEqual(code, 1)
        self.assertEqual(
            self.status_of(report, "reference.internal_target", "alpha"), ["failed"]
        )
        self.assertEqual(
            self.status_of(report, "reference.internal_anchor", "alpha"), ["passed"]
        )

    def test_an_anchor_that_resolves_is_still_recorded_as_passing(self) -> None:
        (self.repo.root / "notes.md").write_text("# Somewhere\n", encoding="utf-8")
        (self.repo.root / "alpha" / "SKILL.md").write_text(
            "---\nname: alpha\ndescription: Does alpha things.\n---\n\n"
            "See [notes](../notes.md#somewhere).\n",
            encoding="utf-8",
        )
        code, report = self.report()
        self.assertEqual(code, 0)
        self.assertEqual(
            self.status_of(report, "reference.internal_anchor", "alpha"), ["passed"]
        )

    # -- the external sweep that made no request ------------------------
    def test_every_url_excluded_is_not_every_url_answered(self) -> None:
        # `--external` was asked for and no request was made, because the one
        # URL in the repo matches an exclusion. A pass here would claim every
        # URL answered on the strength of having asked none of them.
        self.repo.reactivate(excluded_urls="xyzzy")
        (self.repo.root / "alpha" / "links.md").write_text(
            "See <https://xyzzy.invalid/page>.\n", encoding="utf-8"
        )

        def refuse(url: str) -> str:
            raise AssertionError(f"fetched {url}, which --exclude-url excluded")

        with mock.patch.object(references, "_probe", refuse):
            code, report = self.report("--external")
        self.assertEqual(code, 0)
        [external] = [
            r for r in report["cases"] if r["check"] == "reference.external_url"
        ]
        self.assertEqual(external["status"], "incomplete")
        self.assertIn("excluded", external["message"])
        self.assertEqual(report["meta"]["external_urls"], 1)

    def test_a_repo_that_already_failed_offline_is_not_swept_for_link_rot(self) -> None:
        # On `origin/main` the gate raised before the network sweep, so a
        # repo that had already failed never paid for one. The record keeps
        # that: the run is going to exit 1 on what is above, and the operator
        # gets a link-rot report they cannot act on yet, after the wait.
        (self.repo.root / "alpha" / "SKILL.md").write_text(
            "---\nname: alpha\n---\n\nSee [gone](./nowhere.md) "
            "and <https://example.invalid/page>.\n",
            encoding="utf-8",
        )

        def refuse(url: str) -> str:
            raise AssertionError(f"fetched {url} after the offline checks failed")

        with mock.patch.object(references, "_probe", refuse):
            code, report = self.report("--external")
        self.assertEqual(code, 1)
        [external] = [
            r for r in report["cases"] if r["check"] == "reference.external_url"
        ]
        self.assertEqual(external["status"], "incomplete")
        self.assertIn("not fetched", external["message"])

    # -- the checks an earlier failure did not actually prevent ---------
    def test_frontmatter_that_will_not_parse_was_nonetheless_found(self) -> None:
        # The inverse of the same bug. The YAML parser was reached, which is
        # only possible once the `---` block has been found, so
        # `frontmatter_present` passed. Recording it as unanswered is a check
        # that ran, reported as one that did not.
        (self.repo.root / "alpha" / "SKILL.md").write_text(
            "---\nname: [alpha\ndescription: broken\n---\n\nbody\n", encoding="utf-8"
        )
        code, report = self.report()
        self.assertEqual(code, 1)
        self.assertEqual(
            self.status_of(report, "skill.frontmatter_present", "alpha"), ["passed"]
        )
        self.assertEqual(
            self.status_of(report, "skill.frontmatter_valid", "alpha"), ["failed"]
        )
        # What the frontmatter was going to answer is still unanswered.
        self.assertEqual(
            self.status_of(report, "skill.frontmatter_mapping", "alpha"), ["incomplete"]
        )
        self.assertEqual(
            self.status_of(report, "skill.name_present", "alpha"), ["incomplete"]
        )

    def test_frontmatter_that_is_not_a_mapping_was_found_and_parsed(self) -> None:
        (self.repo.root / "alpha" / "SKILL.md").write_text(
            "---\n- just\n- a list\n---\n\nbody\n", encoding="utf-8"
        )
        code, report = self.report()
        self.assertEqual(code, 1)
        for check in ("skill.frontmatter_present", "skill.frontmatter_valid"):
            self.assertEqual(self.status_of(report, check, "alpha"), ["passed"], check)
        self.assertEqual(
            self.status_of(report, "skill.frontmatter_mapping", "alpha"), ["failed"]
        )

    def test_a_missing_frontmatter_block_leaves_the_whole_chain_unanswered(self) -> None:
        # No `---` at all, so nothing further in the chain was reached.
        (self.repo.root / "alpha" / "SKILL.md").write_text("just a body\n", encoding="utf-8")
        code, report = self.report()
        self.assertEqual(code, 1)
        self.assertEqual(
            self.status_of(report, "skill.frontmatter_present", "alpha"), ["failed"]
        )
        for check in ("skill.frontmatter_valid", "skill.frontmatter_mapping"):
            self.assertEqual(
                self.status_of(report, check, "alpha"), ["incomplete"], check
            )

    # -- the two emission sites nothing else exercises ------------------
    def test_a_skill_with_no_name_leaves_the_four_name_checks_unanswered(self) -> None:
        # There is nothing there to be the wrong length or the wrong shape.
        # Only this test stands between that and four fabricated passes.
        (self.repo.root / "alpha" / "SKILL.md").write_text(
            "---\ndescription: Does alpha things.\n---\n\nbody\n", encoding="utf-8"
        )
        code, report = self.report()
        self.assertEqual(code, 1)
        self.assertEqual(
            self.status_of(report, "skill.name_present", "alpha"), ["failed"]
        )
        for check in (
            "skill.name_length",
            "skill.name_pattern",
            "skill.name_not_reserved",
            "skill.name_matches_folder",
        ):
            self.assertEqual(
                self.status_of(report, check, "alpha"), ["incomplete"], check
            )

    def test_a_machine_plan_that_would_not_read_leaves_its_prerequisites_unknown(self) -> None:
        # A prerequisite list is read out of the plan, so a plan that will not
        # parse leaves nothing to check the prerequisites against.
        (self.repo.root / "alpha" / "evals" / "machine.yml").write_text(
            "runs-on: [unclosed\n", encoding="utf-8"
        )
        code, report = self.report()
        self.assertEqual(code, 1)
        self.assertEqual(
            self.status_of(report, "dataset.machine_plan", "alpha"), ["failed"]
        )
        self.assertEqual(
            self.status_of(report, "dataset.machine_prerequisites", "alpha"),
            ["incomplete"],
        )


class TestTheSummaryRefusesWhatItCannotCompare(unittest.TestCase):
    """`checks.summarize` and `render_markdown`, graded directly.

    This repo already carries a test class for behavioral's `render_markdown`,
    written because an unexercised renderer broke in production after paid
    grading. Structural's is reached on every run, including the gate's, and
    the two guards in `summarize` are the only thing standing between a typo
    in a check id and a report that cannot be compared against the run before
    it -- which is the entire reason the ids exist.
    """

    def test_an_id_the_registry_does_not_name_fails_the_run(self) -> None:
        with self.assertRaises(ValueError) as caught:
            checks.summarize(
                [checks.CheckResult("skill.invented", "alpha", checks.PASSED, "hm")], {}
            )
        self.assertIn("skill.invented", str(caught.exception))

    def test_a_status_outside_the_three_fails_the_run(self) -> None:
        with self.assertRaises(ValueError) as caught:
            checks.summarize(
                [checks.CheckResult("skill.name_present", "alpha", "skipped", "hm")], {}
            )
        self.assertIn("skipped", str(caught.exception))

    def test_records_are_ordered_so_two_runs_diff_cleanly(self) -> None:
        # Registry order, then skill, then file, then line. Without it the
        # order is whichever checker happened to run first, and two reports
        # of the same repo diff on every line.
        jumbled = [
            checks.CheckResult("reference.external_url", None, checks.PASSED, ""),
            checks.CheckResult("skill.name_present", "zeta", checks.PASSED, ""),
            checks.CheckResult("skill.name_present", "alpha", checks.PASSED, ""),
            checks.CheckResult("skill.file_readable", "zeta", checks.PASSED, ""),
        ]
        summary = checks.summarize(jumbled, {})
        self.assertEqual(
            [(r["check"], r["skill"]) for r in summary["cases"]],
            [
                ("skill.file_readable", "zeta"),
                ("skill.name_present", "alpha"),
                ("skill.name_present", "zeta"),
                ("reference.external_url", None),
            ],
        )

    def test_the_markdown_names_the_checks_that_could_not_be_made(self) -> None:
        # A reader scanning the step summary has to see an unanswered check
        # as plainly as a failed one; counting it in a total and listing only
        # the failures is how it gets mistaken for a pass.
        summary = checks.summarize(
            [
                checks.CheckResult(
                    "skill.name_present", "alpha", checks.FAILED, "alpha: no name.",
                    file="alpha/SKILL.md", line=2,
                ),
                checks.CheckResult(
                    "skill.name_length", "alpha", checks.INCOMPLETE,
                    "alpha: not checked -- there is no `name` to check.",
                ),
                checks.CheckResult("skill.file_readable", "alpha", checks.PASSED, "ok."),
            ],
            {"root": "/tmp/repo", "skill_globs": ["skills/*"]},
        )
        rendered = checks.render_markdown(summary)
        self.assertIn("## Skill structural", rendered)
        self.assertIn("**FAILED -- 1/3 checks passed**", rendered)
        self.assertIn("### Failed", rendered)
        self.assertIn("`alpha/SKILL.md:2`", rendered)
        self.assertIn("### Not completed", rendered)
        self.assertIn("skill.name_length", rendered.split("### Not completed")[1])
        self.assertIn("### Every check", rendered)

    def test_a_pipe_in_any_column_does_not_break_the_table(self) -> None:
        # Not only the message. A path or a skill folder may legally hold a
        # `|`, and one unescaped pipe adds a column to that row alone --
        # GFM truncates the row to the header's width and the message is
        # what falls off the end, which is the column a reader needed.
        summary = checks.summarize(
            [
                checks.CheckResult(
                    "skill.name_present",
                    "we|ird",
                    checks.FAILED,
                    "no name.",
                    file="we|ird/SKILL.md",
                    line=3,
                )
            ],
            {},
        )
        self.assertRows(summary, "skill.name_present")

    def test_a_pipe_survives_the_not_completed_table_too(self) -> None:
        # `render_markdown` builds three tables and the first fixture for
        # this only ever produced one of them: with a single FAILED record
        # the "Not completed" table is never emitted, so its own columns
        # went unescaped and unnoticed. An `_unanswerable` record carries
        # the skill name into exactly that column.
        summary = checks.summarize(
            [
                checks.CheckResult(
                    "skill.name_length",
                    "we|ird",
                    checks.INCOMPLETE,
                    "we|ird/SKILL.md: not checked -- there is no `name` to check.",
                    file="we|ird/SKILL.md",
                )
            ],
            {},
        )
        self.assertIn("### Not completed", checks.render_markdown(summary))
        self.assertRows(summary, "skill.name_length")

    def assertRows(self, summary: dict, check_id: str) -> None:
        """Every row mentioning `check_id` has its header's column count."""
        rendered = checks.render_markdown(summary)
        lines = rendered.splitlines()
        headers = [i for i, l in enumerate(lines) if l.startswith("| Check |")]
        self.assertTrue(headers, rendered)

        def columns(line: str) -> int:
            return line.replace("\\|", "").count("|")

        # Every table that mentions the check keeps its header's width --
        # that is the invariant a stray pipe breaks. Only the detail
        # tables carry the skill and the path, so the escaping itself is
        # asserted over the rows that have something to escape, and at
        # least one such row must exist or the fixture reached nothing.
        checked = escaped = 0
        for start in headers:
            width = columns(lines[start])
            for line in lines[start + 2 :]:
                if not line.startswith("|"):
                    break
                if check_id in line:
                    self.assertEqual(columns(line), width, line)
                    checked += 1
                    if "ird" in line:
                        self.assertIn("we\\|ird", line)
                        self.assertNotIn("| we|ird", line)
                        escaped += 1
        self.assertTrue(checked, f"no row for {check_id} in:\n{rendered}")
        self.assertTrue(escaped, f"no detail row for {check_id} in:\n{rendered}")

    def test_a_pipe_in_a_message_does_not_break_the_table(self) -> None:
        summary = checks.summarize(
            [
                checks.CheckResult(
                    "skill.name_pattern", "alpha", checks.FAILED, "`a|b` is not\nallowed."
                )
            ],
            {},
        )
        row = [
            line
            for line in checks.render_markdown(summary).splitlines()
            if "skill.name_pattern" in line and "`a" in line
        ][0]
        self.assertIn("a\\|b", row)
        self.assertNotIn("\n", row)


class TestACheckOverAWholeCorpusIsWithdrawnWhenPartOfItIsMissing(unittest.TestCase):
    """The three dataset checks that are questions about everything at once.

    `dataset.schema`, `dataset.workspace_exists` and `dataset.case_ids_unique`
    cannot be answered from part of a corpus, and the parser is the only thing
    that knows whether part is what it got. Inferring it from the complaints
    beside the records was wrong in both directions at once: a complaint that
    drops no evaluation withdrew a check that had run, and a file that dropped
    every evaluation without naming one left a check recorded as passed.
    """

    def setUp(self) -> None:
        self.repo = Repo(self)
        self.repo.skill("alpha", dataset=tier0_dataset("alpha"))
        self.repo.skill("beta", dataset=tier0_dataset("beta"))
        self.repo.activate()

    def report(self, *argv) -> tuple[int, dict]:
        output = self.repo.root / "report.json"
        args = cli.build_parser().parse_args(["structural", "--output", str(output), *argv])
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(
            io.StringIO()
        ):
            code = cli.cmd_structural(args)
        return code, json.loads(output.read_text(encoding="utf-8"))

    def status_of(self, report: dict, check: str, skill: str | None) -> list[str]:
        return [
            r["status"] for r in report["cases"] if r["check"] == check and r["skill"] == skill
        ]

    def test_an_unread_dataset_withdraws_the_repo_wide_id_check(self) -> None:
        # Ids are pooled across every skill, so a corpus missing one file
        # cannot say an id in it is used once. The check is repo-wide, which
        # is what makes a neighbour's unparseable file able to withdraw it.
        (self.repo.root / "alpha" / "evals" / "evals.json").write_text(
            "{ this is not json", encoding="utf-8"
        )
        code, report = self.report()
        self.assertEqual(code, 1)
        self.assertEqual(
            self.status_of(report, "dataset.case_ids_unique", None), ["incomplete"]
        )

    def test_a_whole_corpus_that_was_read_still_answers_the_id_check(self) -> None:
        code, report = self.report()
        self.assertEqual(code, 0)
        self.assertEqual(self.status_of(report, "dataset.case_ids_unique", None), ["passed"])

    def test_a_complaint_that_drops_no_evaluation_withdraws_nothing(self) -> None:
        # A stray top-level key is a finding about the file and costs no
        # evaluation: every case is still read, every workspace still looked
        # at. Recording the workspace check as "not checked -- an evaluation
        # ... was dropped" is a check that ran, reported as one that did not,
        # under a sentence that is false twice over.
        folder = self.repo.root / "alpha"
        (folder / "evals" / "ws-ok").mkdir(parents=True, exist_ok=True)
        dataset = tier0_dataset("alpha")
        dataset["evaluations"][0]["workspace"] = "evals/ws-ok"
        dataset["note_typo_at_top_level"] = "oops"
        (folder / "evals" / "evals.json").write_text(json.dumps(dataset), encoding="utf-8")

        code, report = self.report()
        self.assertEqual(code, 1)
        self.assertEqual(self.status_of(report, "dataset.schema", "alpha"), ["failed"])
        self.assertEqual(
            self.status_of(report, "dataset.workspace_exists", "alpha"), ["passed"]
        )
        self.assertEqual(self.status_of(report, "dataset.case_ids_unique", None), ["passed"])

    def test_a_complaint_that_does_drop_one_withdraws_the_workspace_check(self) -> None:
        (self.repo.root / "alpha" / "evals" / "evals.json").write_text(
            json.dumps({EVALUATIONS_KEY: [{"prompt": "no id", "workspace": "evals/gone"}]}),
            encoding="utf-8",
        )
        code, report = self.report()
        self.assertEqual(code, 1)
        self.assertEqual(
            self.status_of(report, "dataset.workspace_exists", "alpha"), ["incomplete"]
        )

    def test_a_dataset_offering_no_evaluations_is_read_in_full(self) -> None:
        # Nought offered and nought parsed is the whole of the file. An
        # absent `evaluations` key says exactly what an empty array says, so
        # neither withdraws a check -- and withdrawing the repo-wide id
        # check would report a catalogue as unread because one file is
        # empty, taking a neighbour's perfectly good dataset with it.
        (self.repo.root / "alpha" / "evals" / "evals.json").write_text(
            json.dumps({"comment": "TODO: write the evaluations"}), encoding="utf-8"
        )
        code, report = self.report()
        self.assertEqual(code, 1)
        self.assertEqual(self.status_of(report, "dataset.schema", "alpha"), ["failed"])
        self.assertEqual(
            self.status_of(report, "dataset.workspace_exists", "alpha"), ["passed"]
        )
        self.assertEqual(self.status_of(report, "dataset.case_ids_unique", None), ["passed"])

    def test_an_evaluations_key_holding_something_unreadable_does_withdraw(self) -> None:
        # The other side of the same line. Something is under the key and it
        # is not a list, so whatever it holds went unread -- unlike the case
        # above, this file is not known to offer nothing.
        (self.repo.root / "alpha" / "evals" / "evals.json").write_text(
            json.dumps({EVALUATIONS_KEY: {"a": {"id": "x"}}}), encoding="utf-8"
        )
        code, report = self.report()
        self.assertEqual(code, 1)
        self.assertEqual(
            self.status_of(report, "dataset.workspace_exists", "alpha"), ["incomplete"]
        )
        self.assertEqual(
            self.status_of(report, "dataset.case_ids_unique", None), ["incomplete"]
        )
        # And the sentence says which of the four it was, not the one about
        # an evaluation being dropped.
        [record] = [
            r
            for r in report["cases"]
            if r["check"] == "dataset.workspace_exists" and r["skill"] == "alpha"
        ]
        self.assertIn("is not an array", record["message"])
        self.assertNotIn("was dropped", record["message"])

    def test_a_file_that_is_not_json_still_says_the_schema_is_unknown(self) -> None:
        # Only this one of the four leaves the schema unanswered: there was
        # no document. The other three are the schema's answer.
        (self.repo.root / "alpha" / "evals" / "evals.json").write_text(
            "{ nope", encoding="utf-8"
        )
        code, report = self.report()
        self.assertEqual(code, 1)
        self.assertEqual(self.status_of(report, "dataset.schema", "alpha"), ["incomplete"])

    def test_an_unread_extended_dataset_is_named_rather_than_the_required_one(self) -> None:
        # The record has to point at the file that would not read. Blaming
        # `evals.json` for `extended_evals.json` sends a reader to a file
        # that is valid JSON, under a sentence saying it is not.
        (self.repo.root / "alpha" / "evals" / "extended_evals.json").write_text(
            "{ nope", encoding="utf-8"
        )
        code, report = self.report()
        self.assertEqual(code, 1)
        [record] = [
            r
            for r in report["cases"]
            if r["check"] == "dataset.workspace_exists" and r["skill"] == "alpha"
        ]
        self.assertEqual(record["status"], "incomplete")
        self.assertEqual(record["file"], "alpha/evals/extended_evals.json")

    def test_a_repo_that_requires_no_dataset_does_not_claim_one_is_shipped(self) -> None:
        # With the bar off a skill need not ship `evals/evals.json`, so a
        # skill without one is not a finding -- and `fill` was recording
        # "the skill ships the eval dataset this repo asks for" about a file
        # that is not there, in a repo that asks for no such file.
        self.repo.reactivate(min_positive=0, min_negative=0)
        self.repo.skill("gamma")
        (self.repo.root / "gamma" / "evals" / "evals.json").unlink(missing_ok=True)
        code, report = self.report()
        self.assertEqual(code, 0)
        self.assertEqual(self.status_of(report, "dataset.present", "gamma"), [])
        self.assertEqual(self.status_of(report, "dataset.present", None), ["incomplete"])
        # The skills that do ship one still say so.
        self.assertEqual(self.status_of(report, "dataset.present", "alpha"), ["passed"])

    def test_a_repo_that_does_require_one_records_it_per_skill(self) -> None:
        # The other half: with the bar on, every skill is asked, and a skill
        # that ships a dataset records a pass that nothing else covers.
        self.repo.skill("gamma")
        (self.repo.root / "gamma" / "evals" / "evals.json").unlink(missing_ok=True)
        code, report = self.report()
        self.assertEqual(code, 1)
        self.assertEqual(self.status_of(report, "dataset.present", "gamma"), ["failed"])
        self.assertEqual(self.status_of(report, "dataset.present", "alpha"), ["passed"])
        self.assertEqual(self.status_of(report, "dataset.present", None), [])


class TestAFileNobodyReadWithdrawsOnlyWhatItAnswered(unittest.TestCase):
    """Which checks a file that would not open actually costs.

    Two mistakes are available here and the branch made both. A check the
    unread file was going to answer must not be recorded as passed, and a
    check answered from somewhere else must not be recorded as unanswered.
    """

    def setUp(self) -> None:
        self.repo = Repo(self)
        self.repo.skill("alpha", dataset=tier0_dataset("alpha"))
        self.repo.activate()

    def report(self, *argv) -> tuple[int, dict]:
        output = self.repo.root / "report.json"
        args = cli.build_parser().parse_args(["structural", "--output", str(output), *argv])
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(
            io.StringIO()
        ):
            code = cli.cmd_structural(args)
        return code, json.loads(output.read_text(encoding="utf-8"))

    def status_of(self, report: dict, check: str, skill: str | None) -> list[str]:
        return [
            r["status"] for r in report["cases"] if r["check"] == check and r["skill"] == skill
        ]

    @unittest.skipIf(
        os.name == "nt" or (hasattr(os, "geteuid") and os.geteuid() == 0),
        "file modes do not stop this process reading the file",
    )
    def test_an_unreadable_skill_md_leaves_the_required_files_unchecked(self) -> None:
        # This harness gives up on a skill whose `SKILL.md` will not open,
        # and the files the repo requires beside it go unlooked-for with
        # everything else. They could be checked -- they are read from the
        # folder, not from `SKILL.md` -- and that they are not is a separate
        # bug, filed separately. What this record must not do is say they
        # passed.
        #
        # The card is **missing**, deliberately. With a good card in place
        # `_required_results` emits nothing either way, so `fill` writes a
        # pass whether the branch looks or not, and the assertion would hold
        # against both behaviours. A missing card is the only fixture that
        # tells them apart: looked-for gives `failed`, not-looked-for gives
        # `incomplete`.
        self.repo.reactivate(skill_files="card.md", skill_sections="Owner")
        self.assertFalse((self.repo.root / "alpha" / "card.md").exists())
        path = self.repo.root / "alpha" / "SKILL.md"
        path.chmod(0)
        self.addCleanup(path.chmod, 0o600)

        code, report = self.report()
        self.assertEqual(code, 1)
        self.assertEqual(self.status_of(report, "skill.file_readable", "alpha"), ["failed"])
        for check in (*structure.FILE_CHECKS, *structure.SECTION_CHECKS):
            self.assertEqual(
                self.status_of(report, check, "alpha"), ["incomplete"], check
            )

    def test_a_readable_skill_md_still_has_its_required_files_checked(self) -> None:
        # The other side of the same fixture, so the one above is pinned as
        # a consequence of `SKILL.md` and not as the harness never looking.
        self.repo.reactivate(skill_files="card.md", skill_sections="Owner")
        code, report = self.report()
        self.assertEqual(code, 1)
        self.assertEqual(
            self.status_of(report, "skill.required_file_present", "alpha"), ["failed"]
        )

    def test_unread_prose_withdraws_the_external_claim_as_well(self) -> None:
        # The URLs written in a file nobody opened were never extracted and
        # never fetched, so the sweep answers for the files that were read
        # and for no others. "Every external URL answered" is a claim about
        # all of them.
        (self.repo.root / "alpha" / "reference.md").write_bytes(
            b"See <https://xyzzy.invalid/page>.\n\xff\xfe\n"
        )

        def refuse(url: str, **kwargs) -> str:
            raise AssertionError(f"fetched {url} from a file that would not open")

        with mock.patch.object(references, "_probe", refuse):
            code, report = self.report("--external")
        self.assertEqual(code, 0)
        self.assertEqual(
            self.status_of(report, "reference.internal_target", "alpha"), ["incomplete"]
        )
        [external] = [r for r in report["cases"] if r["check"] == "reference.external_url"]
        self.assertEqual(external["status"], "incomplete")
        self.assertIn("would not open", external["message"])

    def test_a_run_over_prose_alone_does_not_record_finding_skills(self) -> None:
        # `--docs` is a repo gating on its own prose, so finding no skill is
        # not the failure it otherwise is. Nor did the check pass: recording
        # it as such reports an empty skills tree as a clean one. This path
        # is what `selftest.yml` runs against this repo on every push.
        bare = Repo(self)
        (bare.root / "README.md").write_text("# Readme\n", encoding="utf-8")
        bare.activate(docs="*.md")
        output = bare.root / "docs-only.json"
        args = cli.build_parser().parse_args(["structural", "--output", str(output)])
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(
            io.StringIO()
        ):
            code = cli.cmd_structural(args)
        self.assertEqual(code, 0)
        report = json.loads(output.read_text(encoding="utf-8"))
        [found] = [r for r in report["cases"] if r["check"] == "repo.skills_found"]
        self.assertEqual(found["status"], "incomplete")
        self.assertIn("--docs", found["message"])

    def test_a_repo_with_no_skills_and_no_docs_is_a_failure(self) -> None:
        bare = Repo(self)
        bare.activate(skills_dir="skills/*")
        output = bare.root / "bare.json"
        args = cli.build_parser().parse_args(["structural", "--output", str(output)])
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(
            io.StringIO()
        ):
            code = cli.cmd_structural(args)
        self.assertEqual(code, 1)
        report = json.loads(output.read_text(encoding="utf-8"))
        [found] = [r for r in report["cases"] if r["check"] == "repo.skills_found"]
        self.assertEqual(found["status"], "failed")


class TestEachFindingKeepsItsOwnCheckId(unittest.TestCase):
    """One fault, one named check -- asserted by id, not by sentence.

    Most of this suite pins a finding by a substring of its message, which
    is what the old `list[str]` could be pinned by. That cannot see an id.
    Swapping `skill.name_length` with `skill.name_pattern`, or the two
    `tier0` ids with each other, leaves every such assertion true and every
    message correct, while a report comparing two runs on `(check, skill)`
    -- the whole reason the ids exist -- attributes the finding to the
    wrong check.

    So: one fixture per check, each triggering exactly that check, asserted
    by id. The `failed` ids a run produces must be exactly the expected set,
    which is also what stops a fault leaking a second finding nobody meant.
    """

    LONG = "a" * (structure.MAX_NAME_LENGTH + 1)
    HUGE = "d" * (structure.MAX_DESCRIPTION_LENGTH + 1)

    # (check, folder, frontmatter). The folder matches the declared name
    # wherever it legally can, so `skill.name_matches_folder` stays out of
    # the result and each fixture isolates exactly one check.
    CASES = (
        ("skill.name_length", LONG, f"name: {LONG}\ndescription: Does things.\n"),
        ("skill.name_pattern", "Not_A_Slug", "name: Not_A_Slug\ndescription: Does things.\n"),
        (
            "skill.name_not_reserved",
            "claude-helper",
            "name: claude-helper\ndescription: Does things.\n",
        ),
        ("skill.description_length", "alpha", f"name: alpha\ndescription: {HUGE}\n"),
        ("skill.name_present", "alpha", "description: Does things.\n"),
        ("skill.description_present", "alpha", "name: alpha\n"),
    )

    def ids_failed(self, folder: str, frontmatter: str, body: str = "body\n") -> set[str]:
        repo = Repo(self)
        repo.skill(folder, dataset=tier0_dataset(folder))
        repo.activate(min_positive=0, min_negative=0)
        (repo.root / folder / "SKILL.md").write_text(
            f"---\n{frontmatter}---\n\n{body}", encoding="utf-8"
        )
        return {
            record.check
            for record in structure.results()
            if record.status == checks.FAILED
        }

    def test_every_frontmatter_fault_is_filed_under_its_own_check(self) -> None:
        for check_id, folder, frontmatter in self.CASES:
            with self.subTest(check=check_id):
                self.assertEqual(self.ids_failed(folder, frontmatter), {check_id})

    def test_a_name_that_disagrees_with_its_folder_is_its_own_finding(self) -> None:
        self.assertEqual(
            self.ids_failed("alpha", "name: beta\ndescription: Does things.\n"),
            {"skill.name_matches_folder"},
        )

    def test_an_overlong_body_is_its_own_finding(self) -> None:
        body = "\n".join(f"line {n}" for n in range(structure.MAX_BODY_LINES + 1)) + "\n"
        self.assertEqual(
            self.ids_failed("alpha", "name: alpha\ndescription: Does things.\n", body),
            {"skill.body_length"},
        )

    def test_the_two_coverage_bars_are_two_checks(self) -> None:
        # Swapping these two ids leaves both messages right and both
        # findings reported; only the id says which bar was missed.
        repo = Repo(self)
        dataset = tier0_dataset("alpha")
        dataset[EVALUATIONS_KEY] = [
            case for case in dataset[EVALUATIONS_KEY] if case[TRIGGER_KEY]
        ]
        repo.skill("alpha", dataset=dataset)
        repo.activate()
        failed = {
            record.check: record.message
            for record in datasets.structural_results()
            if record.status == checks.FAILED
        }
        self.assertIn("dataset.tier0_negative", failed)
        self.assertNotIn("dataset.tier0_positive", failed)
        self.assertIn(f"`{TRIGGER_KEY}: false`", failed["dataset.tier0_negative"])


class TestTheDatasetPathsNoTestReached(unittest.TestCase):
    """Branches the record depends on that nothing exercised.

    Each of these was a surviving mutation: the code is right, and a
    reviewer deleting it by accident would have been told the suite passes.
    """

    def setUp(self) -> None:
        self.repo = Repo(self)
        self.repo.skill("alpha", dataset=tier0_dataset("alpha"))
        self.repo.skill("beta", dataset=tier0_dataset("beta"))
        self.repo.activate()

    def status_of(self, records, check: str, skill: str | None) -> list[str]:
        return [r.status for r in records if r.check == check and r.skill == skill]

    def test_a_dataset_whose_top_level_is_not_an_object_withdraws_its_corpus(self) -> None:
        # A JSON array at the top level may well hold the evaluations; in
        # that shape there is no way to tell, so nothing in it was read.
        (self.repo.root / "alpha" / "evals" / "evals.json").write_text(
            json.dumps([{"id": "a1"}]), encoding="utf-8"
        )
        found = datasets.structural_results()
        self.assertEqual(self.status_of(found, "dataset.schema", "alpha"), ["failed"])
        self.assertEqual(
            self.status_of(found, "dataset.workspace_exists", "alpha"), ["incomplete"]
        )
        self.assertEqual(
            self.status_of(found, "dataset.case_ids_unique", None), ["incomplete"]
        )

    def test_a_shared_negatives_pool_that_is_not_json_withdraws_the_id_check(self) -> None:
        # The pool belongs to no skill, so its failure is filed under none --
        # but its ids are in the same namespace as everybody's.
        # Patched, not written. `SHARED_NEGATIVES` is a path inside the
        # installed package, not inside the repo under test, so a test that
        # writes to it edits skillscope's own shipped data.
        pool = self.repo.root / "negatives.json"
        pool.write_text("{ not json", encoding="utf-8")
        with mock.patch.object(datasets, "SHARED_NEGATIVES", pool):
            found = datasets.structural_results()
        self.assertEqual(self.status_of(found, "dataset.json_valid", None), ["failed"])
        self.assertEqual(
            self.status_of(found, "dataset.case_ids_unique", None), ["incomplete"]
        )
        # And the skills whose datasets did read are untouched.
        self.assertEqual(self.status_of(found, "dataset.schema", "alpha"), ["passed"])

    def test_a_scoped_run_over_a_broken_dataset_makes_no_repo_wide_claim(self) -> None:
        # Neither a pass nor an incomplete: a scoped run has nothing to say
        # about ids across a repo it did not read.
        (self.repo.root / "alpha" / "evals" / "evals.json").write_text(
            "{ nope", encoding="utf-8"
        )
        found = datasets.structural_results(["alpha"])
        self.assertEqual(
            [r for r in found if r.check == "dataset.case_ids_unique"], []
        )

    def test_a_skill_with_two_unread_files_names_the_first_one_read(self) -> None:
        # Both the required dataset and the extended one are unreadable, and
        # only one record is written. Which one is not a free choice: two
        # runs over the same repo have to produce the same record, or the
        # diff between them is noise. `load_dataset` reads `evals.json`
        # first, so that is the one named.
        folder = self.repo.root / "alpha" / "evals"
        (folder / "evals.json").write_text("{ nope", encoding="utf-8")
        (folder / "extended_evals.json").write_text("{ also nope", encoding="utf-8")
        found = datasets.structural_results()
        [record] = [
            r
            for r in found
            if r.check == "dataset.workspace_exists" and r.skill == "alpha"
        ]
        self.assertEqual(record.status, "incomplete")
        self.assertEqual(record.file, "alpha/evals/evals.json")
        self.assertIn("not valid JSON", record.message)
        # And again, to say that it is the read order rather than the
        # filesystem's that decides.
        again = datasets.structural_results()
        [repeated] = [
            r
            for r in again
            if r.check == "dataset.workspace_exists" and r.skill == "alpha"
        ]
        self.assertEqual(repeated.file, record.file)


class TestAPolicyWithNoSectionsStillRecordsHonestly(unittest.TestCase):
    """`--skill-files` without `--skill-sections`, which no test combined.

    Nothing opens a required file unless it is looking for `##` headings in
    it, so with sections off the readability check is not made. Making
    `read_checks` and `section_checks` unconditional -- the obvious
    simplification -- went unnoticed by every test.
    """

    def setUp(self) -> None:
        self.repo = Repo(self)
        self.repo.skill("alpha", dataset=tier0_dataset("alpha"))
        self.repo.activate(skill_files="card.md")

    def records(self):
        return structure.results()

    def test_a_missing_card_with_sections_off_withdraws_nothing_extra(self) -> None:
        found = self.records()
        present = [
            r for r in found if r.check == "skill.required_file_present" and r.skill
        ]
        self.assertEqual([r.status for r in present], ["failed"])
        # The section checks are not asked of a skill at all here; they are
        # recorded once, repo-wide, by `_unrequested`.
        for check in structure.SECTION_CHECKS:
            self.assertEqual(
                [r.status for r in found if r.check == check and r.skill], [], check
            )
            self.assertEqual(
                [r.status for r in found if r.check == check and r.skill is None],
                ["incomplete"],
                check,
            )
        # And readability likewise: nothing would have opened the card.
        self.assertEqual(
            [r.status for r in found if r.check == "skill.required_file_readable" and r.skill],
            [],
        )
        self.assertEqual(
            [
                r.status
                for r in found
                if r.check == "skill.required_file_readable" and r.skill is None
            ],
            ["incomplete"],
        )


class TestARecordPointsWhereItSaysItDoes(unittest.TestCase):
    """`check`, `file` and `line`, asserted as fields rather than as prose.

    A message says nothing about which check produced it, and a report
    compared on `(check, skill)` -- the whole reason the ids exist -- is only
    as good as the id. Five assertions in this suite pinned `file` or `line`
    at all, and whole families of ids were interchangeable without a test
    noticing: swapping `skill.required_section_present` with
    `skill.required_section_not_empty`, each message staying with the
    situation it describes, left all 1069 tests green.
    """

    def setUp(self) -> None:
        self.repo = Repo(self)
        self.repo.skill("alpha", dataset=tier0_dataset("alpha"))
        self.repo.activate()

    def record(self, records, check: str):
        found = [r for r in records if r.check == check]
        self.assertEqual(len(found), 1, f"{check}: {[(r.check, r.message) for r in records]}")
        return found[0]

    def test_a_missing_section_and_an_empty_one_are_two_named_checks(self) -> None:
        self.repo.reactivate(skill_files="card.md", skill_sections="Owner,License")
        (self.repo.root / "alpha" / "card.md").write_text(
            "## Owner\n\n## Nothing\n\nx\n", encoding="utf-8"
        )
        failed = [r for r in structure.results() if r.status == checks.FAILED]
        empty = self.record(failed, "skill.required_section_not_empty")
        missing = self.record(failed, "skill.required_section_present")
        self.assertIn("`## Owner` section is empty", empty.message)
        self.assertIn("no `## License` section", missing.message)
        for record in (empty, missing):
            self.assertEqual(record.file, "alpha/card.md")

    def test_every_required_file_is_checked_not_only_the_first(self) -> None:
        # No test configured more than one `--skill-files` entry, so the
        # loop in `_required_results` only ever ran once -- and `continue`
        # could become `break` with the second file's findings silently
        # dropped from both stderr and the record.
        self.repo.reactivate(skill_files="missing.md,card.md", skill_sections="Owner")
        (self.repo.root / "alpha" / "card.md").write_text("# no sections\n", encoding="utf-8")
        failed = [r for r in structure.results() if r.status == checks.FAILED]
        wheres = sorted(r.file for r in failed if r.check.startswith("skill.required"))
        self.assertEqual(wheres, ["alpha/card.md", "alpha/missing.md"])

    def test_a_skill_md_finding_points_at_the_skill_md(self) -> None:
        (self.repo.root / "alpha" / "SKILL.md").write_text(
            "---\nname: alpha\n---\n\nbody\n", encoding="utf-8"
        )
        found = self.record(
            [r for r in structure.results() if r.status == checks.FAILED],
            "skill.description_present",
        )
        self.assertEqual(found.file, "alpha/SKILL.md")

    def test_a_dataset_finding_points_at_the_dataset(self) -> None:
        (self.repo.root / "alpha" / "evals" / "evals.json").write_text(
            "{ nope", encoding="utf-8"
        )
        found = self.record(
            [r for r in datasets.structural_results() if r.status == checks.FAILED],
            "dataset.json_valid",
        )
        self.assertEqual(found.file, "alpha/evals/evals.json")
        # The decoder knows the line it gave up on, and a reader with one
        # does not have to find it again.
        self.assertEqual(found.line, 1)

    def test_a_machine_finding_points_at_the_machine_plan(self) -> None:
        (self.repo.root / "alpha" / "evals" / "machine.yml").write_text(
            "runs-on: [unclosed\n", encoding="utf-8"
        )
        found = self.record(
            [r for r in datasets.structural_results() if r.status == checks.FAILED],
            "dataset.machine_plan",
        )
        self.assertEqual(found.file, "alpha/evals/machine.yml")

    def test_a_reference_finding_points_at_the_line_it_was_written_on(self) -> None:
        (self.repo.root / "alpha" / "guide.md").write_text(
            "# Guide\n\nfiller\n\nSee [gone](./nowhere.md).\n", encoding="utf-8"
        )
        found = self.record(
            [
                r
                for r in references.internal_results(references.collect())
                if r.status == checks.FAILED
            ],
            "reference.internal_target",
        )
        self.assertEqual((found.file, found.line), ("alpha/guide.md", 5))

    def test_an_unreachable_url_points_at_where_it_was_written(self) -> None:
        (self.repo.root / "alpha" / "links.md").write_text(
            "# Links\n\nSee <https://gone.invalid/page>.\n", encoding="utf-8"
        )
        found = references.external_results(
            references.collect(), probe=lambda url: "no answer"
        )
        [record] = [r for r in found if r.status == checks.FAILED]
        self.assertEqual((record.file, record.line), ("alpha/links.md", 3))

    def test_records_sort_by_file_and_line_within_one_check(self) -> None:
        # `ordered` exists so two runs of one repo diff cleanly. Dropping
        # `file` and `line` from its key survived every test, because the
        # only test of it fed four records that all had neither.
        jumbled = [
            checks.CheckResult("reference.internal_target", "a", checks.FAILED, "", "z.md", 1),
            checks.CheckResult("reference.internal_target", "a", checks.FAILED, "", "a.md", 9),
            checks.CheckResult("reference.internal_target", "a", checks.FAILED, "", "a.md", 2),
        ]
        summary = checks.summarize(jumbled, {})
        self.assertEqual(
            [(r["file"], r["line"]) for r in summary["cases"]],
            [("a.md", 2), ("a.md", 9), ("z.md", 1)],
        )


class TestTheHeadlineCountsWhatItSaysItCounts(unittest.TestCase):
    """The aggregates, which nothing asserted.

    `incomplete` is what this whole artifact exists to express, and the
    number of them in `totals` and in the markdown headline was pinned by no
    test at all: zeroing the counter left a report reading "0 not completed"
    beside a list of records that were.
    """

    def test_the_totals_count_each_status(self) -> None:
        summary = checks.summarize(
            [
                checks.CheckResult("skill.file_readable", "a", checks.PASSED, "ok."),
                checks.CheckResult("skill.name_present", "a", checks.FAILED, "no."),
                checks.CheckResult("skill.name_length", "a", checks.INCOMPLETE, "dunno."),
                checks.CheckResult("skill.name_pattern", "a", checks.INCOMPLETE, "dunno."),
            ],
            {},
        )
        self.assertEqual(
            {k: summary["totals"][k] for k in ("records", "passed", "failed", "incomplete")},
            {"records": 4, "passed": 1, "failed": 1, "incomplete": 2},
        )

    def test_the_headline_reports_the_incomplete_count(self) -> None:
        summary = checks.summarize(
            [
                checks.CheckResult("skill.file_readable", "a", checks.PASSED, "ok."),
                checks.CheckResult("skill.name_length", "a", checks.INCOMPLETE, "dunno."),
            ],
            {},
        )
        self.assertIn("1 not completed", checks.render_markdown(summary))

    def test_per_skill_counts_each_skill_separately(self) -> None:
        # The whole `_counts` dict per skill, over a set where the skills
        # differ in more than one column. With one pass and one failure in
        # the whole run, counting every record under every skill produces
        # the same two numbers as partitioning does, so a fixture that
        # small cannot tell the two apart.
        summary = checks.summarize(
            [
                checks.CheckResult("skill.file_readable", "a", checks.PASSED, "ok."),
                checks.CheckResult("skill.name_present", "a", checks.PASSED, "ok."),
                checks.CheckResult("skill.file_readable", "b", checks.FAILED, "no."),
                checks.CheckResult("skill.name_present", "b", checks.INCOMPLETE, "dunno."),
                checks.CheckResult("repo.skills_found", None, checks.PASSED, "ok."),
            ],
            {},
        )
        self.assertEqual(
            summary["per_skill"]["a"],
            {"records": 2, "passed": 2, "failed": 0, "incomplete": 0},
        )
        self.assertEqual(
            summary["per_skill"]["b"],
            {"records": 2, "passed": 0, "failed": 1, "incomplete": 1},
        )
        # A repo-wide record belongs to no skill and gets no bucket of its
        # own: `per_skill` is a list of skills, and `""` is not one.
        self.assertEqual(sorted(summary["per_skill"]), ["a", "b"])
        self.assertEqual(summary["totals"]["skills"], 2)


class TestTheWriteGuardIsOnlyForTheCommandsThatEarnedIt(unittest.TestCase):
    """`tolerant`, which appeared nowhere in this suite.

    `structural` and the gate wrote nothing before this record existed, so a
    repo they cannot write to must not start stopping them. The graded
    commands are the opposite case on purpose: by the time they write, a run
    has been paid for. Nothing pinned either half.
    """

    def setUp(self) -> None:
        self.repo = Repo(self)
        self.repo.skill("alpha", dataset=tier0_dataset("alpha"))
        self.repo.activate()
        self.shut = self.repo.root / "shut"
        self.shut.mkdir()

    @unittest.skipIf(
        os.name == "nt" or (hasattr(os, "geteuid") and os.geteuid() == 0),
        "file modes do not stop this process writing the directory",
    )
    def test_a_graded_report_that_cannot_be_written_stops_the_run(self) -> None:
        self.shut.chmod(0o500)
        self.addCleanup(self.shut.chmod, 0o755)
        args = cli.build_parser().parse_args(
            ["structural", "--output", str(self.shut / "r.json")]
        )
        with contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(OSError):
                cli._write_report({"totals": {}}, "# r\n", args, "routing")

    @unittest.skipIf(
        os.name == "nt" or (hasattr(os, "geteuid") and os.geteuid() == 0),
        "file modes do not stop this process writing the directory",
    )
    def test_a_structural_report_that_cannot_be_written_does_not(self) -> None:
        self.shut.chmod(0o500)
        self.addCleanup(self.shut.chmod, 0o755)
        args = cli.build_parser().parse_args(
            ["structural", "--output", str(self.shut / "r.json")]
        )
        err = io.StringIO()
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err):
            cli._write_report({"totals": {}}, "# r\n", args, "structural", tolerant=True)
        self.assertIn("could not write the JSON report", err.getvalue())

    def test_a_gate_that_passed_writes_no_step_summary(self) -> None:
        # The markdown goes to the step summary only when the gate stopped
        # the run, because then nothing else will write one. On a gate that
        # passed, the graded report is along in a moment and this would
        # only crowd it -- and nothing asserted the condition.
        summary_path = self.repo.root / "step.md"
        with mock.patch.dict(os.environ, {"GITHUB_STEP_SUMMARY": str(summary_path)}):
            with contextlib.redirect_stdout(io.StringIO()):
                cli._structural_or_exit(["alpha"], command="routing")
        self.assertFalse(summary_path.exists())

    def test_a_gate_that_failed_does_write_one(self) -> None:
        (self.repo.root / "alpha" / "SKILL.md").write_text(
            "---\nname: alpha\n---\n\nbody\n", encoding="utf-8"
        )
        summary_path = self.repo.root / "step.md"
        with mock.patch.dict(os.environ, {"GITHUB_STEP_SUMMARY": str(summary_path)}):
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(
                io.StringIO()
            ):
                with self.assertRaises(SystemExit):
                    cli._structural_or_exit(["alpha"], command="routing")
        self.assertIn("Skill structural", summary_path.read_text(encoding="utf-8"))


class TestAWithdrawalIsOnlyForAQuestionThatWasAsked(unittest.TestCase):
    """The inverse bug, in the places it can still be written.

    Recording `incomplete` for a check the harness never makes is as false
    as recording `passed` for one it never made, and it costs more than a
    wrong word: the record covers the `(check, skill)` pair, so a genuine
    pass elsewhere in the same skill disappears with it.
    """

    def setUp(self) -> None:
        self.repo = Repo(self)
        self.repo.skill("alpha", dataset=tier0_dataset("alpha"))
        self.repo.activate()

    def status_of(self, records, check: str, skill: str | None) -> list[str]:
        return [r.status for r in records if r.check == check and r.skill == skill]

    def test_a_fragment_on_a_non_markdown_target_was_never_an_anchor_question(self) -> None:
        # A `#frag` on a `.png` is skipped even when the file is there --
        # only markdown declares headings this check can see. So a missing
        # `.png` leaves nothing unanswered, and saying otherwise claims a
        # question this harness never asks.
        (self.repo.root / "alpha" / "SKILL.md").write_text(
            "---\nname: alpha\ndescription: Does alpha things.\n---\n\n"
            "# Head\n\nSee [a](missing.png#frag) and [b](./SKILL.md#head).\n",
            encoding="utf-8",
        )
        found = references.results(references.collect())
        self.assertEqual(
            self.status_of(found, "reference.internal_target", "alpha"), ["failed"]
        )
        # And the anchor that does resolve keeps its pass, which the
        # spurious record would have taken with it.
        self.assertEqual(
            self.status_of(found, "reference.internal_anchor", "alpha"), ["passed"]
        )

    def test_a_fragment_on_a_missing_markdown_target_still_withdraws(self) -> None:
        # The other side of the same line: markdown is where a heading
        # would have been looked for.
        (self.repo.root / "alpha" / "SKILL.md").write_text(
            "---\nname: alpha\ndescription: Does alpha things.\n---\n\n"
            "See [a](missing.md#frag).\n",
            encoding="utf-8",
        )
        found = references.results(references.collect())
        self.assertEqual(
            self.status_of(found, "reference.internal_anchor", "alpha"), ["incomplete"]
        )

    def test_a_fragment_on_a_missing_directory_is_not_an_anchor_question(self) -> None:
        (self.repo.root / "alpha" / "SKILL.md").write_text(
            "---\nname: alpha\ndescription: Does alpha things.\n---\n\n"
            "See [a](gone/#frag).\n",
            encoding="utf-8",
        )
        found = references.results(references.collect())
        self.assertEqual(
            self.status_of(found, "reference.internal_anchor", "alpha"), ["passed"]
        )


class TestANarrowedRunAttributesOnlyToTheSkillsItWasAsked(unittest.TestCase):
    """Whose finding is it, when one skill's folder sits inside another's.

    `markdown_owners` is scope-aware and decides which `(check, skill)`
    pairs a run expects; the attribution walking back from a file to its
    skill was not. On a run narrowed to the inner skill the two disagreed,
    so a finding was filed under the outer skill -- which the run never
    checked -- and `fill` recorded a pass for the inner one that nothing
    had looked at.
    """

    # The outer skill is named so that it sorts BEFORE the inner one.
    # `_owner` walks the skills in sorted order and takes the first folder
    # that contains the file, and the outer folder contains the nested
    # file too -- so with `outer` first, dropping the scope filter gives
    # the wrong answer. Name them the other way round and the inner skill
    # is tried first, the right answer falls out by accident, and the test
    # passes against code that does not scope at all.
    OUTER = "alpha"
    INNER = "zeta"

    def setUp(self) -> None:
        self.repo = Repo(self)
        self.repo.skill(self.OUTER, dataset=tier0_dataset(self.OUTER))
        self.repo.skill(self.INNER, dataset=tier0_dataset(self.INNER), where=self.OUTER)
        self.repo.activate(skills_dir="*,*/*", min_positive=0, min_negative=0)
        (self.repo.root / self.OUTER / self.INNER / "SKILL.md").write_text(
            f"---\nname: {self.INNER}\ndescription: Does {self.INNER} things.\n---\n\n"
            "See [x](nowhere.md).\n",
            encoding="utf-8",
        )

    def test_the_fixture_can_tell_a_scoped_lookup_from_an_unscoped_one(self) -> None:
        # Guards the comment above. If the names ever stop sorting this
        # way, the two tests below pass for the wrong reason.
        self.assertLess(self.OUTER, self.INNER)
        self.assertTrue(
            (self.repo.root / self.OUTER / self.INNER).is_relative_to(
                self.repo.root / self.OUTER
            )
        )

    def test_a_run_scoped_to_the_nested_skill_files_it_under_that_skill(self) -> None:
        found = references.results(
            references.collect(skills=[self.INNER]), skills=[self.INNER]
        )
        broken = [r for r in found if r.status == checks.FAILED]
        self.assertEqual([r.skill for r in broken], [self.INNER])
        # And no record at all for the skill this run was not asked about.
        self.assertEqual([r for r in found if r.skill == self.OUTER], [])

    def test_a_repo_wide_run_still_attributes_to_the_innermost_skill(self) -> None:
        found = references.results(references.collect())
        broken = [r for r in found if r.status == checks.FAILED]
        self.assertEqual([r.skill for r in broken], [self.INNER])

    def test_a_clean_nested_skill_is_recorded_in_its_own_right(self) -> None:
        # The pairs a run expects come from `markdown_owners`, and the
        # records come from the attribution walking back from each file.
        # If those two disagree, the nested skill has no expected pair, so
        # a clean one is not recorded at all -- it simply vanishes from the
        # report rather than passing. Only a *clean* nested skill shows it:
        # a broken one produces a record either way.
        (self.repo.root / self.OUTER / self.INNER / "SKILL.md").write_text(
            f"---\nname: {self.INNER}\ndescription: Does {self.INNER} things.\n---\n\n"
            "No links here.\n",
            encoding="utf-8",
        )
        found = references.results(references.collect())
        self.assertEqual(
            [
                r.status
                for r in found
                if r.check == "reference.internal_target" and r.skill == self.INNER
            ],
            ["passed"],
        )

    def test_a_run_scoped_to_the_outer_skill_files_everything_under_it(self) -> None:
        # Scoping to the outer skill reads its whole folder, nested skill
        # included, and the nested skill is not in the room. The record has
        # to say `alpha`, because `alpha` is the only pair this run expects
        # -- an attribution that answered `zeta` here would leave `alpha`
        # with a fabricated pass and `zeta` with a record nothing asked for.
        found = references.results(
            references.collect(skills=[self.OUTER]), skills=[self.OUTER]
        )
        broken = [r for r in found if r.status == checks.FAILED]
        self.assertEqual([r.skill for r in broken], [self.OUTER])
        self.assertEqual([r for r in found if r.skill == self.INNER], [])


class TestADatasetCheckIsAskedOnlyOfASkillThatShipsOne(unittest.TestCase):
    """Which `(check, skill)` pairs the dataset survey expects.

    The comment in `structural_results` states the contract -- "recording
    the rest as passed would say a file that is not there is well-formed"
    -- and nothing enforced it. Widening the loop from the skills that ship
    a dataset to every skill in scope records three checks as passed about
    a file that does not exist.
    """

    def setUp(self) -> None:
        self.repo = Repo(self)
        self.repo.skill("alpha", dataset=tier0_dataset("alpha"))
        self.repo.skill("gamma")
        (self.repo.root / "gamma" / "evals" / "evals.json").unlink(missing_ok=True)
        self.repo.activate()

    def status_of(self, records, check: str, skill: str | None) -> list[str]:
        return [r.status for r in records if r.check == check and r.skill == skill]

    def test_a_skill_with_no_dataset_gets_no_record_about_its_contents(self) -> None:
        found = datasets.structural_results()
        self.assertEqual(self.status_of(found, "dataset.present", "gamma"), ["failed"])
        for check in ("dataset.json_valid", "dataset.schema", "dataset.workspace_exists"):
            self.assertEqual(self.status_of(found, check, "gamma"), [], check)
        # The skill that does ship one is recorded in full.
        for check in ("dataset.json_valid", "dataset.schema", "dataset.workspace_exists"):
            self.assertEqual(self.status_of(found, check, "alpha"), ["passed"], check)

    def test_the_machine_checks_are_asked_of_every_skill(self) -> None:
        # Unlike the dataset's contents, a machine plan is asked of every
        # skill in scope: an absent `evals/machine.yml` is the ordinary
        # case and means the skill schedules no job. Dropping the pairs
        # made both checks vanish from the report entirely.
        found = datasets.structural_results()
        for skill in ("alpha", "gamma"):
            for check in ("dataset.machine_plan", "dataset.machine_prerequisites"):
                self.assertEqual(
                    self.status_of(found, check, skill), ["passed"], f"{check} {skill}"
                )


class TestAReaderWhoStoppedReadingCostsTheRecordNotTheFindings(unittest.TestCase):
    """`structural | head -1`, and the gate behind a pipe nobody is reading.

    `origin/main` wrote a handful of lines to stdout from `structural` and
    none at all from the gate, so a dead reader had almost nothing to break.
    The report this branch adds is what one now breaks on -- and a traceback
    about a pipe, in place of the findings and the exit code, is the same
    trade `_unwritable` already refuses for a report that will not write.
    """

    class DeadPipe(io.StringIO):
        """A stdout whose reader went away after taking the first line.

        Writes succeed and flushes fail, which is what `| head -1` does to
        a process: the reader takes its line and exits, and the next flush
        hits a pipe with no reader.

        `survive` lets the first N flushes through. `cmd_structural` prints
        the dataset bar with `flush=True` before anything this branch
        added, and `origin/main` prints and flushes exactly the same line --
        so a break there is not this branch's doing, and a fixture that
        broke there would be testing someone else's bug.
        """

        def __init__(self, survive: int = 0, on_write: bool = False) -> None:
            super().__init__()
            self.survive = survive
            self.on_write = on_write
            self.flushes = 0

        def flush(self) -> None:
            self.flushes += 1
            if self.flushes > self.survive:
                raise BrokenPipeError(32, "Broken pipe")

        def write(self, text: str) -> int:
            # A pipe whose buffer is already full fails on the write itself
            # rather than waiting for a flush, which is what a long report
            # meets. `print` does not flush a text stream on its own, so a
            # flush-only stub cannot reach the write path at all.
            if self.on_write:
                raise BrokenPipeError(32, "Broken pipe")
            return super().write(text)

    def setUp(self) -> None:
        self.repo = Repo(self)
        self.repo.skill("alpha", dataset=tier0_dataset("alpha"))
        self.repo.activate()
        (self.repo.root / "alpha" / "SKILL.md").write_text(
            "---\nname: alpha\n---\n\nbody\n", encoding="utf-8"
        )
        self.real_stdout = sys.stdout
        self.addCleanup(setattr, sys, "stdout", self.real_stdout)

    def test_a_failing_run_still_reports_and_still_exits_one(self) -> None:
        args = cli.build_parser().parse_args(
            ["structural", "--output", str(self.repo.root / "r.json")]
        )
        stderr = io.StringIO()
        # One flush survives: the dataset bar, which `main` prints too.
        sys.stdout = self.DeadPipe(survive=1)
        with contextlib.redirect_stderr(stderr):
            code = cli.cmd_structural(args)
        self.assertEqual(code, 1)
        self.assertIn("`description` is missing", stderr.getvalue())
        # And stdout was retired. Both of those assertions hold whether or
        # not the guard runs, because an in-process call never reaches the
        # interpreter's flush at exit -- which is the only place the swap
        # matters, and the whole reason this test exists.
        self.assertNotIsInstance(sys.stdout, self.DeadPipe)
        sys.stdout.flush()

    def test_a_structural_report_swallows_the_dead_pipe(self) -> None:
        # The same call with `tolerant=True`, which is what `structural`
        # and the gate pass. Nothing raises, and stdout is swapped out so
        # the interpreter's own flush at exit cannot raise either.
        args = cli.build_parser().parse_args(
            ["structural", "--output", str(self.repo.root / "t.json")]
        )
        sys.stdout = self.DeadPipe(on_write=True)
        cli._write_report({"totals": {}}, "# report\n", args, "structural", tolerant=True)
        # Retired, not merely different: `setUp` already replaced stdout
        # with the dead pipe, so "is not the real one" was true before the
        # call and asserted nothing. What matters is that the replacement
        # accepts a flush, which the dead pipe does not.
        self.assertNotIsInstance(sys.stdout, self.DeadPipe)
        sys.stdout.flush()

    def test_a_gate_that_passed_leaves_stdout_as_it_found_it(self) -> None:
        # The gate hands the process to a graded run, so whatever it does
        # to stdout outlives it. Retiring stdout here would swallow that
        # run's own report -- written strictly, on purpose, because by
        # then it has been paid for -- and the failure it should raise.
        # `setUp` leaves alpha failing, which is what the other tests
        # here need; this one needs a gate that lets the run through.
        (self.repo.root / "alpha" / "SKILL.md").write_text(
            "---\nname: alpha\ndescription: Does alpha things when asked.\n---\n\nbody\n",
            encoding="utf-8",
        )
        sys.stdout = self.DeadPipe(on_write=True)
        with contextlib.redirect_stderr(io.StringIO()):
            cli._structural_or_exit(["alpha"], command="routing")
        self.assertIsInstance(sys.stdout, self.DeadPipe)

        args = cli.build_parser().parse_args(
            ["structural", "--output", str(self.repo.root / "graded.json")]
        )
        with self.assertRaises(BrokenPipeError):
            cli._write_report({"totals": {}}, "# report\n", args, "routing")

    def test_a_gate_that_stopped_the_run_retires_stdout(self) -> None:
        # The other path ends the process, so anything still buffered for
        # a reader that has gone would surface as the interpreter's own
        # `Exception ignored` at exit, with a status of its own in place
        # of the 1 this raised.
        (self.repo.root / "alpha" / "SKILL.md").write_text(
            "---\nname: alpha\n---\n\nbody\n", encoding="utf-8"
        )
        sys.stdout = self.DeadPipe(on_write=True)
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                cli._structural_or_exit(["alpha"], command="routing")
        self.assertNotIsInstance(sys.stdout, self.DeadPipe)
        sys.stdout.flush()

    def test_the_gate_still_stops_the_run_and_says_why(self) -> None:
        stderr = io.StringIO()
        sys.stdout = self.DeadPipe()
        with contextlib.redirect_stderr(stderr):
            with self.assertRaises(SystemExit) as caught:
                cli._structural_or_exit(["alpha"], command="routing")
        self.assertEqual(caught.exception.code, 1)
        self.assertIn("`description` is missing", stderr.getvalue())

    def test_a_graded_report_still_raises_on_a_dead_pipe(self) -> None:
        # The other half of `tolerant`, as everywhere else: a graded run has
        # been paid for by the time it writes, so it fails loudly instead.
        args = cli.build_parser().parse_args(
            ["structural", "--output", str(self.repo.root / "g.json")]
        )
        sys.stdout = self.DeadPipe(on_write=True)
        with self.assertRaises(BrokenPipeError):
            cli._write_report({"totals": {}}, "# report\n", args, "routing")


class TestTheExternalSweepRecordsWhatItAskedAndWhatItDidNot(unittest.TestCase):
    """`--exclude-url`, which decides how much of the check was made.

    "Every external URL answered" is a claim about all of them. An excluded
    URL was not asked, so a run that excluded one and fetched another has
    not earned that sentence -- and the partial case is the common one.
    """

    def setUp(self) -> None:
        self.repo = Repo(self)
        self.repo.skill("alpha", dataset=tier0_dataset("alpha"))
        self.repo.activate()

    def links(self, text: str) -> list:
        (self.repo.root / "alpha" / "links.md").write_text(text, encoding="utf-8")
        return references.collect()

    def test_excluding_some_urls_withdraws_the_claim_about_all_of_them(self) -> None:
        asked: list[str] = []

        def probe(url: str) -> str:
            asked.append(url)
            return ""

        found = references.external_results(
            self.links(
                "See <https://kept.invalid/a> and <https://dropped.invalid/b>.\n"
            ),
            exclude=("dropped\\.invalid",),
            probe=probe,
        )
        self.assertEqual(asked, ["https://kept.invalid/a"])
        [record] = [r for r in found if r.check == "reference.external_url"]
        self.assertEqual(record.status, "incomplete")
        self.assertIn("https://dropped.invalid/b", record.message)
        self.assertNotIn("https://kept.invalid/a", record.message)

    def test_excluding_nothing_leaves_the_claim_to_be_earned(self) -> None:
        found = references.external_results(
            self.links("See <https://kept.invalid/a>.\n"), probe=lambda url: ""
        )
        self.assertEqual(found, [])

    def test_a_clean_sweep_is_recorded_as_a_pass_rather_than_as_silence(self) -> None:
        # `cmd_structural` fills the repo-wide pair after the sweep. Without
        # that, a run that fetched every URL and found them all answering
        # says nothing at all about a check it made.
        self.links("See <https://kept.invalid/a>.\n")
        output = self.repo.root / "r.json"
        args = cli.build_parser().parse_args(
            ["structural", "--external", "--output", str(output)]
        )
        with mock.patch.object(references, "_probe", lambda url, **kw: ""):
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(
                io.StringIO()
            ):
                code = cli.cmd_structural(args)
        self.assertEqual(code, 0)
        report = json.loads(output.read_text(encoding="utf-8"))
        [record] = [
            r for r in report["cases"] if r["check"] == "reference.external_url"
        ]
        self.assertEqual(record["status"], "passed")


class TestTheRepoOwnsItsOwnProse(unittest.TestCase):
    """`--docs` files belong to the repository, not to any one skill.

    Their records carry `skill: null`, and the pairs a run expects include
    that owner. Narrowing the expected owners to skills alone makes the two
    reference checks drop out of a `--docs` run's report entirely -- not
    passed, not incomplete, absent -- which is the shape a reader cannot
    tell from "this repo has no prose".
    """

    def setUp(self) -> None:
        self.repo = Repo(self)
        self.repo.skill("alpha", dataset=tier0_dataset("alpha"))
        (self.repo.root / "README.md").write_text(
            "# Readme\n\nSee [the skill](alpha/SKILL.md).\n", encoding="utf-8"
        )
        self.repo.activate(docs="*.md")

    def status_of(self, records, check: str, skill: str | None) -> list[str]:
        return [r.status for r in records if r.check == check and r.skill == skill]

    def test_clean_repo_prose_is_recorded_as_passing_under_no_skill(self) -> None:
        found = references.results(references.collect())
        for check in ("reference.internal_target", "reference.internal_anchor"):
            self.assertEqual(self.status_of(found, check, None), ["passed"], check)

    def test_broken_repo_prose_is_recorded_under_no_skill_too(self) -> None:
        (self.repo.root / "README.md").write_text(
            "# Readme\n\nSee [gone](./nowhere.md).\n", encoding="utf-8"
        )
        found = references.results(references.collect())
        [bad] = [r for r in found if r.status == checks.FAILED]
        self.assertEqual(bad.check, "reference.internal_target")
        self.assertIsNone(bad.skill)
        self.assertEqual(bad.file, "README.md")


class TestAPassingRecordSaysWhichSkillItIsAbout(unittest.TestCase):
    """The sentence on a `passed` record, which nothing asserted.

    `passed_message` takes the skill so a reader scanning four hundred
    records can see whose check passed without reading the `skill` field
    beside it. Passing `None` instead strips the prefix from every
    structural pass and no test noticed.
    """

    def test_a_skill_scoped_pass_names_the_skill(self) -> None:
        repo = Repo(self)
        repo.skill("alpha", dataset=tier0_dataset("alpha"))
        repo.activate()
        passes = {
            r.check: r.message
            for r in structure.results()
            if r.status == checks.PASSED and r.skill == "alpha"
        }
        self.assertTrue(passes)
        for check, message in passes.items():
            self.assertTrue(message.startswith("alpha: "), f"{check}: {message}")

    def test_a_repo_scoped_pass_has_no_skill_to_name(self) -> None:
        repo = Repo(self)
        repo.skill("alpha", dataset=tier0_dataset("alpha"))
        repo.activate()
        [found] = [r for r in structure.results() if r.check == "repo.skills_found"]
        self.assertEqual(found.status, "passed")
        self.assertEqual(found.message, checks.BY_ID["repo.skills_found"].title + ".")


class TestStdoutCanFailInMoreWaysThanAPipe(unittest.TestCase):
    """A reader that went away is one way stdout stops taking writes.

    A device with no room is another, and an fd closed before the process
    even started is a third -- CPython sets `sys.stdout` to `None` for that
    one, so the probe meant to notice a lost stdout was itself the thing
    that raised. In every case `origin/main` prints its findings and exits
    1, because it writes nothing to stdout from these paths at all.
    """

    def setUp(self) -> None:
        self.repo = Repo(self)
        self.repo.skill("alpha", dataset=tier0_dataset("alpha"))
        self.repo.activate()
        (self.repo.root / "alpha" / "SKILL.md").write_text(
            "---\nname: alpha\n---\n\nbody\n", encoding="utf-8"
        )
        self.real_stdout = sys.stdout
        self.addCleanup(setattr, sys, "stdout", self.real_stdout)

    class FullDisk(io.StringIO):
        """A stdout with nowhere to put what it is given.

        `survive` lets the first N flushes through, for the same reason
        `DeadPipe` has it: `cmd_structural` prints the dataset bar with
        `flush=True` before anything this branch added, and `origin/main`
        prints and flushes that same line. A fixture that broke there
        would be pinning behaviour this branch does not own.
        """

        def __init__(self, survive: int = 0, on_write: bool = False) -> None:
            super().__init__()
            self.survive = survive
            self.on_write = on_write
            self.flushes = 0

        def write(self, text: str) -> int:
            if self.on_write:
                raise OSError(28, "No space left on device")
            return super().write(text)

        def flush(self) -> None:
            self.flushes += 1
            if self.flushes > self.survive:
                raise OSError(28, "No space left on device")

    def test_a_gate_whose_stdout_is_full_still_says_why_it_stopped(self) -> None:
        sys.stdout = self.FullDisk(on_write=True)
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr):
            with self.assertRaises(SystemExit) as caught:
                cli._structural_or_exit(["alpha"], command="routing")
        self.assertEqual(caught.exception.code, 1)
        self.assertIn("`description` is missing", stderr.getvalue())

    def test_a_run_whose_stdout_is_full_still_reports(self) -> None:
        args = cli.build_parser().parse_args(
            ["structural", "--output", str(self.repo.root / "r.json")]
        )
        # One flush survives: the dataset bar, which `main` prints too.
        sys.stdout = self.FullDisk(survive=1)
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr):
            code = cli.cmd_structural(args)
        self.assertEqual(code, 1)
        self.assertIn("`description` is missing", stderr.getvalue())

    def test_stdout_closed_before_the_process_started_is_dead_too(self) -> None:
        # `skillscope structural 1>&-`. `print` is a silent no-op and
        # `sys.stdout.flush()` is an AttributeError.
        sys.stdout = None
        self.assertTrue(cli._stdout_is_dead())

    def test_a_run_with_no_stdout_at_all_still_reports(self) -> None:
        args = cli.build_parser().parse_args(
            ["structural", "--output", str(self.repo.root / "n.json")]
        )
        sys.stdout = None
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr):
            code = cli.cmd_structural(args)
        self.assertEqual(code, 1)
        self.assertIn("`description` is missing", stderr.getvalue())

    def test_a_tolerant_report_write_swallows_a_full_disk(self) -> None:
        # `_write_report`'s own guard, which a flush-only fixture cannot
        # reach: `print` does not flush a text stream, so the prints only
        # raise where the write itself fails.
        args = cli.build_parser().parse_args(
            ["structural", "--output", str(self.repo.root / "t.json")]
        )
        sys.stdout = self.FullDisk(on_write=True)
        cli._write_report({"totals": {}}, "# report\n", args, "structural", tolerant=True)
        self.assertNotIsInstance(sys.stdout, self.FullDisk)
        sys.stdout.flush()

    def test_a_graded_report_write_does_not_swallow_a_full_disk(self) -> None:
        args = cli.build_parser().parse_args(
            ["structural", "--output", str(self.repo.root / "g.json")]
        )
        sys.stdout = self.FullDisk(on_write=True)
        with self.assertRaises(OSError):
            cli._write_report({"totals": {}}, "# report\n", args, "routing")

    def test_a_stdout_that_cannot_encode_the_report_keeps_the_findings(self) -> None:
        # `UnicodeEncodeError` is a `ValueError`, so it slipped past a catch
        # written for `OSError` alone. The markdown carries the repo path,
        # and a path with an accent in it cannot go to a stdout under a
        # legacy encoding -- which took the findings down with the report,
        # on a run `origin/main` reported normally because it printed no
        # report at all.
        # The non-ASCII has to be in the rendered markdown, which is where
        # the repo path lands. A plain temp directory is pure ASCII, so a
        # fixture built on one never reaches the encoder at all.
        accented = self.repo.root / "caf\u00e9"
        (accented / "alpha").mkdir(parents=True)
        (accented / "alpha" / "SKILL.md").write_text(
            "---\nname: alpha\n---\n\nbody\n", encoding="utf-8"
        )
        self.repo.activate(min_positive=0, min_negative=0)
        cfg = config.build(accented, min_positive=0, min_negative=0)
        previous = config.use(cfg)
        self.addCleanup(config.use, previous)

        args = cli.build_parser().parse_args(
            ["structural", "--output", str(self.repo.root / "u.json")]
        )
        sys.stdout = io.TextIOWrapper(io.BytesIO(), encoding="ascii")
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            code = cli.cmd_structural(args)
        self.assertEqual(code, 1)
        self.assertIn("`description` is missing", err.getvalue())

    def test_a_tolerant_write_swallows_an_encoding_error(self) -> None:
        # The same catch, reached directly, so it cannot stop being
        # reachable if the fixture above drifts.
        args = cli.build_parser().parse_args(
            ["structural", "--output", str(self.repo.root / "t2.json")]
        )
        narrow = io.TextIOWrapper(io.BytesIO(), encoding="ascii")
        sys.stdout = narrow
        cli._write_report({"totals": {}}, "caf\u00e9\n", args, "structural",
                          tolerant=True)
        # Nothing raised, and the stream that could not take it has been
        # retired, so the interpreter's flush at exit cannot raise either.
        self.assertIsNot(sys.stdout, narrow)
        sys.stdout.flush()

    def test_a_graded_report_that_cannot_encode_still_raises(self) -> None:
        args = cli.build_parser().parse_args(
            ["structural", "--output", str(self.repo.root / "ug.json")]
        )
        sys.stdout = io.TextIOWrapper(io.BytesIO(), encoding="ascii")
        with self.assertRaises(UnicodeEncodeError):
            cli._write_report({"totals": {}}, "caf\u00e9\n", args, "routing")

    def test_a_healthy_stdout_is_not_mistaken_for_a_dead_one(self) -> None:
        sys.stdout = io.StringIO()
        self.assertFalse(cli._stdout_is_dead())


class TestAWorkspaceFindingNamesTheFileTheCaseCameFrom(unittest.TestCase):
    """`file` on a workspace failure, for both datasets a skill may ship.

    The unread-file record already gets this right; the failing record did
    not, and pointed a reader at `evals.json` for a case declared in
    `extended_evals.json`.
    """

    def setUp(self) -> None:
        self.repo = Repo(self)
        self.repo.skill("alpha", dataset=tier0_dataset("alpha"))
        self.repo.activate()

    def workspace_failure(self):
        found = [
            r
            for r in datasets.structural_results()
            if r.check == "dataset.workspace_exists" and r.status == checks.FAILED
        ]
        self.assertEqual(len(found), 1, found)
        return found[0]

    def test_a_required_dataset_case_names_the_required_dataset(self) -> None:
        dataset = tier0_dataset("alpha")
        dataset[EVALUATIONS_KEY][0]["workspace"] = "no-such-dir"
        (self.repo.root / "alpha" / "evals" / "evals.json").write_text(
            json.dumps(dataset), encoding="utf-8"
        )
        self.assertEqual(self.workspace_failure().file, "alpha/evals/evals.json")

    def test_an_extended_case_names_the_extended_dataset(self) -> None:
        (self.repo.root / "alpha" / "evals" / "extended_evals.json").write_text(
            json.dumps(
                {
                    EVALUATIONS_KEY: [
                        {
                            "id": "a-x0",
                            TRIGGER_KEY: True,
                            "prompt": "extended",
                            "workspace": "no-such-dir",
                        }
                    ]
                }
            ),
            encoding="utf-8",
        )
        found = self.workspace_failure()
        self.assertEqual(found.file, "alpha/evals/extended_evals.json")
        self.assertIn("a-x0", found.message)


class TestARecordsPathIsTheOneTheRepoWouldUse(unittest.TestCase):
    """`file` is measured from the repository root, like every other path.

    The sentences go on saying `<skill>/SKILL.md`, which is what stderr has
    always said. `file` is a different contract -- `docs/usage.md` promises
    repo-relative, and `datasets` and `references` both derive theirs that
    way -- and a repo whose skills live under `skills/*` had the structural
    half naming paths that do not exist, in the same report as two checks
    whose paths did.

    Every `file`-asserting test before this one put the skill at the repo
    root, where the two conventions happen to agree.
    """

    def setUp(self) -> None:
        self.repo = Repo(self)
        self.repo.skill("alpha", dataset=tier0_dataset("alpha"), where="skills")
        self.repo.activate(skills_dir="skills/*", skill_files="card.md",
                           skill_sections="Owner")
        (self.repo.root / "skills" / "alpha" / "SKILL.md").write_text(
            "---\nname: Bad_Name\ndescription: Does alpha things.\n---\n\nbody\n",
            encoding="utf-8",
        )
        (self.repo.root / "skills" / "alpha" / "card.md").write_text(
            "no sections\n", encoding="utf-8"
        )

    def test_every_recorded_path_exists_in_the_repo(self) -> None:
        missing = [
            (r.check, r.file)
            for r in structure.results()
            if r.file and not (self.repo.root / r.file).exists()
        ]
        self.assertEqual(missing, [])

    def test_the_skill_md_path_carries_the_glob_prefix(self) -> None:
        [bad] = [r for r in structure.results() if r.check == "skill.name_pattern"]
        self.assertEqual(bad.file, "skills/alpha/SKILL.md")
        # And the sentence is unchanged, which is what stderr shows.
        self.assertTrue(bad.message.startswith("alpha/SKILL.md:"), bad.message)

    def test_a_required_file_path_carries_it_too(self) -> None:
        [bad] = [
            r
            for r in structure.results()
            if r.check == "skill.required_section_present"
        ]
        self.assertEqual(bad.file, "skills/alpha/card.md")

    def test_a_non_markdown_required_file_carries_it_as_well(self) -> None:
        # The fourth branch of `_required_results`, which the fixture above
        # cannot enter because its card is markdown. One of the eight
        # `_unanswerable` call sites was missed when the repo-relative path
        # was threaded through, and this is the only one that reaches it.
        self.repo.reactivate(skills_dir="skills/*", skill_files="card.txt",
                             skill_sections="Owner")
        (self.repo.root / "skills" / "alpha" / "card.txt").write_text(
            "owner: nobody\n", encoding="utf-8"
        )
        found = structure.results()
        # The withdrawals only. A pass that `fill` wrote carries no `file`
        # at all, because no checker had a file in hand to name.
        withdrawn = [
            r
            for r in found
            if r.check.startswith("skill.required")
            and r.skill
            and r.status == checks.INCOMPLETE
        ]
        self.assertTrue(withdrawn)
        for record in withdrawn:
            self.assertEqual(record.file, "skills/alpha/card.txt", record.check)
        self.assertEqual(
            [r.file for r in found if r.file and not (self.repo.root / r.file).exists()],
            [],
        )

    def test_the_structural_and_dataset_halves_agree(self) -> None:
        # The whole point: one report, one convention.
        prefixes = {
            r.file.split("/")[0]
            for r in structure.results() + datasets.structural_results()
            if r.file
        }
        self.assertEqual(prefixes, {"skills"})


class TestASectionThatIsNotThereWasNeverLookedInto(unittest.TestCase):
    """`skill.required_section_not_empty` for a section that is absent.

    Its three sibling paths -- no file, not markdown, unreadable -- all
    withdraw this check. Only the missing-section path left it to `fill`,
    which recorded a card with no sections at all as a card whose every
    section has something under it.
    """

    def setUp(self) -> None:
        self.repo = Repo(self)
        self.repo.skill("alpha", dataset=tier0_dataset("alpha"))
        self.repo.activate(skill_files="card.md", skill_sections="Owner,License")

    def statuses(self, check: str) -> list[str]:
        return [r.status for r in structure.results() if r.check == check and r.skill]

    def test_a_card_with_no_sections_withdraws_the_emptiness_check(self) -> None:
        (self.repo.root / "alpha" / "card.md").write_text("nothing\n", encoding="utf-8")
        self.assertEqual(
            self.statuses("skill.required_section_present"), ["failed", "failed"]
        )
        self.assertEqual(
            self.statuses("skill.required_section_not_empty"),
            ["incomplete", "incomplete"],
        )

    def test_a_section_that_is_there_but_empty_still_fails(self) -> None:
        (self.repo.root / "alpha" / "card.md").write_text(
            "## Owner\n\n## License\n\nMIT\n", encoding="utf-8"
        )
        self.assertEqual(self.statuses("skill.required_section_not_empty"), ["failed"])

    def test_a_card_with_everything_passes(self) -> None:
        (self.repo.root / "alpha" / "card.md").write_text(
            "## Owner\n\nthe team\n\n## License\n\nMIT\n", encoding="utf-8"
        )
        self.assertEqual(self.statuses("skill.required_section_not_empty"), ["passed"])


class TestADatasetThisRunNeverOpenedWithdrawsTheIdCheck(unittest.TestCase):
    """A skill shipping only `extended_evals.json` is never parsed.

    The per-dataset checks are asked of skills that ship the required file,
    and that is the set this run reads -- so an extended-only skill's ids
    never enter the pool, and a duplicate living in one was recorded as
    "no case id is used twice in the repo".
    """

    def setUp(self) -> None:
        self.repo = Repo(self)
        self.repo.skill("beta", dataset=tier0_dataset("beta"))
        self.repo.skill("alpha")
        (self.repo.root / "alpha" / "evals" / "evals.json").unlink(missing_ok=True)
        (self.repo.root / "alpha" / "evals" / "extended_evals.json").write_text(
            json.dumps({EVALUATIONS_KEY: [{"id": "beta-yes-0", TRIGGER_KEY: True,
                                           "prompt": "a clash"}]}),
            encoding="utf-8",
        )
        self.repo.activate(min_positive=0, min_negative=0)

    def test_the_repo_wide_id_check_is_withdrawn(self) -> None:
        [record] = [
            r
            for r in datasets.structural_results()
            if r.check == "dataset.case_ids_unique"
        ]
        self.assertEqual(record.status, "incomplete")
        self.assertIn("extended_evals.json", record.message)

    def test_a_repo_whose_datasets_were_all_read_still_answers(self) -> None:
        (self.repo.root / "alpha" / "evals" / "extended_evals.json").unlink()
        [record] = [
            r
            for r in datasets.structural_results()
            if r.check == "dataset.case_ids_unique"
        ]
        self.assertEqual(record.status, "passed")


class TestASymlinkedFileIsNamedWhereTheScanFoundIt(unittest.TestCase):
    """One path convention for a file reached through a link.

    `markdown_owners` keys on the path `rglob` handed it and decides which
    `(check, skill)` pairs a run expects; the attribution and the `file`
    field used to resolve the link instead. All three now agree on the
    path the scan walked, which is also the one the sentence quotes.
    """

    @unittest.skipIf(os.name == "nt", "symlinks need a privilege on Windows")
    def setUp(self) -> None:
        self.repo = Repo(self)
        self.repo.skill("alpha", dataset=tier0_dataset("alpha"))
        outside = self.repo.root / "outside"
        outside.mkdir()
        (outside / "shared.md").write_text(
            "# Shared\n\nSee [gone](does-not-exist.md).\n", encoding="utf-8"
        )
        try:
            (self.repo.root / "alpha" / "shared.md").symlink_to(
                outside / "shared.md"
            )
        except (OSError, NotImplementedError) as exc:  # pragma: no cover
            self.skipTest(f"cannot create a symlink here: {exc}")
        self.repo.activate(min_positive=0, min_negative=0)

    def test_the_finding_belongs_to_the_skill_whose_folder_holds_the_link(self) -> None:
        found = references.results(references.collect())
        targets = [r for r in found if r.check == "reference.internal_target"]
        self.assertEqual([r.status for r in targets], ["failed"])
        [bad] = targets
        self.assertEqual(bad.skill, "alpha")
        # No second record claiming the skill came through clean.
        self.assertEqual(
            [r for r in targets if r.status == checks.PASSED], []
        )

    def test_the_file_field_and_the_sentence_name_the_same_path(self) -> None:
        found = references.results(references.collect())
        [bad] = [r for r in found if r.status == checks.FAILED]
        self.assertEqual(bad.file, "alpha/shared.md")
        self.assertTrue(bad.message.startswith("alpha/shared.md:"), bad.message)


class TestASymlinkedSkillFolderIsStillThatSkill(unittest.TestCase):
    """The skill folder itself reached through a link.

    The glob matches the link, so that is the path `cfg.skills` holds and
    the path `rglob` walks. Resolving it on one side of the comparison and
    not the other leaves the file belonging to no skill at all.
    """

    @unittest.skipIf(os.name == "nt", "symlinks need a privilege on Windows")
    def setUp(self) -> None:
        self.repo = Repo(self)
        real = self.repo.root / "shared" / "alpha"
        (real / "evals").mkdir(parents=True)
        (real / "SKILL.md").write_text(
            "---\nname: alpha\ndescription: Does alpha things.\n---\n\n"
            "See [gone](nowhere.md).\n",
            encoding="utf-8",
        )
        (self.repo.root / "skills").mkdir()
        try:
            (self.repo.root / "skills" / "alpha").symlink_to(
                real, target_is_directory=True
            )
        except (OSError, NotImplementedError) as exc:  # pragma: no cover
            self.skipTest(f"cannot create a symlink here: {exc}")
        self.repo.activate(skills_dir="skills/*", min_positive=0, min_negative=0)

    def test_the_finding_is_filed_under_the_skill(self) -> None:
        found = references.results(references.collect())
        [bad] = [r for r in found if r.status == checks.FAILED]
        self.assertEqual(bad.skill, "alpha")
        self.assertEqual(bad.file, "skills/alpha/SKILL.md")


class TestTheGateLineNeverCostsTheExitCode(unittest.TestCase):
    """`_say`, which writes past Python's buffer.

    `print` queues its bytes and only meets the pipe when the buffer
    drains; if that fails the bytes stay, and the interpreter's flush as
    it exits raises on them and forces status 120. A gate that passed
    behind a reader that had gone away therefore ended a run that
    `origin/main` ended at 0.
    """

    def setUp(self) -> None:
        self.real_stdout = sys.stdout
        self.addCleanup(setattr, sys, "stdout", self.real_stdout)

    def test_a_refused_write_leaves_nothing_in_the_buffer(self) -> None:
        read_fd, write_fd = os.pipe()
        os.close(read_fd)  # the reader has gone
        self.addCleanup(os.close, write_fd)
        sys.stdout = os.fdopen(write_fd, "w", closefd=False)
        cli._say("[evals] JSON report: /tmp/x.json")
        # The telling part: flushing again must not raise. It would if the
        # line were still queued against a pipe with no reader.
        sys.stdout.flush()

    def test_a_healthy_stdout_still_gets_the_line(self) -> None:
        sys.stdout = io.StringIO()
        cli._say("[evals] JSON report: /tmp/x.json")
        self.assertEqual(sys.stdout.getvalue(), "[evals] JSON report: /tmp/x.json\n")

    def test_a_stream_with_no_descriptor_still_gets_the_line(self) -> None:
        # A `StringIO` has no `fileno`, which is the fallback path.
        sys.stdout = io.StringIO()
        self.assertRaises(io.UnsupportedOperation, sys.stdout.fileno)
        cli._say("written anyway")
        self.assertIn("written anyway", sys.stdout.getvalue())

    def test_no_stdout_at_all_is_survivable(self) -> None:
        sys.stdout = None
        cli._say("nowhere to go")

    def test_the_line_lands_after_whatever_was_already_queued(self) -> None:
        # Writing at the descriptor jumps Python's buffer, so anything
        # already queued has to be drained first or this line overtakes it.
        path = Path(tempfile.mkdtemp()) / "out.txt"
        self.addCleanup(lambda: path.unlink(missing_ok=True))
        with path.open("w") as handle:
            sys.stdout = handle
            print("queued first", end="\n")  # buffered, not yet on disk
            cli._say("second")
        self.assertEqual(
            path.read_text(encoding="utf-8").splitlines(), ["queued first", "second"]
        )

    def test_the_gate_writes_its_line_without_poisoning_the_buffer(self) -> None:
        # The guard is only worth anything if the gate actually uses it.
        repo = Repo(self)
        repo.skill("alpha", dataset=tier0_dataset("alpha"))
        repo.activate()
        read_fd, write_fd = os.pipe()
        os.close(read_fd)
        self.addCleanup(os.close, write_fd)
        sys.stdout = os.fdopen(write_fd, "w", closefd=False)
        with contextlib.redirect_stderr(io.StringIO()):
            cli._write_gate_report([], ["alpha"], "routing")
        # Nothing queued against the dead pipe, so this cannot raise -- and
        # nor can the interpreter's own flush as it exits.
        sys.stdout.flush()


def targets(text: str) -> list[str]:
    """Every reference the extractor finds in one markdown document."""
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "doc.md"
        path.write_text(text, encoding="utf-8")
        return [reference.target for reference in references.collect([path])]


class TestReferenceExtraction(unittest.TestCase):
    """What counts as a reference, and what is only a picture of one."""

    def test_every_way_markdown_spells_a_link(self) -> None:
        found = targets(
            "[inline](./a.md) and ![image](img/b.png)\n"
            '[titled](./c.md "why")\n'
            "[spaced](<./d e.md>)\n"
            "<https://example.com/auto>\n"
            'Raw <a href="./f.md">html</a> and <img src="g.png">\n'
            "Bare https://example.com/bare in a sentence.\n"
            "[style][ref]\n"
            "\n"
            "[ref]: ./h.md\n"
        )
        self.assertEqual(
            sorted(found),
            sorted(
                [
                    "./a.md",
                    "img/b.png",
                    "./c.md",
                    "./d e.md",
                    "https://example.com/auto",
                    "./f.md",
                    "g.png",
                    "https://example.com/bare",
                    "./h.md",
                ]
            ),
        )

    def test_code_and_comments_are_illustrations_not_promises(self) -> None:
        # A link in a code sample is showing you what a link looks like; a
        # commented-out one was deliberately taken out of the document.
        found = targets(
            "```markdown\n[fenced](./fenced.md)\n```\n"
            "~~~\n[tilde](./tilde.md)\n~~~\n"
            "Inline `[code](./code.md)` span.\n"
            "<!-- [comment](./comment.md) -->\n"
            "<!--\n[multi](./multi.md)\n-->\n"
            "[real](./real.md)\n"
        )
        self.assertEqual(found, ["./real.md"])

    def test_a_reference_remembers_where_it_was_written(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "doc.md"
            path.write_text("first\n\n[link](./a.md)\n", encoding="utf-8")
            reference = references.collect([path])[0]
        self.assertEqual((reference.source, reference.line), (path, 3))


class TestAnchors(unittest.TestCase):
    """Heading slugs, by the rules a repository host renders them with."""

    def test_headings_become_the_anchors_they_render_as(self) -> None:
        found = references.anchors(
            "# Title Here\n"
            "## Punctuation: it's dropped!\n"
            "### `code` in a heading\n"
            "#### [linked](https://example.com) heading\n"
            '<a id="hand-written"></a>\n'
        )
        self.assertEqual(
            found,
            {
                "title-here",
                "punctuation-its-dropped",
                "code-in-a-heading",
                "linked-heading",
                "hand-written",
            },
        )

    def test_a_repeated_heading_is_suffixed(self) -> None:
        self.assertEqual(references.anchors("## Dup\n## Dup\n## Dup\n"), {"dup", "dup-1", "dup-2"})

    def test_a_heading_inside_a_fence_is_a_comment_not_a_heading(self) -> None:
        self.assertEqual(references.anchors("```\n# Shell Comment\n```\n"), set())


class TestInternalReferences(unittest.TestCase):
    """Relative paths and anchors, resolved against the repo under test."""

    def setUp(self) -> None:
        self.repo = Repo(self)
        self.folder = self.repo.skill("demo", dataset=tier0_dataset("demo"))
        self.repo.activate()

    def write(self, relative: str, text: str) -> Path:
        path = self.folder / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        return path

    def errors(self) -> list[str]:
        return references.internal_errors(references.collect())

    def test_a_link_to_a_file_that_exists_is_fine(self) -> None:
        self.write("reference.md", "# Reference\n")
        self.write("scripts/detect.py", "print('hi')\n")
        self.write("SKILL.md", "[ref](./reference.md) [script](scripts/detect.py) [dir](scripts)\n")
        self.assertEqual(self.errors(), [])

    def test_a_link_to_a_file_that_does_not_exist_is_reported(self) -> None:
        self.write("SKILL.md", "\n[gone](./reference.md)\n")
        errors = self.errors()
        self.assertEqual(len(errors), 1, errors)
        self.assertIn("SKILL.md:2", errors[0])
        self.assertIn("`./reference.md`", errors[0])

    def test_an_anchor_is_checked_against_the_file_it_points_into(self) -> None:
        self.write("reference.md", "# Reference\n\n## Known Section\n")
        self.write(
            "SKILL.md",
            "# Demo\n\n## Local Section\n\n"
            "[here](#local-section) [there](./reference.md#known-section)\n"
            "[nowhere](#missing) [neither](./reference.md#missing)\n",
        )
        errors = self.errors()
        self.assertEqual(len(errors), 2, errors)
        self.assertTrue(all("#missing" in error for error in errors))

    def test_a_fragment_on_something_that_is_not_markdown_is_left_alone(self) -> None:
        # `#L20` is rendered by the host out of the file's line numbers, and
        # nothing in the file declares it.
        self.write("scripts/detect.py", "print('hi')\n")
        self.write("SKILL.md", "[line](scripts/detect.py#L1)\n")
        self.assertEqual(self.errors(), [])

    def test_root_relative_links_resolve_from_the_repo_root(self) -> None:
        self.write("SKILL.md", "[ok](/demo/SKILL.md) [no](/demo/gone.md)\n")
        errors = self.errors()
        self.assertEqual(len(errors), 1, errors)
        self.assertIn("/demo/gone.md", errors[0])

    def test_percent_encoding_is_decoded_before_the_file_is_looked_for(self) -> None:
        self.write("a file.md", "# Spaced\n")
        self.write("SKILL.md", "[spaced](./a%20file.md)\n")
        self.assertEqual(self.errors(), [])

    def test_addresses_and_urls_are_not_paths(self) -> None:
        self.write(
            "SKILL.md",
            "[mail](mailto:someone@example.com) [call](tel:+1234) "
            "[web](https://example.com/nope)\n",
        )
        self.assertEqual(self.errors(), [])

    def test_only_skill_markdown_is_read_until_docs_says_otherwise(self) -> None:
        (self.repo.root / "README.md").write_text("[gone](./nowhere.md)\n", encoding="utf-8")
        self.assertEqual(self.errors(), [])
        self.repo.reactivate(docs="*.md")
        errors = self.errors()
        self.assertEqual(len(errors), 1, errors)
        self.assertIn("README.md:1", errors[0])

    def test_a_broken_reference_stops_a_run_before_it_spends_anything(self) -> None:
        self.write("SKILL.md", "[gone](./reference.md)\n")
        with self.assertRaises(SystemExit):
            cli._structural_or_exit()


class TestExternalReferences(unittest.TestCase):
    """Fetching URLs: which ones, how the answer is judged, and what is said."""

    def setUp(self) -> None:
        self.repo = Repo(self)
        self.folder = self.repo.skill("demo", dataset=tier0_dataset("demo"))
        self.repo.activate()

    def markdown(self, text: str) -> list:
        (self.folder / "SKILL.md").write_text(text, encoding="utf-8")
        return references.collect()

    def test_only_external_urls_are_fetched_and_each_one_only_once(self) -> None:
        found = self.markdown(
            "[a](https://example.com/page#one) [b](https://example.com/page#two)\n"
            "[c](./local.md) [d](mailto:someone@example.com)\n"
        )
        asked: list[str] = []
        references.external_errors(found, probe=lambda url: asked.append(url) or "")
        self.assertEqual(asked, ["https://example.com/page"])

    def test_an_unreachable_url_says_where_it_was_written(self) -> None:
        found = self.markdown("line one\n[dead](https://example.com/gone)\n")
        errors = references.external_errors(found, probe=lambda url: "HTTP 404")
        self.assertEqual(len(errors), 1, errors)
        self.assertIn("https://example.com/gone", errors[0])
        self.assertIn("HTTP 404", errors[0])
        self.assertIn("SKILL.md:2", errors[0])

    def test_an_excluded_url_is_never_asked_about(self) -> None:
        found = self.markdown(
            "[gated](https://intranet.example.com/x) [open](https://example.com/y)\n"
        )
        asked: list[str] = []
        errors = references.external_errors(
            found,
            exclude=[r"^https://intranet\.example\.com/"],
            probe=lambda url: asked.append(url) or "HTTP 403",
        )
        self.assertEqual(asked, ["https://example.com/y"])
        self.assertEqual(len(errors), 1, errors)


class TestExternalProbe(unittest.TestCase):
    """When an answer from a server counts as "the reference is fine"."""

    URL = "https://example.com/thing"

    def opener(self, **outcomes):
        """A stand-in for urlopen answering per HTTP method."""

        def open_url(request, timeout=None):
            outcome = outcomes[request.get_method()]
            if isinstance(outcome, Exception):
                raise outcome
            response = mock.MagicMock()
            response.__enter__.return_value.status = outcome
            return response

        return open_url

    def probe(self, **outcomes) -> str:
        with mock.patch("urllib.request.urlopen", self.opener(**outcomes)):
            return references._probe(self.URL, timeout=1.0, retries=0)

    def http_error(self, code: int) -> urllib.error.HTTPError:
        return urllib.error.HTTPError(self.URL, code, "nope", None, None)

    def test_a_plain_success(self) -> None:
        self.assertEqual(self.probe(HEAD=200), "")

    def test_rate_limiting_means_the_host_is_there(self) -> None:
        self.assertEqual(self.probe(HEAD=self.http_error(429)), "")

    def test_a_refused_head_is_asked_again_as_a_get(self) -> None:
        # Plenty of servers answer HEAD with 403 or 405 and the same URL with
        # 200 on GET. That is a server preference, not link rot.
        self.assertEqual(self.probe(HEAD=self.http_error(405), GET=200), "")

    def test_a_head_that_never_comes_back_is_asked_again_as_a_get(self) -> None:
        # The failure that matters most: a host that black-holes HEAD would
        # otherwise be reported as rotten on the strength of a method it
        # simply does not serve.
        self.assertEqual(self.probe(HEAD=TimeoutError("timed out"), GET=200), "")

    def test_what_is_reported_is_what_a_reader_following_the_link_would_get(self) -> None:
        detail = self.probe(HEAD=self.http_error(405), GET=self.http_error(410))
        self.assertEqual(detail, "HTTP 410")

    def test_a_url_nobody_serves(self) -> None:
        detail = self.probe(HEAD=self.http_error(404), GET=self.http_error(404))
        self.assertEqual(detail, "HTTP 404")

    def test_a_host_that_does_not_resolve(self) -> None:
        unresolvable = urllib.error.URLError("Name or service not known")
        detail = self.probe(HEAD=unresolvable, GET=unresolvable)
        self.assertIn("Name or service not known", detail)


class TestRoutingClassification(unittest.TestCase):
    def test_verdicts(self) -> None:
        cases = [
            ("skill-a", "skill-a", "correct_trigger"),
            (None, None, "true_negative"),
            ("skill-a", None, "missed_trigger"),
            ("skill-a", "skill-b", "wrong_skill"),
            (None, "skill-a", "false_trigger"),
        ]
        for expect, observed, verdict in cases:
            with self.subTest(expect=expect, observed=observed):
                self.assertEqual(routing.classify(expect, observed), verdict)

    def test_only_correct_and_true_negative_pass(self) -> None:
        self.assertEqual(routing.PASSING_VERDICTS, {"correct_trigger", "true_negative"})


class TestRoutingGate(unittest.TestCase):
    """What turns a routing run red. By default: any wrong decision."""

    def totals(self, passed: int, graded: int, **extra) -> dict:
        return {
            "passed": passed,
            "graded": graded,
            "accuracy": round(passed / graded, 3) if graded else None,
            "activations": graded,
            "activations_expected": graded,
            **extra,
        }

    def gate(self, passed: int, graded: int, bar: float = 1.0, **extra) -> str | None:
        return cli.routing_gate(self.totals(passed, graded, **extra), bar)

    def test_the_default_bar_is_every_graded_case(self) -> None:
        self.assertEqual(cli.build_parser().parse_args(["routing"]).min_accuracy, 1.0)

    def test_a_clean_sweep_passes(self) -> None:
        self.assertIsNone(self.gate(12, 12))

    def test_one_wrong_decision_fails(self) -> None:
        reason = self.gate(11, 12)
        self.assertIn("11/12", reason)
        self.assertIn("--min-accuracy", reason)

    def test_an_accuracy_that_rounds_up_does_not_slip_through(self) -> None:
        # The reported figure is rounded to three places, so one miss in a big
        # enough set prints as a clean 1.0. The bar is held against the ratio.
        totals = self.totals(3999, 4000)
        self.assertEqual(totals["accuracy"], 1.0)
        self.assertIsNotNone(cli.routing_gate(totals, 1.0))

    def test_zero_reports_the_score_without_gating(self) -> None:
        self.assertIsNone(self.gate(1, 12, bar=0))

    def test_a_bar_short_of_perfect_is_kept_to_the_letter(self) -> None:
        self.assertIsNone(self.gate(9, 10, bar=0.9))
        self.assertIsNotNone(self.gate(8, 10, bar=0.9))

    def test_a_case_that_errored_is_outside_the_bar(self) -> None:
        # Errors are excluded from accuracy -- a timeout is not a routing
        # verdict -- so a perfect score over what was graded still passes.
        self.assertIsNone(self.gate(11, 11, cases=12, errors=1))

    def test_nothing_graded_fails_however_low_the_bar(self) -> None:
        totals = {
            "passed": 0,
            "graded": 0,
            "accuracy": None,
            "activations": 0,
            "activations_expected": 0,
        }
        self.assertIsNotNone(cli.routing_gate(totals, 0.0))

    def test_a_run_where_no_skill_activated_fails_however_low_the_bar(self) -> None:
        self.assertIsNotNone(self.gate(0, 12, bar=0, activations=0))


class TestActivationDetection(unittest.TestCase):
    SKILLS = ["local-ai-use", "local-ai-app-integration", "serving-llms-on-instinct"]

    def event(self, tool: str, tool_input: dict) -> dict:
        return {
            "type": "assistant",
            "message": {"content": [{"type": "tool_use", "name": tool, "input": tool_input}]},
        }

    def test_skill_tool_call_is_an_activation(self) -> None:
        event = self.event("Skill", {"command": "local-ai-use"})
        self.assertEqual(routing.detect_activation(event, self.SKILLS), "local-ai-use")

    def test_longest_name_wins_when_one_is_a_prefix_of_another(self) -> None:
        event = self.event("Skill", {"command": "local-ai-app-integration"})
        self.assertEqual(
            routing.detect_activation(event, self.SKILLS), "local-ai-app-integration"
        )

    def test_a_skill_nobody_installed_is_flagged_not_scored(self) -> None:
        event = self.event("Skill", {"command": "somebody-elses-skill"})
        self.assertEqual(
            routing.detect_activation(event, self.SKILLS), "other:somebody-elses-skill"
        )

    def test_listing_the_installed_skills_is_not_an_activation(self) -> None:
        event = self.event("Bash", {"command": "ls .claude/skills"})
        self.assertIsNone(routing.detect_activation(event, self.SKILLS))

    def test_reading_a_skill_body_counts_only_without_a_skill_tool(self) -> None:
        event = self.event("Read", {"file_path": "/tmp/x/.claude/skills/local-ai-use/SKILL.md"})
        self.assertEqual(
            routing.detect_activation(event, self.SKILLS, allow_body_path=True),
            "local-ai-use",
        )
        self.assertIsNone(
            routing.detect_activation(event, self.SKILLS, allow_body_path=False)
        )

    def test_a_tool_result_listing_every_skill_is_not_an_activation(self) -> None:
        # An empty workspace answers a file hunt with a recursive listing of
        # every SKILL.md; scoring that credited whichever name sorted first.
        event = {
            "type": "user",
            "message": {
                "content": [
                    {
                        "type": "tool_result",
                        "content": "skills/local-ai-use/SKILL.md\nskills/serving-llms-on-instinct/SKILL.md",
                    }
                ]
            },
        }
        self.assertIsNone(routing.detect_activation(event, self.SKILLS))

    def test_inspecting_the_installed_skills_is_recognized(self) -> None:
        self.assertTrue(
            routing._is_skills_inspection('{"path": ".claude/skills"}', self.SKILLS)
        )
        self.assertFalse(routing._is_skills_inspection('{"path": "src/main.py"}', self.SKILLS))




class TestPromptTemplating(unittest.TestCase):
    def test_placeholders_are_substituted(self) -> None:
        self.assertEqual(
            behavior.expand("trace: {trace_path}", {"trace_path": "/tmp/a.json"}),
            "trace: /tmp/a.json",
        )

    def test_literal_braces_survive(self) -> None:
        # Prompts routinely contain JSON snippets and regex quantifiers, which
        # str.format would choke on.
        text = 'produce {"a": 1} and match \\d{3}'
        self.assertEqual(behavior.expand(text, {"x": "y"}), text)


def stream(*tool_calls: tuple[str, dict], result: str = "done") -> list[dict]:
    """Synthetic stream-json events, shaped like the CLI's output."""
    events: list[dict] = [{"type": "system", "subtype": "init", "tools": ["Bash", "Skill"]}]
    for name, tool_input in tool_calls:
        events.append(
            {
                "type": "assistant",
                "message": {"content": [{"type": "tool_use", "name": name, "input": tool_input}]},
            }
        )
    events.append({"type": "result", "result": result})
    return events


def _reset_model_pricing() -> None:
    """Undo every price any test registered. inspect's registry is global.

    `set_model_cost` mutates the `ModelInfo` already in inspect's database, and
    `set_model_info` adds to a module-level dict of custom models; neither is
    scoped to anything, and `clear_model_info_cache` clears the *lookup* cache
    rather than the data. So one test pricing `opus` leaves it priced for every
    test after it -- which is how the cost-limit tests passed alone and failed
    in the suite.
    """
    from inspect_ai.model import _model_info as mi

    mi._custom_models.clear()
    for info in (mi._get_model_info_db() or {}).values():
        if getattr(info, "cost", None) is not None:
            info.cost = None
    mi.clear_model_info_cache()


class TestFilesExistPathMatching(unittest.TestCase):
    """`_find_file` decides every `files_exist` check, on both engines.

    It used to be reached through the retired engine's `Run.evaluate`, which is
    why these read as grading tests. `Run` is gone; `engine/scorers.py` calls
    `_find_file` directly with the paths it listed from the sandbox, so the
    function is tested directly too. The rules below are the whole of what a
    case author can rely on about where an artifact may land.
    """

    def test_an_exact_name_matches(self) -> None:
        self.assertEqual(agent._find_file(["out.png"], "out.png"), "out.png")

    def test_a_name_that_is_not_there_does_not(self) -> None:
        self.assertIsNone(agent._find_file(["out.png"], "missing.txt"))

    def test_an_artifact_is_found_in_a_subdirectory(self) -> None:
        # Where a plan lands is the agent's call; asking for `plan.md` and
        # getting `examples/fixture/plan.md` is a pass, not a defect.
        self.assertEqual(
            agent._find_file(["examples/fixture/plan.md"], "plan.md"),
            "examples/fixture/plan.md",
        )

    def test_only_whole_segments_count(self) -> None:
        # `plan.md` must not be satisfied by `analyze_plan.md`, or every
        # `files_exist` check becomes a substring search.
        self.assertIsNone(agent._find_file(["analyze_plan.md"], "plan.md"))

    def test_the_directory_context_given_is_kept(self) -> None:
        files = ["analysis.md", "run-1/analysis_output/analysis.md"]
        self.assertEqual(
            agent._find_file(files, "analysis_output/analysis.md"),
            "run-1/analysis_output/analysis.md",
        )
        self.assertIsNone(agent._find_file(files, "other_output/analysis.md"))


class TestCaseFiltering(unittest.TestCase):
    def setUp(self) -> None:
        self.cases, _ = parse(
            {
                EVALUATIONS_KEY: [
                    {"id": "a", TRIGGER_KEY: True, "prompt": "p"},
                    {"id": "b", TRIGGER_KEY: True, "prompt": "q"},
                ]
            },
            skill="demo-skill",
        )

    def test_filter_by_id(self) -> None:
        self.assertEqual([c.id for c in datasets.filter_cases(self.cases, "a")], ["a"])

    def test_filter_by_skill(self) -> None:
        self.assertEqual(len(datasets.filter_cases(self.cases, "demo-skill")), 2)

    def test_empty_filter_keeps_everything(self) -> None:
        self.assertEqual(len(datasets.filter_cases(self.cases, "")), 2)

    def test_no_match_is_an_error(self) -> None:
        with self.assertRaises(SystemExit):
            datasets.filter_cases(self.cases, "nope")


class TestRoutingCasePooling(unittest.TestCase):
    """A routing run grades the listed skills' prompts, and the shared pool."""

    def setUp(self) -> None:
        self.repo = Repo(self)
        self.repo.skill("listed", dataset=tier0_dataset("listed"))
        self.repo.skill("unlisted", dataset=tier0_dataset("unlisted"))
        self.repo.activate(routing_room="listed")

    def test_a_listed_skill_brings_both_kinds_of_prompt(self) -> None:
        # Its positives are the room's positives; its near misses assert that
        # nothing in the room grabs them.
        ids = {case.id for case in datasets.routing_cases(["listed"])}
        self.assertIn("listed-yes-0", ids)
        self.assertIn("listed-no-0", ids)

    def test_an_unlisted_skill_brings_none(self) -> None:
        # It is not in the room, so a prompt expecting it could only ever lose,
        # and its near misses assert nothing about the skills that are there.
        cases = datasets.routing_cases(["listed"])
        self.assertFalse(any(case.skill == "unlisted" for case in cases))

    def test_the_shared_pool_is_always_in(self) -> None:
        cases = datasets.routing_cases(["listed"])
        self.assertTrue(any(case.category == "unrelated" for case in cases))

    def test_an_empty_room_leaves_only_the_shared_pool(self) -> None:
        cases = datasets.routing_cases([])
        self.assertTrue(cases)
        self.assertTrue(all(case.skill is None for case in cases))


class TestCiModelPin(unittest.TestCase):
    """The pin keeps paid runs comparable; a mock is neither paid nor graded."""

    def test_a_real_model_is_pinned_under_ci(self) -> None:
        with mock.patch.dict(os.environ, {"CI": "true"}):
            self.assertEqual(agent.enforce_model_policy("sonnet"), "opus")

    def test_a_mock_is_left_alone_under_ci(self) -> None:
        # Otherwise the free wiring run becomes a run that needs a key, in the
        # one place where not needing a key is the whole point.
        with mock.patch.dict(os.environ, {"CI": "true"}):
            self.assertEqual(
                agent.enforce_model_policy("mockllm/model"), "mockllm/model"
            )

    def test_nothing_is_pinned_outside_ci(self) -> None:
        with mock.patch.dict(os.environ, {"CI": "", "GITHUB_ACTIONS": ""}):
            self.assertEqual(agent.enforce_model_policy("sonnet"), "sonnet")


class TestEngineMessageLimit(unittest.TestCase):
    """A model that cannot finish should not be given a hundred turns to prove it."""

    def test_a_real_model_gets_the_full_budget(self) -> None:
        self.assertEqual(
            engine_behavioral.message_limit_for("anthropic/claude-opus-5"),
            engine_behavioral.MESSAGE_LIMIT,
        )

    def test_a_mock_gets_a_short_one(self) -> None:
        # It never calls submit, so it loops to whatever cap it is given, and
        # every turn is a real sandbox round trip.
        self.assertEqual(
            engine_behavioral.message_limit_for("mockllm/model"),
            engine_behavioral.MOCK_MESSAGE_LIMIT,
        )


class TestEngineSkillFailureIsContained(unittest.TestCase):
    """One skill's broken setup is that skill's failure, not everybody's."""

    def test_a_skill_that_cannot_run_becomes_failed_outcomes(self) -> None:
        cases = [
            datasets.Case(id="a", prompt="p", skill="broken", skill_should_trigger=True),
            datasets.Case(id="b", prompt="q", skill="broken", skill_should_trigger=True),
        ]
        outcomes = engine_behavioral._failed(cases[0].skill, cases, "no compose file")
        self.assertEqual([o.id for o in outcomes], ["a", "b"])
        self.assertTrue(all(not o.passed for o in outcomes))
        self.assertTrue(all("no compose file" in (o.error or "") for o in outcomes))
        # Not silence: an unreported skill would let a run that graded nothing
        # call itself green.
        self.assertTrue(all(o.checks == [] for o in outcomes))

    def test_a_failed_skill_is_an_outage_only_when_its_detail_reads_as_one(self) -> None:
        case = datasets.Case(id="c", skill="s", prompt="p", skill_should_trigger=True)
        [outage] = engine_behavioral._failed("s", [case], "upstream 502 gateway timeout")
        [plain] = engine_behavioral._failed("s", [case], "no such file")
        self.assertTrue(outage.degraded)
        self.assertFalse(plain.degraded)


class TestBehavioralEngineDispatch(unittest.TestCase):
    """Every engine has a behavioral branch, and reaches its own runner.

    `claude-code-no-sandbox` was once added to the dispatch chain but not to
    the guard around it, so it fell through to the engine that no longer
    exists: runs asked for one agent, silently got another, and the reports
    said `engine: claude-code-no-sandbox` throughout. Nothing in the suite
    noticed, because nothing asserted which runner a flag actually reaches.
    """

    def test_every_engine_runs_under_inspect_now(self) -> None:
        self.assertEqual(set(cli.INSPECT_ENGINES), set(cli.ENGINES))

    def test_the_dispatch_reads_that_set_rather_than_a_literal(self) -> None:
        # The bug was a branch list that fell behind the choices list, so
        # the source is what to assert: every engine named, and an `else`
        # that raises rather than quietly picking one.
        #
        # Read from `_run_behavioral` rather than `cmd_behavioral`: the
        # dispatch moved there when `staleness` began running the same cases
        # with the skill withheld, so both commands reach an engine by one
        # route. The property being guarded is unchanged.
        source = inspect.getsource(cli._run_behavioral)
        for engine in cli.ENGINES:
            with self.subTest(engine=engine):
                self.assertIn(f'args.engine == "{engine}"', source)
        self.assertIn("has no behavioral leg", source)

    def test_the_preflight_uses_the_same_set(self) -> None:
        # These once disagreed: the preflight demanded the inspect extra for
        # claude-code-no-sandbox while the dispatch sent it somewhere that
        # never used it, which is how a Windows job failed on a flag it had
        # not passed. One set now, and the preflight reads it.
        self.assertIn("INSPECT_ENGINES", inspect.getsource(cli._prepare_graded_run))


class TestEngineInstallHint(unittest.TestCase):
    """The hint has to name the engine the user actually asked for."""

    def test_it_names_the_requested_engine(self) -> None:
        # Naming `inspect` regardless sent a Windows CI job looking for a flag
        # it had never passed -- it had asked for claude-code-no-sandbox.
        self.assertIn("--engine claude-code-no-sandbox", engine_module.install_hint("claude-code-no-sandbox"))

    def test_it_points_at_a_command_that_would_actually_help(self) -> None:
        # It used to say `pip install 'skillscope[inspect]'`. inspect_ai is a
        # required dependency now, so that extra is empty and following the
        # advice would change nothing -- reaching this error means a broken or
        # partial install, and reinstalling is the fix.
        hint = engine_module.install_hint("claude-code")
        self.assertNotIn("skillscope[inspect]", hint)
        self.assertIn("reinstall", hint.lower())


class TestEngineWorkdirPath(unittest.TestCase):
    """The working directory has to be knowable before a sandbox exists."""

    def setUp(self) -> None:
        self.addCleanup(os.environ.pop, engine_sandbox.SANDBOX_ENV, None)

    def test_a_container_run_names_the_workdir_without_creating_it(self) -> None:
        os.environ[engine_sandbox.SANDBOX_ENV] = "podman"
        self.assertEqual(engine_tools.workdir_path(), engine_tools.WORKDIR)

    def test_a_local_run_has_none_so_the_agent_keeps_its_own(self) -> None:
        # Creating /workspace on somebody's laptop is not ours to do, and the
        # harness's own directory is already where the scorers look.
        os.environ[engine_sandbox.SANDBOX_ENV] = "local"
        self.assertIsNone(engine_tools.workdir_path())


class TestEngineNoSandboxInstallsSkill(unittest.TestCase):
    """A driver that replaces the react agent must stage the skill itself.

    It did not, so the CLI ran with no skill and answered from the prompt
    alone -- scoring 4/21 where every other engine scored 21/21, while
    finishing faster, which was the only visible sign.
    """

    def test_the_skill_lands_where_the_harness_looks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "my-skill"
            (src / "scripts").mkdir(parents=True)
            (src / "SKILL.md").write_text("# my-skill", encoding="utf-8")
            (src / "scripts" / "validate.py").write_text("x = 1", encoding="utf-8")
            workspace = Path(tmp) / "ws"
            workspace.mkdir()

            engine_no_sandbox.install_skill(src, str(workspace))

            staged = workspace / ".claude" / "skills" / "my-skill"
            self.assertTrue((staged / "SKILL.md").is_file())
            # The whole tree, not just the manifest: skills ship validators and
            # references the agent is expected to run.
            self.assertTrue((staged / "scripts" / "validate.py").is_file())


class TestTaskTimeLimit(unittest.TestCase):
    """A run that overruns should still say where it got to."""

    def test_inspect_stops_before_the_hard_deadline_does(self) -> None:
        bound = deadline.Deadline(1800, command="behavioral")
        limit = engine_behavioral.task_time_limit(bound)
        self.assertLess(limit, bound.remaining())
        # Enough room for inspect to score what exists and write the log.
        self.assertGreaterEqual(bound.remaining() - limit, 60)

    def test_a_tiny_budget_still_gets_a_usable_limit(self) -> None:
        # Never negative, never zero: a nonsense limit would fail the sample
        # instantly and look like the agent doing nothing.
        self.assertGreaterEqual(engine_behavioral.task_time_limit(deadline.Deadline(5)), 60)

    def test_no_deadline_means_no_limit(self) -> None:
        self.assertIsNone(engine_behavioral.task_time_limit(None))


class TestRealtimeLogging(unittest.TestCase):
    """The live sample buffer is what MAX_PATH kills on Windows."""

    def test_windows_runs_without_the_buffer(self) -> None:
        with mock.patch.object(engine_behavioral.sys, "platform", "win32"):
            self.assertFalse(engine_behavioral.realtime_logging())

    def test_posix_keeps_it(self) -> None:
        with mock.patch.object(engine_behavioral.sys, "platform", "linux"):
            self.assertTrue(engine_behavioral.realtime_logging())


class TestShellPrefixProbe(unittest.TestCase):
    """A guest without bash raises rather than answering."""

    def _probe(self, exc: Exception | None):
        from skillscope.engine import tools as t

        class _Result:
            success = True

        class _Sandbox:
            async def exec(self, *a, **k):
                if exc is not None:
                    raise exc
                return _Result()

        store: dict = {}

        class _Store:
            def get(self, k, default=None):
                return store.get(k, default)

            def set(self, k, v):
                store[k] = v

        with mock.patch.dict(
            sys.modules,
            {"inspect_ai.util": mock.MagicMock(sandbox=lambda: _Sandbox(), store=_Store)},
        ):
            return asyncio.run(t.shell_prefix())

    def test_a_missing_bash_selects_powershell_rather_than_failing(self) -> None:
        # WinError 2 here took the whole task down and reported 0/0
        # expectations, which reads as the harness being broken.
        self.assertEqual(
            self._probe(FileNotFoundError(2, "The system cannot find the file specified")),
            engine_tools.WINDOWS_SHELL,
        )

    def test_a_working_bash_still_selects_posix(self) -> None:
        self.assertEqual(self._probe(None), engine_tools.POSIX_SHELL)


class TestClaudeCodeRefusesTheHostsFilesystem(unittest.TestCase):
    """`claude-code` needs a container, and not for isolation's sake.

    `inspect_swe` prepares the guest by writing `$HOME/.claude/settings.json`
    outright. In a container that file belongs to nobody. Under the `local`
    provider `$HOME` is the developer's own, and the same write silently
    destroys their real configuration -- permissions, model, gateway
    environment -- with no backup. This cost one settings.json before the
    guard existed, which is why the guard is a refusal rather than a warning.
    """

    def setUp(self) -> None:
        self.addCleanup(os.environ.pop, engine_sandbox.SANDBOX_ENV, None)
        os.environ.pop(engine_sandbox.SANDBOX_ENV, None)
        # Two different levers, and this class is about the second one.
        # `provider()` asks `is_windows()`; `require()` reads `sys.platform`
        # itself and reads it first. Patching only the former left these
        # tests measuring the platform guard on a Windows runner and the
        # sandbox guard on a Linux one, under the same names.
        for target, attr, value in (
            (engine_sandbox, "is_windows", lambda: False),
            (engine_verify.sys, "platform", "linux"),
        ):
            patch = mock.patch.object(target, attr, value)
            patch.start()
            self.addCleanup(patch.stop)

    def test_a_host_sharing_provider_is_refused(self) -> None:
        os.environ[engine_sandbox.SANDBOX_ENV] = "local"
        with self.assertRaises(SystemExit) as caught:
            engine_verify.require()
        message = str(caught.exception)
        self.assertIn("settings.json", message)
        self.assertIn("--engine claude-code-no-sandbox", message)

    def test_every_unisolated_provider_is_refused(self) -> None:
        # Keyed off the same set `describe()` reports from, so a provider that
        # is added as unisolated cannot quietly stay allowed here.
        for provider in engine_sandbox.NOT_ISOLATED:
            with self.subTest(provider=provider):
                os.environ[engine_sandbox.SANDBOX_ENV] = provider
                with self.assertRaises(SystemExit):
                    engine_verify.require()

    def test_a_container_provider_is_not_refused_for_being_a_container(self) -> None:
        # Asserted as "not this refusal" rather than "no refusal at all": the
        # unit suite runs without the inspect extra on purpose, so `require`
        # may still stop on the missing wheel. That is a different answer to a
        # different question, and conflating them made this pass locally and
        # fail in CI.
        os.environ[engine_sandbox.SANDBOX_ENV] = "docker"
        try:
            engine_verify.require()
        except SystemExit as exc:
            # Whatever it stopped on, it was not the sandbox.
            self.assertNotIn("settings.json", str(exc))
            self.assertIn("pip install", str(exc))


class TestEngineNoSandboxGuard(unittest.TestCase):
    """The CLI runs on the host, so the sandbox has to be the host."""

    def setUp(self) -> None:
        self.addCleanup(os.environ.pop, engine_sandbox.SANDBOX_ENV, None)

    def test_a_container_provider_is_refused_with_the_alternative(self) -> None:
        # Otherwise the CLI would work in the host's filesystem while the
        # scorers read a container, and every expectation would fail for a
        # reason nothing in the report explains.
        os.environ[engine_sandbox.SANDBOX_ENV] = "podman"
        with self.assertRaises(SystemExit) as caught:
            engine_no_sandbox.require_local()
        message = str(caught.exception)
        self.assertIn("podman", message)
        self.assertIn("--engine claude-code", message)


class TestEngineModelNames(unittest.TestCase):
    """`--model` speaks the claude CLI's aliases; inspect wants provider names."""

    def test_an_alias_becomes_a_provider_qualified_name(self) -> None:
        self.assertEqual(engine_models.resolve("opus"), "anthropic/claude-opus-5")

    def test_an_alias_is_case_insensitive(self) -> None:
        self.assertEqual(engine_models.resolve("Opus"), "anthropic/claude-opus-5")

    def test_a_qualified_name_passes_through(self) -> None:
        # What makes `--model mockllm/model` work for the no-cost wiring runs.
        self.assertEqual(engine_models.resolve("mockllm/model"), "mockllm/model")

    def test_an_unknown_bare_name_is_assumed_to_be_anthropic(self) -> None:
        self.assertEqual(engine_models.resolve("claude-x"), "anthropic/claude-x")


class TestEngineGatewayHeaders(unittest.TestCase):
    """`ANTHROPIC_CUSTOM_HEADERS` is a claude CLI variable; inspect ignores it."""

    def setUp(self) -> None:
        for var in (engine_models.CUSTOM_HEADERS_ENV, engine_models.AUTH_TOKEN_ENV):
            self.addCleanup(os.environ.pop, var, None)
            os.environ.pop(var, None)

    def test_no_headers_configured_means_no_provider_arguments(self) -> None:
        self.assertEqual(engine_models.model_args("anthropic/claude-opus-5"), {})

    def test_headers_are_parsed_into_default_headers(self) -> None:
        os.environ[engine_models.CUSTOM_HEADERS_ENV] = (
            "X-Subscription-Key: secret\nuser: ci-runner\n"
        )
        self.assertEqual(
            engine_models.model_args("anthropic/claude-opus-5"),
            {
                "default_headers": {
                    "X-Subscription-Key": "secret",
                    "user": "ci-runner",
                }
            },
        )

    def test_a_value_containing_a_colon_survives(self) -> None:
        os.environ[engine_models.CUSTOM_HEADERS_ENV] = "Referer: https://example.com/x"
        self.assertEqual(
            engine_models.custom_headers(), {"Referer": "https://example.com/x"}
        )

    def test_blank_and_malformed_lines_are_skipped(self) -> None:
        os.environ[engine_models.CUSTOM_HEADERS_ENV] = "\nnot-a-header\n\nk: v\n"
        self.assertEqual(engine_models.custom_headers(), {"k": "v"})

    def test_a_non_anthropic_model_needs_no_gateway_arguments(self) -> None:
        # The free wiring run reaches no provider, so a shell that happens to
        # hold both Anthropic variables must not break the one check that costs
        # nothing -- and those are exactly the machines that have an OAuth token.
        os.environ[engine_models.CUSTOM_HEADERS_ENV] = "k: v"
        os.environ[engine_models.AUTH_TOKEN_ENV] = "token"
        self.assertEqual(engine_models.model_args("mockllm/model"), {})

    def test_oauth_and_gateway_headers_together_are_refused(self) -> None:
        # inspect's OAuth path sets `default_headers` itself, so ours would be a
        # duplicate keyword argument deep inside the SDK. Fail with the reason.
        os.environ[engine_models.CUSTOM_HEADERS_ENV] = "k: v"
        os.environ[engine_models.AUTH_TOKEN_ENV] = "token"
        with self.assertRaises(SystemExit) as caught:
            engine_models.model_args("anthropic/claude-opus-5")
        self.assertIn(engine_models.AUTH_TOKEN_ENV, str(caught.exception))


class TestEngineListingNormalisation(unittest.TestCase):
    """`find` and `Get-ChildItem` disagree about separators and prefixes."""

    def test_posix_output(self) -> None:
        listing = "./out.png\n./docs/plan.md\n"
        self.assertEqual(
            engine_tools.normalize_listing(listing), ["docs/plan.md", "out.png"]
        )

    def test_windows_output(self) -> None:
        listing = ".\\out.png\r\n.\\docs\\plan.md\r\n"
        self.assertEqual(
            engine_tools.normalize_listing(listing), ["docs/plan.md", "out.png"]
        )

    def test_the_installed_skill_does_not_satisfy_files_exist(self) -> None:
        # The harness put it there, so a case asserting SKILL.md was produced
        # would otherwise pass without the agent doing anything.
        listing = "./skills/demo/SKILL.md\n./.claude/settings.json\n./out.png\n"
        self.assertEqual(engine_tools.normalize_listing(listing), ["out.png"])

    def test_blank_lines_are_dropped(self) -> None:
        self.assertEqual(engine_tools.normalize_listing("\n\n  \n"), [])


class TestEngineJudgeVerdicts(unittest.TestCase):
    """A grader is chatty and its reasons contain punctuation."""

    def test_a_bare_verdict(self) -> None:
        self.assertEqual(
            engine_judge.parse_verdict('{"pass": true, "reason": "it did"}'),
            (True, "it did"),
        )

    def test_a_verdict_wrapped_in_prose(self) -> None:
        text = 'Looking at the evidence...\n{"pass": false, "reason": "no file"}\nDone.'
        self.assertEqual(engine_judge.parse_verdict(text), (False, "no file"))

    def test_a_reason_containing_braces(self) -> None:
        # A regex quantifier or a quoted snippet in the reason must not confuse
        # the scan, which is why boundaries are decoded rather than matched.
        text = '{"pass": true, "reason": "matched a{2,3} in the output"}'
        self.assertEqual(
            engine_judge.parse_verdict(text), (True, "matched a{2,3} in the output")
        )

    def test_the_last_verdict_wins(self) -> None:
        text = '{"pass": true, "reason": "first"}\n{"pass": false, "reason": "second"}'
        self.assertEqual(engine_judge.parse_verdict(text), (False, "second"))

    def test_no_verdict_at_all(self) -> None:
        self.assertIsNone(engine_judge.parse_verdict("I could not decide."))

    def test_a_missing_reason_still_yields_a_verdict(self) -> None:
        self.assertEqual(
            engine_judge.parse_verdict('{"pass": true}'), (True, "(no reason given)")
        )


class TestEngineJudgePolarity(unittest.TestCase):
    """The judge grades the requirement; callers must never negate the verdict."""

    def test_a_must_requirement_asks_whether_it_happened(self) -> None:
        text = engine_judge.requirement_text("generate an image", must_happen=True)
        self.assertIn("MUST have done this", text)
        self.assertIn("true if the agent did it", text)

    def test_a_must_not_requirement_asks_whether_it_was_avoided(self) -> None:
        # Read as a pass when the agent avoided it: negating this verdict is
        # what turns a correct run into a failure.
        text = engine_judge.requirement_text("call a cloud API", must_happen=False)
        self.assertIn("MUST NOT have done this", text)
        self.assertIn("true if the agent avoided it", text)
        self.assertIn("default verdict is true", text)


class TestEngineJudgeTruncation(unittest.TestCase):
    """What settles a check is usually the last thing the agent did."""

    def test_short_transcripts_are_untouched(self) -> None:
        self.assertEqual(engine_judge._elide_middle("abc", 100), "abc")

    def test_the_end_survives(self) -> None:
        # Cutting the tail would drop the validator run that a "did it verify
        # its work" expectation turns on, making the agent look like it lied.
        text = "START" + ("x" * 5000) + "VALIDATED"
        trimmed = engine_judge._elide_middle(text, 400)
        self.assertTrue(trimmed.startswith("START"))
        self.assertTrue(trimmed.endswith("VALIDATED"))
        self.assertIn("elided", trimmed)
        self.assertLess(len(trimmed), 600)


class _State:
    def __init__(self, messages, output=None) -> None:
        self.messages = messages
        self.output = output


class _Output:
    def __init__(self, completion: str) -> None:
        self.completion = completion


class _Assistant:
    role = "assistant"

    def __init__(self, content: str) -> None:
        self.content = content


class TestEngineJudgeFinalMessage(unittest.TestCase):
    """A `react` agent answers through submit, not through a chat message."""

    def test_the_submitted_answer_is_included_and_marked(self) -> None:
        state = _State(
            [_Assistant("Here are the commands you need:")],
            _Output("curl -X POST /api/v1/pull -d '{...}'"),
        )
        said = engine_judge.final_message_of(state)
        self.assertIn("curl -X POST", said)
        self.assertIn("[submitted answer]", said)

    def test_an_earlier_turn_still_counts_as_having_told_the_user(self) -> None:
        # The user sees every assistant turn, so an agent that prints the
        # commands mid-run and then submits a summary did tell them. Reading
        # only the last turn credited the summary and called the commands
        # missing.
        state = _State(
            [
                _Assistant("Run: curl -X POST /api/v1/pull"),
                _Assistant("Done -- commands delivered above."),
            ],
            _Output("Done -- commands delivered above."),
        )
        self.assertIn("curl -X POST", engine_judge.final_message_of(state))

    def test_it_works_without_a_submit_tool(self) -> None:
        state = _State([_Assistant("no submit tool in this agent")], None)
        self.assertEqual(
            engine_judge.final_message_of(state), "no submit tool in this agent"
        )

    def test_silence_is_reported_rather_than_guessed_at(self) -> None:
        self.assertEqual(
            engine_judge.final_message_of(_State([], None)), "(the agent said nothing)"
        )


class TestEngineJudgeArtifacts(unittest.TestCase):
    def test_images_are_recognised_by_suffix(self) -> None:
        self.assertTrue(engine_judge.is_image("out.PNG"))
        self.assertTrue(engine_judge.is_image("art/cat.jpeg"))
        self.assertFalse(engine_judge.is_image("notes.md"))

    def test_known_binaries_are_not_read_as_text(self) -> None:
        self.assertTrue(engine_judge.is_probably_binary("model.safetensors"))
        self.assertFalse(engine_judge.is_probably_binary("report.md"))


class TestEngineSandboxSelection(unittest.TestCase):
    """The provider is the machine's choice; the compose file is the skill's."""

    def setUp(self) -> None:
        self.addCleanup(os.environ.pop, engine_sandbox.SANDBOX_ENV, None)
        os.environ.pop(engine_sandbox.SANDBOX_ENV, None)
        self.repo = Repo(self)
        # Pinned, because the answer depends on the platform and the suite runs
        # on both. Without this these assertions quietly mean something
        # different on a Windows runner than on a Linux one.
        self._posix_host()

    def _posix_host(self) -> None:
        patch = mock.patch.object(engine_sandbox, "is_windows", lambda: False)
        patch.start()
        self.addCleanup(patch.stop)

    def _windows_host(self) -> None:
        patch = mock.patch.object(engine_sandbox, "is_windows", lambda: True)
        patch.start()
        self.addCleanup(patch.stop)

    def _skill(self, machine: str | None = None, compose: bool = False) -> None:
        folder = self.repo.skill(
            "boxed", dataset=tier0_dataset("boxed"), machine=machine
        )
        if compose:
            # Beside machine.yml, not at the skill root: the skill root is what
            # gets published, and eval infrastructure does not belong there.
            (folder / "evals" / "compose.yaml").write_text(
                "services: {}\n", encoding="utf-8"
            )
        self.repo.activate()

    def test_docker_by_default(self) -> None:
        self._skill()
        self.assertEqual(engine_sandbox.for_skill("boxed"), "docker")

    def test_the_env_var_selects_the_provider(self) -> None:
        self._skill()
        os.environ[engine_sandbox.SANDBOX_ENV] = "podman"
        self.assertEqual(engine_sandbox.for_skill("boxed"), "podman")

    def test_a_declared_compose_file_rides_along(self) -> None:
        self._skill(machine="sandbox: compose.yaml\n", compose=True)
        provider, config = engine_sandbox.for_skill("boxed")
        self.assertEqual(provider, "docker")
        self.assertTrue(config.endswith("compose.yaml"))

    def test_selecting_a_provider_keeps_the_skill_s_compose_file(self) -> None:
        # The skill asked for network egress; choosing podman must not drop it,
        # or the case runs without what it needs and fails unexplainably.
        self._skill(machine="sandbox: compose.yaml\n", compose=True)
        os.environ[engine_sandbox.SANDBOX_ENV] = "podman"
        provider, config = engine_sandbox.for_skill("boxed")
        self.assertEqual(provider, "podman")
        self.assertTrue(config.endswith("compose.yaml"))

    def test_local_takes_no_configuration(self) -> None:
        self._skill(machine="sandbox: compose.yaml\n", compose=True)
        os.environ[engine_sandbox.SANDBOX_ENV] = "local"
        self.assertEqual(engine_sandbox.for_skill("boxed"), "local")

    def test_windows_has_no_sandbox_available(self) -> None:
        # inspect's sandbox layer assumes a POSIX guest, so those legs run
        # unsandboxed -- and a compose file the skill declared cannot apply,
        # because there is no container to apply it to.
        self._windows_host()
        self._skill(machine="sandbox: compose.yaml\n", compose=True)
        self.assertEqual(engine_sandbox.for_skill("boxed"), "local")

    def test_an_unresolvable_provider_says_what_to_install(self) -> None:
        # The binary being present proves nothing: inspect resolves a
        # third-party provider through an entry point, so the Python package
        # has to be installed too. Its own error names neither the variable
        # nor the package.
        os.environ[engine_sandbox.SANDBOX_ENV] = "podman"

        def unresolvable(name: str):
            raise ValueError(f"SandboxEnvironment type {name!r} not recognized.")

        with self.assertRaises(SystemExit) as caught:
            engine_sandbox.require_provider(resolve=unresolvable)
        message = str(caught.exception)
        self.assertIn(engine_sandbox.SANDBOX_ENV, message)
        self.assertIn("skillscope[podman]", message)

    def test_a_named_compose_file_that_is_missing_is_an_error(self) -> None:
        self._skill(machine="sandbox: nope.yaml\n")
        with self.assertRaises(SystemExit) as caught:
            engine_sandbox.for_skill("boxed")
        self.assertIn("nope.yaml", str(caught.exception))


class TestRoutingRunsOnEveryEngine(unittest.TestCase):
    """Routing reaches the leg it was asked for, for every engine there is.

    It used to have one leg, and `claude-code` / `claude-code-no-sandbox` were
    refused because routing had no path that drove the real CLI. Now both do,
    and `legacy` -- the leg they were refused in favour of -- is gone. The
    assertion that matters is that asking for a leg reaches that leg: the
    defect this replaces was a run asking for one engine, silently getting
    another, and the report naming the one it had asked for.
    """

    def setUp(self) -> None:
        self.repo = Repo(self)
        self.repo.skill("alpha", dataset=tier0_dataset("alpha"))
        self.repo.activate(routing_room="alpha")
        self.reached: list[str] = []

        def record_inspect(cases, routing_set, model, effort, engine, **kwargs):
            # The cap is recorded, not merely tolerated: a leg that never
            # receives it bounds a case by the whole command's budget while the
            # report claims otherwise.
            self.reached.append(f"inspect:{engine}")
            self.passed_kwargs = kwargs
            return []

        patch = mock.patch("skillscope.engine.routing.run", record_inspect)
        patch.start()
        self.addCleanup(patch.stop)

        for name in ("_write_report", "_prepare_graded_run"):
            patch = mock.patch.object(cli, name, lambda *a, **k: None)
            patch.start()
            self.addCleanup(patch.stop)

    def run_routing(self, engine: str) -> None:
        args = cli.build_parser().parse_args(
            ["routing", "--engine", engine, "--skip-preflight", "--model", "mockllm/model"]
        )
        cli.cmd_routing(args)

    def test_every_engine_now_has_a_routing_leg(self) -> None:
        self.assertEqual(set(cli.ROUTING_ENGINES), set(cli.ENGINES))

    def test_asking_for_the_sandboxed_leg_reaches_it(self) -> None:
        self.run_routing("claude-code")
        self.assertEqual(self.reached, ["inspect:claude-code"])

    def test_asking_for_the_host_leg_reaches_it(self) -> None:
        # The case that used to fall through: `claude-code-no-sandbox` was in
        # the choices list but not in the dispatch guard, so it silently ran
        # somewhere else while the report named what had been asked for.
        self.run_routing("claude-code-no-sandbox")
        self.assertEqual(self.reached, ["inspect:claude-code-no-sandbox"])

    def test_the_leg_is_given_the_per_case_cap(self) -> None:
        self.run_routing("claude-code")
        self.assertIn("case_timeout", self.passed_kwargs)

    def test_the_dispatch_distinguishes_the_legs(self) -> None:
        # Routing branches on the sandboxed leg and lets the host leg fall to
        # the else, so there is no per-engine name to assert here as there is
        # in `cmd_behavioral`. What must hold is that it branches at all: a
        # dispatch that treated both alike would report a containment one of
        # them never had.
        source = inspect.getsource(cli.cmd_routing)
        self.assertIn('args.engine == "claude-code"', source)
        self.assertIn("sandbox_isolated", source)

    def test_the_removed_engines_are_refused_by_the_parser(self) -> None:
        for engine in ("inspect", "legacy"):
            with self.subTest(engine=engine):
                self.assertNotIn(engine, cli.ENGINES)
                with self.assertRaises(SystemExit), contextlib.redirect_stderr(
                    io.StringIO()
                ):
                    cli.build_parser().parse_args(["routing", "--engine", engine])




class TestTheTranscriptIsReadTooNotJustTheMessages(unittest.TestCase):
    """A bridged agent's work does not always land in `sample.messages`.

    inspect adopts one conversation onto the sample, and for a bridged scaffold
    that adoption follows heuristics about which thread is the main one -- a
    run ending inside a sub-agent can leave it holding the wrong thread or
    none. The transcript is strictly more complete: every bridged generation
    emits a `ModelEvent`, sub-agents included.

    Measured rather than reasoned about. The first sandboxed routing run on a
    real container graded 24 of 67 cases as "the agent never ran", while the
    legacy engine saw those same cases activate a skill. Reading only
    `sample.messages` was the whole of the bug.
    """

    class Call:
        def __init__(self, id, function, arguments):
            self.id, self.function, self.arguments = id, function, arguments

    class Msg:
        def __init__(self, role="assistant", tool_calls=None, id=None):
            self.role, self.tool_calls, self.id = role, tool_calls, id

    class Event:
        def __init__(self, message):
            self.output = type("O", (), {"message": message})()

    class Sample:
        def __init__(self, messages=None, events=None):
            self.messages, self.events = messages, events

    ROOM = ["alpha", "beta"]

    def skill_call(self):
        return self.Call("t0", "Skill", {"command": "alpha"})

    def test_an_activation_only_in_the_messages_is_seen(self) -> None:
        sample = self.Sample(messages=[self.Msg(tool_calls=[self.skill_call()])])
        self.assertEqual(engine_routing._observe(sample, self.ROOM)[0], "alpha")

    def test_an_activation_only_in_the_transcript_is_seen(self) -> None:
        # The case that was being missed.
        sample = self.Sample(events=[self.Event(self.Msg(tool_calls=[self.skill_call()]))])
        self.assertEqual(engine_routing._observe(sample, self.ROOM)[0], "alpha")

    def test_the_same_turn_as_two_objects_is_counted_once(self) -> None:
        # What the bridge actually produces: the turn adopted onto the sample
        # and the turn carried by the transcript event are different objects
        # with the same id. De-duplicating by identity missed that and counted
        # every call twice -- a sandboxed run reported ten tool calls for
        # cases the approver had terminated at five, halving the effective
        # budget.
        calls = [self.Call("t1", "Bash", {"command": "ls"})]
        adopted = self.Msg(tool_calls=calls)
        adopted.id = "m1"
        in_event = self.Msg(tool_calls=calls)
        in_event.id = "m1"
        sample = self.Sample(messages=[adopted], events=[self.Event(in_event)])
        self.assertEqual(engine_routing._observe(sample, self.ROOM)[1], 1)

    def test_two_genuinely_different_turns_are_both_counted(self) -> None:
        first = self.Msg(tool_calls=[self.Call("t1", "Bash", {"command": "ls"})])
        first.id = "m1"
        second = self.Msg(tool_calls=[self.Call("t2", "Bash", {"command": "pwd"})])
        second.id = "m2"
        sample = self.Sample(messages=[first, second])
        self.assertEqual(engine_routing._observe(sample, self.ROOM)[1], 2)

    def test_a_run_that_chose_nothing_is_still_a_run(self) -> None:
        sample = self.Sample(messages=[self.Msg(tool_calls=[])])
        self.assertIsNone(engine_routing._observe(sample, self.ROOM)[0])
        self.assertTrue(engine_routing._spoke(sample))

    class Limit:
        def __init__(self, type):
            self.type = type

    def test_a_sample_that_hit_a_limit_counts_as_having_run(self) -> None:
        # When the message cap trips, what survives on the sample can be the
        # prompt and nothing else. Calling that "never ran" is wrong and the
        # opposite of useful: an agent that spent its whole budget without
        # reaching for a skill is the clearest kind of missed trigger, which
        # is how legacy grades its own `tool_budget` stop.
        sample = self.Sample(messages=[self.Msg(role="user")])
        sample.limit = self.Limit("message")
        self.assertTrue(engine_routing._spoke(sample))

    def test_a_prompt_with_no_limit_and_no_reply_still_never_ran(self) -> None:
        sample = self.Sample(messages=[self.Msg(role="user")])
        self.assertFalse(engine_routing._spoke(sample))

    def test_a_sample_with_neither_record_never_ran(self) -> None:
        # Preserved: this is the infrastructure failure the guard exists for,
        # and grading it as a miss would invent a routing result.
        self.assertFalse(engine_routing._spoke(self.Sample()))

    def test_the_transcript_alone_counts_as_having_run(self) -> None:
        sample = self.Sample(events=[self.Event(self.Msg(tool_calls=[]))])
        self.assertTrue(engine_routing._spoke(sample))


class TestAnEmptyAnswerIsStillAnAnswer(unittest.TestCase):
    """A run that finished saying nothing is a routing result, not a failure.

    The routing mapper has to tell "the agent reached for no skill" from "the
    agent never ran", and it draws that line at whether the sample produced any
    messages. The host driver appended a closing message only when the CLI had
    something to say, so a run that finished quietly left none -- and two cases
    on the real runner were graded as infrastructure failures where the legacy
    engine graded them `correct_trigger` and `true_negative`.

    The distinction is still drawn, just in the right place: a stream carrying
    no result event at all is a CLI that never finished.

    Exercised through `run_completed`, which is pure. The unit suite runs
    without the inspect extra, and a rule reachable only through inspect's
    message objects would go untested in CI -- which is where it matters.
    """

    def test_a_run_that_finished_with_an_answer(self) -> None:
        done, final = engine_no_sandbox.run_completed(
            [{"type": "result", "result": "no skill needed"}]
        )
        self.assertTrue(done)
        self.assertEqual(final, "no skill needed")

    def test_a_run_that_finished_saying_nothing_still_counts_as_finished(self) -> None:
        # The case this fixes. An empty answer is the agent declining to route.
        done, final = engine_no_sandbox.run_completed([{"type": "result", "result": ""}])
        self.assertTrue(done)
        self.assertEqual(final, "")

    def test_a_result_event_with_no_text_at_all_still_counts(self) -> None:
        self.assertTrue(engine_no_sandbox.run_completed([{"type": "result"}])[0])

    def test_a_stream_that_never_finished_does_not_count(self) -> None:
        # Preserved deliberately: no result event means the CLI did not reach
        # the end, which is an infrastructure failure and must stay one.
        self.assertFalse(
            engine_no_sandbox.run_completed(
                [{"type": "assistant", "message": {"content": []}}]
            )[0]
        )

    def test_the_last_result_event_wins(self) -> None:
        _, final = engine_no_sandbox.run_completed(
            [{"type": "result", "result": "first"}, {"type": "result", "result": "last"}]
        )
        self.assertEqual(final, "last")

    def test_the_placeholder_matches_what_the_output_already_used(self) -> None:
        # The message list was the inconsistent half; `state.output` has always
        # substituted this for an empty answer.
        source = inspect.getsource(engine_no_sandbox)
        self.assertEqual(source.count('"(no final message)"'), 2)


class TestTheRoomHoldsTheSkillNotItsTests(unittest.TestCase):
    """`evals/` is the answer key, and it was in the room on one leg.

    `evals/evals.json` pairs each prompt with `skill_should_trigger` -- the
    routing answer -- and with the `expected_behavior` a behavioral case is
    graded against. The host leg copied the skill directory wholesale, so that
    file sat inside the room the agent was being asked to choose from. The
    sandboxed leg never had it, which meant the two legs whose agreement the
    legacy retirement rests on were choosing from different rooms.

    No agent was ever observed opening it -- every case in a 67-case run was
    checked. That is why this is a removal plus a detector rather than a
    removal alone: "nobody reads it" is a belief, and the detector is what
    would notice if it stopped being true.
    """

    def staged(self) -> Path:
        root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, root, ignore_errors=True)
        skill = root / "src" / "demo"
        (skill / "evals" / "files").mkdir(parents=True)
        (skill / "scripts").mkdir()
        (skill / "SKILL.md").write_text("---\nname: demo\n---\n")
        (skill / "reference.md").write_text("details")
        (skill / "scripts" / "run.py").write_text("print()")
        (skill / "evals" / "evals.json").write_text('{"evaluations": []}')
        (skill / "evals" / "files" / "seed.txt").write_text("fixture")
        workspace = root / "ws"
        workspace.mkdir()
        engine_no_sandbox.install_skill(skill, str(workspace))
        return workspace / ".claude" / "skills" / "demo"

    def test_the_answer_key_is_not_staged(self) -> None:
        self.assertFalse((self.staged() / "evals").exists())

    def test_the_skill_itself_still_is(self) -> None:
        room = self.staged()
        for rel in ("SKILL.md", "reference.md", "scripts/run.py"):
            with self.subTest(rel=rel):
                self.assertTrue((room / rel).is_file(), rel)

    def test_both_legs_now_exclude_the_same_directory(self) -> None:
        # The asymmetry was the point: one leg had it, the other never did.
        self.assertEqual(
            engine_no_sandbox.EVAL_FIXTURE_DIRNAME, engine_verify.EVAL_FIXTURE_DIR
        )


class TestReadingTheAnswerKeyIsReported(unittest.TestCase):
    """Removing the file is the fix; noticing a read is how we would know."""

    def sample(self, *arguments: dict):
        calls = [_FakeCall(f"t{i}") for i, _ in enumerate(arguments)]
        for call, args in zip(calls, arguments):
            call.arguments = args
        return _FakeSample([_FakeMessage("m", calls)], [])

    def test_a_case_that_opened_the_dataset_is_flagged(self) -> None:
        sample = self.sample({"file_path": ".claude/skills/x/evals/evals.json"})
        self.assertTrue(engine_routing.read_the_answer_key(sample))

    def test_the_extended_dataset_counts_too(self) -> None:
        sample = self.sample({"command": "cat evals/extended_evals.json"})
        self.assertTrue(engine_routing.read_the_answer_key(sample))

    def test_ordinary_work_is_not_flagged(self) -> None:
        sample = self.sample(
            {"command": "ls /workspace"}, {"file_path": "reference.md"}
        )
        self.assertFalse(engine_routing.read_the_answer_key(sample))

    def test_it_matches_wherever_the_copy_came_from(self) -> None:
        # Matched on the filename, because the route by which a copy reaches
        # the agent is exactly what is not known in advance.
        sample = self.sample({"command": "cat /some/other/checkout/evals.json"})
        self.assertTrue(engine_routing.read_the_answer_key(sample))


class TestTheDefaultsAgreeWithEachOther(unittest.TestCase):
    """A default engine that fails under a default sandbox is not a default.

    `claude-code-no-sandbox` became the default when `legacy` was retired, and
    it required `SKILLSCOPE_SANDBOX=local` while the default provider is
    `docker`. So a fresh install running `skillscope routing` stopped with
    "needs SKILLSCOPE_SANDBOX=local, not 'docker'" -- the two defaults
    contradicted each other, and every downstream repo that upgraded would
    have met it, because the reusable workflow names no engine and takes
    whatever the default is.

    Found by running the default engine the way a product repo would, which is
    the only way it could have been found: every test set the variable.
    """

    def setUp(self) -> None:
        for name in ("SKILLSCOPE_SANDBOX",):
            self.addCleanup(os.environ.pop, name, None)
        os.environ.pop("SKILLSCOPE_SANDBOX", None)
        patch = mock.patch("shutil.which", lambda _: "/usr/bin/claude")
        patch.start(); self.addCleanup(patch.stop)

    def test_nobody_asked_so_the_host_leg_settles_on_local(self) -> None:
        engine_no_sandbox.require_local()
        self.assertEqual(os.environ["SKILLSCOPE_SANDBOX"], "local")

    def test_the_report_then_says_host_not_the_default_provider(self) -> None:
        # The failure this avoids is worse than refusing: a report naming
        # `docker` for a run that happened on the host filesystem.
        engine_no_sandbox.require_local()
        self.assertEqual(
            engine_sandbox.describe(),
            {"sandbox": "local", "sandbox_isolated": False},
        )

    def test_an_explicit_container_request_is_still_refused(self) -> None:
        # Overriding it would answer a different question than the one put.
        os.environ["SKILLSCOPE_SANDBOX"] = "docker"
        with self.assertRaises(SystemExit) as caught:
            engine_no_sandbox.require_local()
        self.assertIn("docker", str(caught.exception))

    def test_an_explicit_local_request_is_honoured(self) -> None:
        os.environ["SKILLSCOPE_SANDBOX"] = "local"
        engine_no_sandbox.require_local()
        self.assertEqual(os.environ["SKILLSCOPE_SANDBOX"], "local")

    def test_requested_tells_a_choice_from_a_default(self) -> None:
        self.assertIsNone(engine_sandbox.requested())
        os.environ["SKILLSCOPE_SANDBOX"] = "podman"
        self.assertEqual(engine_sandbox.requested(), "podman")


class TestAFederatedTokenCountsAsACredential(unittest.TestCase):
    """Workload identity federation holds no API key, by design.

    The host routing leg refuses when it cannot redirect the CLI away from the
    runner's own config dir, and that turns on whether auth lives in the
    environment. It tested for `ANTHROPIC_API_KEY` alone -- so every runner
    authenticating by federation lost its routing leg, including the one the
    reusable workflow offers downstream repos through `federation_rule_id`,
    where `scoped_api_key_secret` is empty on purpose.
    """

    def setUp(self) -> None:
        for name in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN"):
            self.addCleanup(os.environ.pop, name, None)
            os.environ.pop(name, None)

    def test_an_api_key_still_counts(self) -> None:
        os.environ["ANTHROPIC_API_KEY"] = "sk-x"
        self.assertTrue(routing.can_isolate_config())

    def test_a_federated_token_counts_too(self) -> None:
        os.environ["ANTHROPIC_AUTH_TOKEN"] = "oat-x"
        self.assertTrue(routing.can_isolate_config())

    def test_neither_is_still_a_refusal(self) -> None:
        self.assertFalse(routing.can_isolate_config())
        with self.assertRaises(SystemExit):
            engine_routing.require_isolated_room("claude-code-no-sandbox")

    def test_blank_does_not_count_as_set(self) -> None:
        os.environ["ANTHROPIC_AUTH_TOKEN"] = "   "
        self.assertFalse(routing.can_isolate_config())

    def test_the_refusal_names_both_credentials(self) -> None:
        # Naming one sends a federated runner looking for a key it will never
        # have.
        with self.assertRaises(SystemExit) as caught:
            engine_routing.require_isolated_room("claude-code-no-sandbox")
        message = str(caught.exception)
        for name in routing.ENV_CREDENTIALS:
            self.assertIn(name, message)


class TestTheFederatedTokenSaysHowLongItLasts(unittest.TestCase):
    """The exchange knows the lifetime. It used to throw it away.

    A graded run on an MI300X spent twenty minutes and failed with `401 OAuth
    access token has expired`, forty-eight times, and nothing in the job said
    the token had ever had a deadline. Measured afterwards from the transcript:
    minted 14:01:41, first 401 at 14:14:20 -- about twelve and a half minutes,
    a number that was in the exchange response all along.
    """

    def exchange(self, payload: dict) -> str:
        import json as _json

        captured: list[str] = []
        with mock.patch("builtins.print", lambda *a, **k: captured.append(" ".join(map(str, a)))):
            credentials.anthropic_access_token(
                "assertion",
                rule_id="fdrl_x",
                organization_id="org",
                service_account_id="svc",
                fetch=lambda *a, **k: _json.dumps(payload).encode(),
            )
        return "\n".join(captured)

    def test_it_reports_the_lifetime_it_was_given(self) -> None:
        out = self.exchange({"access_token": "t", "expires_in": 750})
        self.assertIn("12m 30s", out)
        self.assertIn("401", out)  # says what failure to expect

    def test_it_stays_quiet_when_the_exchange_does_not_say(self) -> None:
        self.assertEqual(self.exchange({"access_token": "t"}), "")

    def test_a_missing_token_is_still_the_louder_failure(self) -> None:
        import json as _json

        with self.assertRaises(credentials.CredentialError):
            credentials.anthropic_access_token(
                "assertion", rule_id="r", organization_id="o",
                service_account_id="s",
                fetch=lambda *a, **k: _json.dumps({"expires_in": 750}).encode(),
            )


class TestWhichHookEntryPointsSurvive(unittest.TestCase):
    """The rule that decides refusal, tested without a task or a sandbox."""

    def module(self, body: str):
        import importlib.util

        root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, root, ignore_errors=True)
        path = root / "hooks.py"
        path.write_text(body)
        spec = importlib.util.spec_from_file_location("h_under_test", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    def test_setup_and_teardown_are_not_blockers(self) -> None:
        mod = self.module(
            "def setup(w, c, x): pass\ndef teardown(w, c, x): pass\n"
        )
        self.assertEqual(engine_hooks.unsupported_entry_points(mod), [])

    def test_check_and_setup_session_are(self) -> None:
        mod = self.module(
            "def check(r, c, x): pass\ndef setup_session(d): return {}\n"
        )
        self.assertEqual(
            sorted(engine_hooks.unsupported_entry_points(mod)),
            ["check", "setup_session"],
        )

    def test_a_skill_with_no_hook_blocks_nothing(self) -> None:
        self.assertEqual(engine_hooks.unsupported_entry_points(None), [])

    def test_a_non_callable_of_the_same_name_is_not_an_entry_point(self) -> None:
        # `check = True` is a module constant, not a hook.
        mod = self.module("check = True\nsetup_session = 3\n")
        self.assertEqual(engine_hooks.unsupported_entry_points(mod), [])

    def test_a_setup_that_returns_template_vars_is_refused(self) -> None:
        # Dropping them would leave `{placeholder}` in the prompt the agent is
        # graded on, which reads as a badly written case.
        with self.assertRaises(SystemExit) as caught:
            engine_hooks._returned_template_vars({"endpoint": "x"}, "skl")
        message = str(caught.exception)
        self.assertIn("endpoint", message)
        self.assertIn("skl", message)

    def test_a_setup_that_returns_nothing_is_fine(self) -> None:
        for value in (None, {}, "", 0):
            with self.subTest(value=value):
                self.assertIsNone(
                    engine_hooks._returned_template_vars(value, "skl")
                )


class TestHooksRunOrTheRunStops(unittest.TestCase):
    """A skill's setup either runs, or the run stops. Never skipped quietly.

    `setup` and `teardown` run on these engines: inspect's `Task.setup` and
    `Task.cleanup` are the same two shapes, and `cleanup` runs inside a
    `finally` under a shielded cancel scope, so teardown still happens when
    the agent raises.

    `check` and `setup_session` do not. `check` is handed the legacy engine's
    `Run` object and these engines have inspect's `TaskState`; `setup_session`
    is replaced by `prerequisites:` in machine.yml, which every engine applies.
    Both are refused rather than skipped, because skipping leaves
    no trace: the case is graded as though the hook had run, and the failure
    surfaces later as a skill that mysteriously does not work on this runner.

    Refused by entry point, not by the file existing. An earlier version
    grounded any skill that shipped a hook at all -- which took the behavioral
    leg away from the one skill in the catalogue whose hook these engines run
    perfectly well: `setup` clears stale vLLM containers, `teardown` removes
    them, and neither touches `ctx`.
    """

    def setUp(self) -> None:
        self.repo = Repo(self)
        self.repo.skill("plain", dataset=tier0_dataset("plain"))
        self.repo.skill(
            "hooked",
            dataset=tier0_dataset("hooked"),
            hooks="def setup(workspace, case, ctx):\n    pass\n",
        )
        self.repo.activate()

    def refuse(self, engine: str, skills: list[str], command: str = "behavioral"):
        return cli._require_hook_support(engine, skills, command)

    def test_setup_and_teardown_are_supported_so_the_run_proceeds(self) -> None:
        # The regression this replaces: the skill that ships exactly this hook
        # lost its behavioral leg on every engine.
        self.assertIsNone(self.refuse("claude-code-no-sandbox", ["hooked"]))

    def test_a_check_hook_is_refused_by_name(self) -> None:
        self.repo.skill(
            "checked",
            dataset=tier0_dataset("checked"),
            hooks="def check(run, case, ctx):\n    pass\n",
        )
        with self.assertRaises(SystemExit) as caught:
            self.refuse("claude-code-no-sandbox", ["checked"])
        message = str(caught.exception)
        self.assertIn("checked", message)
        self.assertIn("check", message)
        self.assertIn("setup", message)  # says what IS supported

    def test_a_setup_session_hook_is_refused_by_name(self) -> None:
        self.repo.skill(
            "sessioned",
            dataset=tier0_dataset("sessioned"),
            hooks="def setup_session(cache_dir):\n    return {}\n",
        )
        with self.assertRaises(SystemExit) as caught:
            self.refuse("claude-code", ["sessioned"])
        self.assertIn("setup_session", str(caught.exception))
        # And says what replaced it, so the author is not left to search.
        self.assertIn("prerequisites:", str(caught.exception))

    def test_the_refusal_names_every_skill_it_blocks(self) -> None:
        # Naming one of three sends someone round the loop twice.
        for name in ("checked", "also-checked"):
            self.repo.skill(
                name,
                dataset=tier0_dataset(name),
                hooks="def check(run, case, ctx):\n    pass\n",
            )
        with self.assertRaises(SystemExit) as caught:
            self.refuse("claude-code", ["checked", "also-checked", "plain"])
        message = str(caught.exception)
        self.assertIn("checked", message)
        self.assertIn("also-checked", message)

    def test_a_skill_without_a_hook_is_not_refused(self) -> None:
        self.assertIsNone(self.refuse("claude-code", ["plain"]))

    def test_routing_is_exempt_because_it_never_reads_hooks(self) -> None:
        # A routing run installs the skills and asks which one fires. It
        # executes nothing, so there is no setup to skip.
        self.assertIsNone(self.refuse("claude-code", ["hooked"], command="routing"))

    def test_every_engine_refuses_what_it_cannot_honour(self) -> None:
        self.repo.skill(
            "checked",
            dataset=tier0_dataset("checked"),
            hooks="def check(run, case, ctx):\n    pass\n",
        )
        for engine in cli.ENGINES:
            with self.subTest(engine=engine):
                with self.assertRaises(SystemExit):
                    self.refuse(engine, ["checked"])

    def test_both_engines_wire_the_hook_into_their_task(self) -> None:
        # The other half: refusing the unsupported ones is only correct if the
        # supported ones actually run.
        import skillscope.engine.behavioral as eb
        import skillscope.engine.verify as ev

        for module in (eb, ev):
            with self.subTest(module=module.__name__):
                source = inspect.getsource(module.build_task)
                self.assertIn("setup=hooks.setup_solver", source)
                self.assertIn("cleanup=hooks.cleanup_fn", source)




class TestTheBudgetFitsTheEngineItJudges(unittest.TestCase):
    """The cap exists to catch an agent that started working, not one thinking.

    So it is calibrated on calls made *before a decision*, which is the only
    span it can meaningfully cut short. Measured over one 67-case room, on the
    39 sandboxed cases that decided: 32 called the skill tool first with no
    preamble, mean 0.31, peak 4.

    An earlier revision read a mean of 2.46 off the same run and scaled by
    three. That mean summed two populations -- cases that decide at once, and
    cases that never find a skill and rummage until stopped. Only the second
    sits near the threshold, and budget cannot rescue it: those score
    `no_activation` at four calls or at forty. Headroom over the decision peak
    is the thing worth buying; headroom over the rummaging is just spend.
    """

    def test_a_host_leg_is_held_to_the_cap_as_given(self) -> None:
        for engine in ("claude-code-no-sandbox",):
            with self.subTest(engine=engine):
                self.assertEqual(engine_routing.budget_for(engine, 4), 4)

    def test_the_sandboxed_leg_gets_room_to_orient(self) -> None:
        scaled = engine_routing.budget_for("claude-code", 4)
        self.assertEqual(scaled, 4 * engine_routing.SANDBOX_BUDGET_FACTOR)

    def test_the_scaled_cap_clears_the_observed_decision_peak(self) -> None:
        # The slowest sandboxed case to decide took 4 calls. A cap that cannot
        # clear that discards real activations, which is the bug being fixed.
        self.assertGreater(engine_routing.budget_for("claude-code", 4), 4)

    def test_the_headroom_is_proportionate_to_what_was_measured(self) -> None:
        # Guards the other direction, which is the mistake that was made: a cap
        # far above the decision peak only funds cases that will not activate.
        observed_peak = 4
        self.assertLessEqual(
            engine_routing.budget_for("claude-code", 4), observed_peak * 2
        )

    def test_the_callers_intent_survives_the_scaling(self) -> None:
        # Asking for a tighter budget still means tighter, on every leg.
        self.assertLess(
            engine_routing.budget_for("claude-code", 2),
            engine_routing.budget_for("claude-code", 4),
        )

    def test_no_cap_stays_no_cap(self) -> None:
        for cap in (None, 0):
            with self.subTest(cap=cap):
                self.assertEqual(engine_routing.budget_for("claude-code", cap), cap)

    def test_the_report_states_the_cap_that_was_enforced(self) -> None:
        # Otherwise `near_limit` counts against a threshold that never applied.
        source = inspect.getsource(cli.cmd_routing)
        self.assertIn("budget_for(", source)


def _activation_event(skill: str) -> dict:
    """One `stream-json` assistant event in which the agent fires a skill."""
    return {
        "type": "assistant",
        "message": {
            "content": [
                {"type": "tool_use", "name": "Skill", "input": {"skill": skill}}
            ]
        },
    }


def _work_event(n: int) -> dict:
    """An event that is the agent doing work rather than choosing."""
    return {
        "type": "assistant",
        "message": {
            "content": [
                {
                    "type": "tool_use",
                    "name": "Bash",
                    "input": {"command": f"echo {n}", "description": f"step {n}"},
                }
            ]
        },
    }


class TestTheBehavioralReportActuallyRenders(unittest.TestCase):
    """Both report writers get called, on a summary shaped like a real one.

    Nothing exercised `behavior.render_markdown`, and a function it calls was
    deleted with the legacy engine. Every unit test passed. The break surfaced
    on a self-hosted MI300X, after two cases had been graded 4/4 and the agent
    time paid for -- `NameError: _isolation_note` while writing the report --
    and `continue-on-error` turned it into a green job.

    The cheapest check there is: render it, and look at what came out.
    """

    def summary(self, **meta):
        base = {
            "model": "opus",
            "engine": "claude-code",
            "effort": "high",
            "skills": ["alpha"],
        }
        return behavior.summarize([], {**base, **meta})

    def test_it_renders_for_a_sandboxed_run(self) -> None:
        out = behavior.render_markdown(
            self.summary(sandbox="podman", sandbox_isolated=True)
        )
        self.assertIn("podman", out)
        self.assertIn("isolated", out)

    def test_it_renders_for_an_unsandboxed_run(self) -> None:
        # The line that matters most, because its absence reads as isolation.
        out = behavior.render_markdown(
            self.summary(sandbox="host", sandbox_isolated=False)
        )
        self.assertIn("unsandboxed", out)

    def test_it_renders_when_nothing_said_what_contained_it(self) -> None:
        out = behavior.render_markdown(self.summary())
        self.assertIsInstance(out, str)
        self.assertTrue(out.strip())

    def test_the_routing_report_renders_too(self) -> None:
        # Same class of gap, same cheap guard.
        out = routing.render_markdown(
            routing.summarize(
                [],
                ["alpha"],
                {
                    "model": "opus",
                    "engine": "claude-code",
                    "effort": "high",
                    "skills": ["alpha"],
                },
            )
        )
        self.assertIsInstance(out, str)
        self.assertTrue(out.strip())


class TestTheSandboxedRoomHoldsWholeSkills(unittest.TestCase):
    """inspect's skill installer carries less than a skill ships.

    `read_skills` collects `SKILL.md` and the contents of `scripts/`,
    `references/` and `assets/`; everything else is dropped without a word. The
    catalogue these legs run against puts its supporting material at the top
    level -- `reference.md`, `examples.md`, `skill-card.md`, `templates/`,
    `agents/` -- and no skill in it has a `references/` directory at all.

    So the container held `SKILL.md` and little else while the host legs held
    the whole directory, and the two were compared as one room. Measured: the
    agent opened the right skill's `SKILL.md`, followed it to `reference.md`,
    found nothing, and stopped -- scored as a missed trigger.
    """

    def _skill(self, layout: dict[str, str]) -> Path:
        root = Path(tempfile.mkdtemp())
        for rel, body in layout.items():
            target = root / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(body)
        self.addCleanup(shutil.rmtree, root, ignore_errors=True)
        return root

    def test_top_level_supporting_files_are_restored(self) -> None:
        skill = self._skill(
            {
                "SKILL.md": "---\nname: x\n---\n",
                "reference.md": "the details",
                "examples.md": "worked examples",
                "skill-card.md": "card",
            }
        )
        restored = {
            p.relative_to(skill).as_posix()
            for p in engine_verify.files_to_restore(skill)
        }
        self.assertEqual(restored, {"reference.md", "examples.md", "skill-card.md"})

    def test_nested_directories_the_installer_ignores_are_restored(self) -> None:
        skill = self._skill(
            {
                "SKILL.md": "---\nname: x\n---\n",
                "templates/rule.md": "t",
                "agents/analyzer.md": "a",
            }
        )
        restored = {
            p.relative_to(skill).as_posix()
            for p in engine_verify.files_to_restore(skill)
        }
        self.assertEqual(restored, {"templates/rule.md", "agents/analyzer.md"})

    def test_what_the_installer_already_carries_is_not_duplicated(self) -> None:
        skill = self._skill(
            {
                "SKILL.md": "---\nname: x\n---\n",
                "scripts/detect.py": "print()",
                "references/api.md": "r",
                "assets/logo.png": "bytes",
            }
        )
        self.assertEqual(engine_verify.files_to_restore(skill), [])

    def test_the_skills_own_tests_are_never_staged(self) -> None:
        # `evals/evals.json` pairs each prompt with the skill it expects. In
        # the room, that is the answer sheet. The host legs copytree it in
        # today; this deliberately does not match them.
        skill = self._skill(
            {
                "SKILL.md": "---\nname: x\n---\n",
                "evals/evals.json": '{"evaluations": [{"expect": "x"}]}',
                "evals/files/input.hip": "kernel",
                "reference.md": "keep me",
            }
        )
        restored = {
            p.relative_to(skill).as_posix()
            for p in engine_verify.files_to_restore(skill)
        }
        self.assertEqual(restored, {"reference.md"})

    def test_the_staging_runs_before_the_agent_not_after(self) -> None:
        # Chained behind `claude_code` it would land after the run finished,
        # which looks identical in the source and does nothing at all.
        source = inspect.getsource(engine_routing._solver)
        staged = source.index("complete_skills_solver")
        agent = source.index("claude_code(skills=room")
        self.assertLess(
            staged, agent, "the room is completed after the agent has already run"
        )

    def test_the_behavioral_leg_completes_its_skill_too(self) -> None:
        # It matters more there: a behavioral case runs the skill to the end,
        # so a missing reference.md is a step the agent cannot take.
        self.assertIn(
            "complete_skills_solver", inspect.getsource(engine_verify.build_task)
        )


class TestEveryLegThinksAsHardAsItWasTold(unittest.TestCase):
    """`--effort` has to reach all three legs or the comparison is not one.

    `legacy` and `claude-code-no-sandbox` build the CLI's command line and pass
    `--effort` into it. The sandboxed leg goes through `inspect_swe`, whose
    `effort` argument defaults to `None` -- documented as leaving the model's
    own default in place, which is emphatically not the same value.

    So the trial was comparing a leg thinking at the effort it was given with
    one thinking at whatever it liked, and attributing the difference to
    isolation. Asserted against the source because the alternative is a live
    sandboxed run, and a silent revert here looks like a finding about skills.
    """

    def _claude_code_call(self, func) -> str:
        """The text of the `claude_code(...)` invocation in `func`.

        Read by balancing parentheses rather than by regex: the arguments
        contain calls of their own, so a non-greedy match ends at the wrong
        bracket and the assertion fails on correct code.
        """
        source = inspect.getsource(func)
        start = source.index("claude_code(") + len("claude_code(")
        depth, end = 1, start
        while depth:
            depth += {"(": 1, ")": -1}.get(source[end], 0)
            end += 1
        return source[start : end - 1]

    def test_the_sandboxed_routing_leg_is_given_the_effort(self) -> None:
        self.assertIn(
            "effort=",
            self._claude_code_call(engine_routing._solver),
            "the sandboxed routing leg drops --effort",
        )

    def test_the_sandboxed_behavioral_leg_is_given_the_effort(self) -> None:
        self.assertIn(
            "effort=",
            self._claude_code_call(engine_verify.build_task),
            "the sandboxed behavioral leg drops --effort",
        )

    def test_an_inspect_swe_without_effort_is_refused_up_front(self) -> None:
        # The failure it replaces: a TypeError raised inside a task inspect had
        # already started, leaving one leg of a three-leg comparison with no
        # report while the run reported success.
        def _no_effort(skills=None, cwd=None):  # pragma: no cover -- a stub
            return None

        fake = types.ModuleType("inspect_swe")
        fake.claude_code = _no_effort
        with mock.patch.dict(sys.modules, {"inspect_swe": fake}), mock.patch.object(
            engine_verify.sandbox_spec, "provider", lambda: "podman"
        ), mock.patch.object(engine_verify.sys, "platform", "linux"):
            with self.assertRaises(SystemExit) as caught:
                engine_verify.require()
        self.assertIn("0.2.71", str(caught.exception))

    def test_a_current_inspect_swe_is_accepted(self) -> None:
        # The other direction, so the guard cannot pass by always raising.
        def _with_effort(skills=None, cwd=None, effort=None):  # pragma: no cover
            return None

        fake = types.ModuleType("inspect_swe")
        fake.claude_code = _with_effort
        with mock.patch.dict(sys.modules, {"inspect_swe": fake}), mock.patch.object(
            engine_verify.sandbox_spec, "provider", lambda: "podman"
        ), mock.patch.object(engine_verify.sys, "platform", "linux"):
            engine_verify.require()

    def test_the_pin_matches_what_the_guard_demands(self) -> None:
        # A guard naming a version the package does not require would send
        # people to an upgrade their install then undoes.
        pin = (Path(__file__).resolve().parents[1] / "pyproject.toml").read_text()
        self.assertIn("inspect-swe>=0.2.71", pin)

    def test_the_behavioral_runner_hands_the_effort_down(self) -> None:
        # build_task grew the parameter once already without the caller
        # filling it, which reads exactly like the bug it was meant to fix.
        self.assertIn("effort", inspect.signature(engine_verify.build_task).parameters)
        self.assertIn(
            "effort=",
            inspect.getsource(engine_verify.run).split("build_task(", 1)[1][:120],
            "verify.run accepts an effort it never passes on",
        )


class _FakeCall:
    def __init__(self, call_id: str, function: str = "Bash") -> None:
        self.id = call_id
        self.function = function
        self.arguments: dict = {}


class _FakeMessage:
    def __init__(self, message_id: str, calls: list[_FakeCall]) -> None:
        self.id = message_id
        self.role = "assistant"
        self.tool_calls = calls


class _FakeEvent:
    def __init__(self, message) -> None:
        self.output = type("O", (), {"message": message})()


class _FakeSample:
    def __init__(self, messages, events) -> None:
        self.messages = messages
        self.events = events


class TestOneTurnIsCountedOnce(unittest.TestCase):
    """The same turn reaches this code twice and must be counted once.

    A bridged agent's turn is both adopted onto `sample.messages` and carried by
    a transcript `ModelEvent`, as two separate objects. De-duplicating them has
    been wrong twice: first by object identity, which never matches, and then by
    message id -- which looks right and is not, because the bridge *builds* the
    adopted message rather than moving it, so the two copies carry
    independently generated ids.

    Measured on a real run: 23 reported against 12 actually made. Verdicts were
    never affected -- an activation is detected by presence, not by count -- but
    every tool-call column, the budget's headroom and `near_limit` all were.
    """

    def _sample(self, same_call_ids: bool):
        first = [_FakeCall("toolu_1"), _FakeCall("toolu_2")]
        second = (
            [_FakeCall("toolu_1"), _FakeCall("toolu_2")]
            if same_call_ids
            else [_FakeCall("toolu_3"), _FakeCall("toolu_4")]
        )
        # Different message ids on purpose: that is what the bridge produces.
        return _FakeSample(
            messages=[_FakeMessage("adopted", first)],
            events=[_FakeEvent(_FakeMessage("transcript", second))],
        )

    def test_the_same_turn_from_both_records_counts_once(self) -> None:
        calls = list(engine_routing._tool_calls(self._sample(same_call_ids=True)))
        self.assertEqual(
            [c.id for c in calls],
            ["toolu_1", "toolu_2"],
            "a turn present in both records was counted twice",
        )

    def test_genuinely_different_turns_are_both_kept(self) -> None:
        # The other direction: the transcript is the more complete record, and
        # collapsing distinct turns would hide calls rather than duplicate them.
        calls = list(engine_routing._tool_calls(self._sample(same_call_ids=False)))
        self.assertEqual(
            [c.id for c in calls], ["toolu_1", "toolu_2", "toolu_3", "toolu_4"]
        )

    def test_a_differing_message_id_does_not_defeat_the_dedup(self) -> None:
        # The regression itself, stated directly.
        sample = self._sample(same_call_ids=True)
        self.assertNotEqual(
            sample.messages[0].id,
            sample.events[0].output.message.id,
            "the fixture no longer reproduces the bridge's behaviour",
        )
        self.assertEqual(len(list(engine_routing._tool_calls(sample))), 2)

    def test_turns_that_called_nothing_still_count_as_speech(self) -> None:
        # `_spoke` rests on these, and they have no call ids to key on.
        quiet = _FakeMessage("only-text", [])
        sample = _FakeSample(messages=[quiet], events=[])
        self.assertEqual(len(list(engine_routing._assistant_messages(sample))), 1)


class TestTheHostLegStopsAtTheDecision(unittest.TestCase):
    """The host leg used to answer the question and then do the whole job.

    It has no approver -- its CLI is a subprocess, so nothing intercepts a tool
    call before it runs -- and it awaited that subprocess to completion. So a
    case activated the right skill on its first call and then went on to
    download trace files, run the analysis and write reports, none of which any
    scorer read. Measured over one 67-case room: 152 of its 220 tool calls came
    after the decision.

    The rule here is the legacy engine's, applied to the CLI's stream as it
    arrives, which is the only place this leg can see a decision in time.
    """

    def _rule(self, room=("alpha", "beta"), tools=4, inspections=4):
        return engine_routing.host_stop_when_factory(list(room), tools, inspections)()

    def test_an_activation_stops_the_run(self) -> None:
        reason = self._rule()(_activation_event("alpha"))
        self.assertIsNotNone(reason)
        self.assertIn("alpha", reason)

    def test_the_named_skill_survives_into_the_reason(self) -> None:
        # The mapper reads the activation back off this string, so a reason
        # that stops the run without naming what fired loses the verdict.
        reason = self._rule()(_activation_event("beta"))
        self.assertEqual(
            engine_routing.activation_from_limit(reason, ["alpha", "beta"]), "beta"
        )

    def test_ordinary_work_does_not_stop_the_run(self) -> None:
        self.assertIsNone(self._rule()(_work_event(1)))

    def test_the_budget_stops_an_agent_that_never_chooses(self) -> None:
        rule = self._rule(tools=2)
        reasons = [rule(_work_event(n)) for n in range(6)]
        self.assertTrue(
            any(r and engine_routing.BUDGET_MARK in r for r in reasons),
            f"budget never tripped: {reasons}",
        )

    def test_the_cli_finishing_ends_the_read(self) -> None:
        # Not a stop we imposed, but the loop must not wait on a dead stream.
        self.assertEqual(
            self._rule()({"type": "result", "result": "done"}),
            engine_no_sandbox.STOP_RESULT,
        )

    def test_each_case_gets_its_own_budget(self) -> None:
        # The bug this guards against has been shipped here once already, in
        # the approver: a counter built with the solver rather than per sample
        # creeps up across the room until it terminates every later case
        # mid-deliberation. Two independent rules from one factory must not
        # share a tally.
        factory = engine_routing.host_stop_when_factory(["alpha"], 2, 2)
        first = factory()
        for n in range(6):
            first(_work_event(n))
        second = factory()
        self.assertIsNone(
            second(_work_event(99)),
            "a fresh case inherited the previous case's spent budget",
        )


class TestTheHostLegActuallyKillsTheProcess(unittest.IsolatedAsyncioTestCase):
    """Deciding to stop is not stopping; the CLI has to actually die.

    Worth an end-to-end check rather than a unit test of the rule, because the
    failure mode is silent: a stop that breaks the read loop but leaves the
    process running still pays for every call it goes on to make, and the
    events simply stop being recorded. The run looks cheaper and is not.
    """

    async def _run(self, script: str, stop_after: int):
        seen = {"n": 0}

        def stop_when(event: dict) -> str | None:
            seen["n"] += 1
            return "stop" if seen["n"] >= stop_after else None

        return await engine_no_sandbox._stream_until(
            [sys.executable, "-u", "-c", script],
            "prompt",
            tempfile.gettempdir(),
            dict(os.environ),
            stop_when,
        )

    async def test_reading_stops_where_the_rule_says(self) -> None:
        script = (
            "import json,sys\n"
            "for i in range(20):\n"
            "    print(json.dumps({'type':'assistant','i':i}), flush=True)\n"
        )
        events, reason, _, _ = await self._run(script, stop_after=3)
        self.assertEqual(reason, "stop")
        self.assertEqual(len(events), 3)

    async def test_the_work_after_the_decision_never_happens(self) -> None:
        # The direct evidence: the child tries to leave a mark behind after the
        # point we stop it. If the process outlived the stop, the mark is there.
        #
        # The wait afterwards is the whole test. Without it this passes even
        # with the kill removed, because asyncio reaps surviving children when
        # the loop closes -- which in a real run does not happen until the eval
        # is over, long after the orphan has spent the budget. So the check has
        # to happen while the loop is still up, exactly as it is mid-eval.
        with tempfile.TemporaryDirectory() as tmp:
            mark = Path(tmp) / "kept-working"
            script = (
                "import json,sys,time\n"
                "print(json.dumps({'type':'assistant','i':0}), flush=True)\n"
                "time.sleep(1.5)\n"
                f"open({str(mark)!r},'w').write('x')\n"
            )
            started = time.perf_counter()
            await self._run(script, stop_after=1)
            elapsed = time.perf_counter() - started

            self.assertLess(
                elapsed, 1.4, "the stop waited for the process instead of killing it"
            )
            await asyncio.sleep(3.0)
            self.assertFalse(
                mark.exists(), "the CLI outlived the stop and kept working"
            )

    async def test_a_stream_that_ends_on_its_own_is_not_an_error(self) -> None:
        script = "import json\nprint(json.dumps({'type':'result','result':'ok'}))\n"
        events, reason, _, _ = await self._run(script, stop_after=99)
        self.assertEqual(len(events), 1)
        self.assertIsNone(reason)


class TestCasesDecidedByTheBudgetAreFlagged(unittest.TestCase):
    """A case that stopped on its cap measured the cap, not the agent.

    Two runs of one engine disagreed on six cases where the noise floor was
    one, and the explanation was that 26 of 67 cases sat within a single call
    of a budget. Those are coin-flips: one more call either way moves them
    across the line and takes the verdict with them. They look identical to
    cases decided on their merits, which is what made the disagreement
    unreadable.

    Reported rather than corrected. The budget is doing its job; the reader
    just has to know how much of the run it decided.
    """

    def outcome(self, tool_calls=0, inspection_calls=0):
        return routing.Outcome(
            id="a", category="c", skill="s", prompt="p", expect=None, observed=None,
            verdict="true_negative", passed=True, stop_reason="result",
            elapsed_s=0.0, tool_calls=tool_calls, inspection_calls=inspection_calls,
        )

    CAPS = {"max_tool_calls": 4, "max_inspection_calls": 8}

    def test_a_case_that_stopped_on_the_cap_is_flagged(self) -> None:
        self.assertTrue(routing.near_a_limit(self.outcome(tool_calls=4), self.CAPS))

    def test_a_case_one_below_the_cap_is_flagged(self) -> None:
        # One call is the resolution the threshold has.
        self.assertTrue(routing.near_a_limit(self.outcome(tool_calls=3), self.CAPS))

    def test_a_case_well_clear_of_the_cap_is_not(self) -> None:
        self.assertFalse(routing.near_a_limit(self.outcome(tool_calls=1), self.CAPS))

    def test_the_inspection_budget_counts_too(self) -> None:
        self.assertTrue(routing.near_a_limit(self.outcome(inspection_calls=8), self.CAPS))

    def test_a_cap_the_run_never_set_is_not_a_threshold(self) -> None:
        # A leg that cannot enforce a budget reports none, and nothing should
        # invent one for it.
        self.assertFalse(routing.near_a_limit(self.outcome(tool_calls=99), {}))
        self.assertFalse(
            routing.near_a_limit(self.outcome(tool_calls=99), {"max_tool_calls": 0})
        )

    def test_the_totals_carry_the_count(self) -> None:
        outs = [self.outcome(tool_calls=4), self.outcome(tool_calls=0)]
        totals = routing.summarize(outs, ["s"], {"skills": ["s"], **self.CAPS})["totals"]
        self.assertEqual(totals["near_limit"], 1)

    def test_the_report_warns_before_the_reader_sees_the_score(self) -> None:
        summary = routing.summarize(
            [self.outcome(tool_calls=4)],
            ["s"],
            {"skills": ["s"], "model": "m", "effort": "e", **self.CAPS},
        )
        report = routing.render_markdown(summary)
        self.assertIn("within one call of a budget", report)
        self.assertLess(report.index("within one call"), report.index("| Verdict |"))


class TestProviderFailuresAreMarked(unittest.TestCase):
    """A gateway error is not a routing result, and must not read as one.

    A 504 lands in a report as a lower score with nothing in the verdict
    saying why, so a reader cannot tell it from the skill failing. At the rate
    observed on one catalogue -- roughly a third of runs -- that makes an
    unmarked provider error the most likely reason two runs of the same engine
    disagree, which has to be ruled out before a difference between engines
    means anything.

    Matching is deliberately generous: a false positive makes a reader look
    twice at a run that was fine, a false negative lets an outage score as a
    routing miss. The costs are not symmetric.
    """

    def test_the_shapes_actually_observed_are_recognised(self) -> None:
        for message in (
            "API Error: 504 Exception trying to (AnthropicVertex) Chat Completions",
            "API preflight timed out after 60s (is the network reachable?)",
            "APIConnectionError: Connection error.",
            "429 rate limit exceeded",
            "502 Bad Gateway",
            "upstream connect error",
        ):
            with self.subTest(message=message):
                self.assertTrue(routing.is_provider_error(message))

    def test_a_real_skill_failure_is_not_marked(self) -> None:
        for message in (
            "the skill produced no plan.md",
            "run ended without a routing decision (stopped after: tool_budget)",
            None,
            "",
        ):
            with self.subTest(message=message):
                self.assertFalse(routing.is_provider_error(message))

    def test_routing_totals_report_how_many_were_degraded(self) -> None:
        # Beside the score, because it decides whether the score can be read.
        outcomes = [
            routing.Outcome(
                id=str(i), category="c", skill="s", prompt="p", expect=None,
                observed=None, verdict="error", passed=False, stop_reason="result",
                elapsed_s=0.0, tool_calls=0, error=err,
                degraded=routing.is_provider_error(err),
            )
            for i, err in enumerate(["API Error: 504 upstream", "the skill did nothing"])
        ]
        totals = routing.summarize(outcomes, ["s"], {"skills": ["s"]})["totals"]
        self.assertEqual(totals["errors"], 2)
        self.assertEqual(totals["degraded"], 1)

    def test_behavioral_totals_report_it_too(self) -> None:
        # Same vocabulary on both commands, or a degraded behavioral run reads
        # as a failing skill.
        outcomes = [
            behavior.BehaviorOutcome(
                id="a", skill="s", prompt="p", passed=False, elapsed_s=0.0,
                error="API Error: 504", degraded=True,
            )
        ]
        totals = behavior.summarize(outcomes, {"model": "m", "effort": "e"})["totals"]
        self.assertEqual(totals["degraded"], 1)

    def test_the_report_warns_before_the_reader_sees_the_score(self) -> None:
        # Underneath the table is too late: a reader has already formed a view.
        outcomes = [
            routing.Outcome(
                id="a", category="c", skill="s", prompt="p", expect=None,
                observed=None, verdict="error", passed=False, stop_reason="result",
                elapsed_s=0.0, tool_calls=0, error="API Error: 504", degraded=True,
            )
        ]
        summary = routing.summarize(
            outcomes, ["s"], {"skills": ["s"], "model": "m", "effort": "e"}
        )
        report = routing.render_markdown(summary)
        self.assertIn("failed at the model provider", report)
        self.assertLess(report.index("model provider"), report.index("| Verdict |"))


class TestRoutingStopsAtTheDecision(unittest.TestCase):
    """The sandboxed leg stops when the decision is made, as legacy does.

    Legacy reads the CLI's stream and kills the process the moment a skill
    activates, because everything after that is work the routing question does
    not ask for and does pay for. The rule here runs earlier: it sees each tool
    call the bridged CLI *proposes*, so the case stops without the work
    happening at all.

    The skill's name goes into the reason on purpose. Approval runs before the
    bridge adopts the assistant message, so the tool call that revealed the
    decision may be absent from the transcript afterwards -- and a suppressed
    activation reads exactly like an agent that correctly declined to route.

    Exercised through `routing_decision`, which is pure, rather than through
    the approver that wraps it: the unit suite runs without the inspect extra
    on purpose, and a rule that can only be tested with it would not be tested
    at all in CI.
    """

    ROOM = ["alpha", "beta", "gamma"]

    def decide(self, function, arguments, tally=None, tools=None, inspections=None):
        return engine_routing.routing_decision(
            function, arguments, self.ROOM,
            tally or engine_routing._Tally(), tools, inspections,
        )

    def test_activating_a_skill_stops_the_case(self) -> None:
        decision, _ = self.decide("Skill", {"command": "alpha"})
        self.assertEqual(decision, "terminate")

    def test_the_skill_that_fired_survives_in_the_reason(self) -> None:
        # The half that cannot go missing when the message does.
        _, reason = self.decide("Skill", {"command": "alpha"})
        self.assertEqual(
            engine_routing.activation_from_limit(reason, self.ROOM), "alpha"
        )

    def test_a_skill_nobody_installed_is_still_a_decision(self) -> None:
        # A contaminated room is a routing result, not a non-event: the run
        # has to be able to say a stranger fired.
        decision, reason = self.decide("Skill", {"command": "dataviz"})
        self.assertEqual(decision, "terminate")
        self.assertEqual(
            engine_routing.activation_from_limit(reason, self.ROOM), "other:dataviz"
        )

    def test_ordinary_work_is_allowed_through(self) -> None:
        self.assertEqual(self.decide("Bash", {"command": "ls"})[0], "approve")

    def test_a_skills_survey_spends_the_inspection_budget_not_the_work_one(self) -> None:
        # Legacy's rule, and it matters: counting a survey against the work
        # budget too ends a run mid-deliberation and scores it as a missed
        # trigger. Observed doing exactly that on a real sandboxed run.
        tally = engine_routing._Tally()
        self.decide("Read", {"file_path": "/w/.claude/skills/alpha/SKILL.md"}, tally, 4, 8)
        self.assertEqual((tally.tools, tally.inspections), (0, 1))

    def test_unrelated_work_spends_the_work_budget(self) -> None:
        tally = engine_routing._Tally()
        self.decide("Bash", {"command": "pip install torch"}, tally, 4, 8)
        self.assertEqual((tally.tools, tally.inspections), (1, 0))

    def test_bookkeeping_spends_neither(self) -> None:
        tally = engine_routing._Tally()
        for name in sorted(routing.BOOKKEEPING_TOOLS):
            self.decide(name, {}, tally, 4, 8)
        self.assertEqual((tally.tools, tally.inspections), (0, 0))

    def test_the_budget_is_counted_per_case_not_per_run(self) -> None:
        # An approver is built once per task. A counter captured there counts
        # every case in the run, creeping up until it crosses the budget and
        # then terminating any case that makes a counted call before choosing.
        # Seen as four cases terminated at tallies of 10, 11, 12 and 13 --
        # consecutive across different prompts.
        self.assertIn("store()", inspect.getsource(engine_routing.routing_approver))
        self.assertNotIn(
            "tally = _Tally()\n\n    @approver",
            inspect.getsource(engine_routing.routing_approver),
        )

    def test_the_tool_call_budget_stops_a_case_that_is_rummaging(self) -> None:
        tally = engine_routing._Tally()
        decisions = [
            self.decide("Bash", {"command": f"ls {i}"}, tally, tools=2)[0]
            for i in range(4)
        ]
        self.assertEqual(decisions, ["approve", "approve", "terminate", "terminate"])

    def test_bookkeeping_calls_do_not_count_against_the_budget(self) -> None:
        # Same rule as legacy: the budget is about work, not housekeeping.
        tally = engine_routing._Tally()
        for name in sorted(routing.BOOKKEEPING_TOOLS):
            self.decide(name, {}, tally, tools=1)
        self.assertEqual(tally.tools, 0)

    def test_a_limit_reason_from_elsewhere_is_not_read_as_an_activation(self) -> None:
        self.assertIsNone(
            engine_routing.activation_from_limit("operator cancelled", self.ROOM)
        )

    def test_a_named_skill_outside_the_room_is_not_read_as_an_activation(self) -> None:
        # The room is the authority. Otherwise a stray string becomes a verdict.
        forged = engine_routing.ACTIVATION_MARK + "delta"
        self.assertIsNone(engine_routing.activation_from_limit(forged, self.ROOM))

    def test_the_approver_delegates_to_the_rule_rather_than_repeating_it(self) -> None:
        self.assertIn(
            "routing_decision(", inspect.getsource(engine_routing.routing_approver)
        )

    def test_the_host_leg_gets_no_approver(self) -> None:
        # Its CLI buffers until exit, so there is nothing to approve in time;
        # attaching one would suggest a bound that does not exist.
        self.assertIn(
            "if engine == CLAUDE_CODE", inspect.getsource(engine_routing.build_task)
        )


class TestRoutingCaseTimeoutBinds(unittest.TestCase):
    """`--case-timeout` has to reach the new legs, or it is a cap in name only.

    The flag exists so one hung prompt cannot spend the whole run -- `deadline`
    says so in its own docstring. The inspect legs originally bounded a sample
    only by the command's remaining budget, which is precisely the thing the
    flag guards against, while the report recorded `case_timeout` as though it
    had applied. A cap that is reported and not enforced is worse than none.
    """

    def tearDown(self) -> None:
        deadline.use(None)

    def test_the_flag_is_the_bound_when_the_command_has_room(self) -> None:
        deadline.use(deadline.Deadline(3000.0, command="routing"))
        self.assertEqual(engine_routing.case_time_limit(90), 90)

    def test_the_command_deadline_clips_a_longer_case_cap(self) -> None:
        # The command deadline ends the process outright, taking the report
        # with it, so a per-case cap must not outlive it.
        deadline.use(deadline.Deadline(200.0, command="routing"))
        self.assertLess(engine_routing.case_time_limit(9999), 200)

    def test_no_case_cap_falls_back_to_the_command_budget(self) -> None:
        deadline.use(deadline.Deadline(3000.0, command="routing"))
        self.assertEqual(
            engine_routing.case_time_limit(None),
            engine_behavioral.task_time_limit(deadline.active()),
        )

    def test_an_unbounded_command_still_honours_the_case_cap(self) -> None:
        deadline.use(None)
        self.assertEqual(engine_routing.case_time_limit(45), 45)

    def test_the_cli_hands_the_flag_to_the_leg(self) -> None:
        # Asserted on the source: the failure mode is the argument silently
        # not being passed, which no unit of the leg can notice.
        self.assertIn("case_timeout=args.case_timeout", inspect.getsource(cli.cmd_routing))


class TestRoutingRoomIsTheRoomThatWasAskedFor(unittest.TestCase):
    """The host routing leg isolates the config dir, or it does not run.

    The legacy engine warns and carries on, because it reads the CLI's `init`
    event and can name a user-level skill that gate-crashed the room. Neither
    inspect leg gets that event, so the same contamination would be invisible
    -- and a stray skill is offered for every prompt, so it changes every
    decision at once while the run still reports a clean accuracy.

    Observed rather than feared: a probe of this leg on a developer machine put
    roughly forty user-level skills in the room and none of the three staged.
    """

    def setUp(self) -> None:
        self.addCleanup(os.environ.pop, "ANTHROPIC_API_KEY", None)

    def test_the_host_leg_refuses_without_the_credential_that_isolates_it(self) -> None:
        os.environ.pop("ANTHROPIC_API_KEY", None)
        with self.assertRaises(SystemExit) as caught:
            engine_routing.require_isolated_room("claude-code-no-sandbox")
        message = str(caught.exception)
        self.assertIn("ANTHROPIC_API_KEY", message)
        self.assertIn("--engine claude-code", message)

    def test_the_host_leg_runs_when_it_can_isolate(self) -> None:
        os.environ["ANTHROPIC_API_KEY"] = "sk-test"
        self.assertIsNone(engine_routing.require_isolated_room("claude-code-no-sandbox"))

    def test_the_sandboxed_leg_needs_no_credential_to_have_a_clean_room(self) -> None:
        # The guest has no `~/.claude` to keep out, which is the whole reason
        # this leg is the one to prefer for routing.
        os.environ.pop("ANTHROPIC_API_KEY", None)
        self.assertIsNone(engine_routing.require_isolated_room("claude-code"))

    def test_the_host_solver_can_be_pointed_at_a_config_dir(self) -> None:
        # Without this parameter the leg reads the runner's own config dir and
        # nothing downstream can tell.
        self.assertIn(
            "config_dir", inspect.signature(engine_no_sandbox.claude_code_no_sandbox).parameters
        )


class TestRoutingReportsWhereItRan(unittest.TestCase):
    """Each leg states what contained it; none may overstate it.

    Deriving this from the engine's name is what let a run that started no
    container report `sandbox: docker, sandbox_isolated: true`. Hardcoding
    `host` was right only while no routing leg had a sandbox. Now one does, so
    the value is passed in by the leg that knows.
    """

    def setUp(self) -> None:
        self.repo = Repo(self)
        self.repo.skill("alpha", dataset=tier0_dataset("alpha"))
        self.repo.activate()
        self.written: dict = {}
        patch = mock.patch.object(
            cli, "_write_report", lambda summary, *a, **k: self.written.update(summary)
        )
        patch.start()
        self.addCleanup(patch.stop)

    def meta(self, engine: str, **containment) -> dict:
        args = cli.build_parser().parse_args(
            ["routing", "--engine", engine, "--skip-preflight"]
        )
        cli._finish_routing(
            args, [], {"alpha": None}, time.time(), isolated=True, **containment
        )
        return self.written["meta"]

    def test_a_host_leg_says_host(self) -> None:
        meta = self.meta(
            "claude-code-no-sandbox", sandbox="host", sandbox_isolated=False
        )
        self.assertEqual(meta["sandbox"], "host")
        self.assertIs(meta["sandbox_isolated"], False)

    def test_the_sandboxed_leg_names_the_provider_it_used(self) -> None:
        meta = self.meta("claude-code", sandbox="docker", sandbox_isolated=True)
        self.assertEqual(meta["sandbox"], "docker")
        self.assertIs(meta["sandbox_isolated"], True)

    def test_a_leg_that_does_not_say_what_contained_it_cannot_report(self) -> None:
        # Required keywords, so a leg added later fails at the call site
        # instead of quietly reporting a containment it never had.
        args = cli.build_parser().parse_args(["routing", "--skip-preflight"])
        with self.assertRaises(TypeError):
            cli._finish_routing(args, [], {"alpha": None}, time.time(), isolated=True)

    def test_a_legs_own_meta_cannot_overwrite_what_contained_it(self) -> None:
        meta = self.meta(
            "claude-code-no-sandbox", sandbox="host", sandbox_isolated=False,
        )
        self.assertEqual(meta["sandbox"], "host")

    def test_the_report_does_not_ask_the_provider_what_contained_a_run(self) -> None:
        # The defect in one line: `_sandbox_meta` returns `provider()`, which
        # examines nothing and returns the default string.
        self.assertNotIn("_sandbox_meta", inspect.getsource(cli._finish_routing))


class TestClaudeCliPreflightChecksBothCredentials(unittest.TestCase):
    """`claude-code-no-sandbox` uses two, so probing one proves nothing about the other.

    The real CLI is the agent and the inspect provider grades it, so a run dies
    on whichever is missing. The preflight tested the provider alone -- and for
    routing, which uses neither, it tested the provider and demanded the
    inspect extra for a leg that runs no inspect code.
    """

    def setUp(self) -> None:
        self.repo = Repo(self)
        self.repo.skill("alpha", dataset=tier0_dataset("alpha"))
        self.repo.activate()
        self.probed: list[str] = []

    def args(self, engine: str) -> argparse.Namespace:
        return cli.build_parser().parse_args(
            ["behavioral", "--engine", engine, "--model", "opus"]
        )

    def run_preflight(self, engine: str, cli_ok: bool = True) -> list[str]:
        patches = [
            mock.patch.object(cli.engine, "require", lambda *a, **k: None),
            mock.patch.object(
                cli, "check_api_reachable",
                lambda *a, **k: (self.probed.append("cli"), (cli_ok, "ok"))[1],
            ),
        ]
        probe = mock.patch(
            "skillscope.engine.models.check_reachable",
            lambda *a, **k: (self.probed.append("provider"), (True, "ok"))[1],
        )
        for patch in [*patches, probe]:
            patch.start()
            self.addCleanup(patch.stop)
        cli._prepare_graded_run(self.args(engine))
        return self.probed

    def test_it_probes_the_cli_as_well_as_the_provider(self) -> None:
        self.assertEqual(sorted(self.run_preflight("claude-code-no-sandbox")), ["cli", "provider"])

    def test_a_sandboxed_engine_probes_only_the_provider(self) -> None:
        # `claude-code` reaches the CLI inside the container through inspect's
        # own bridge, so the host's CLI credential is not what it uses.
        self.assertEqual(self.run_preflight("claude-code"), ["provider"])

    def test_an_unreachable_cli_stops_the_run(self) -> None:
        with self.assertRaises(SystemExit) as caught:
            self.run_preflight("claude-code-no-sandbox", cli_ok=False)
        self.assertIn("claude API not reachable", str(caught.exception))


class TestTheModelProbeIsBounded(unittest.TestCase):
    """The preflight must not become the hang it exists to prevent.

    Pointed at a closed port it was still running after four minutes: inspect's
    `GenerateConfig.max_retries` defaults to `None`, which retries a connection
    error without a limit, and nothing clipped the call to `--timeout`. The
    legacy probe has had both guards from the start, and says why in its own
    docstring.
    """

    def tearDown(self) -> None:
        deadline.use(None)

    def test_retries_are_off(self) -> None:
        self.assertEqual(engine_models.PROBE_RETRIES, 0)

    def test_the_probe_asks_for_that_and_a_per_attempt_timeout(self) -> None:
        source = inspect.getsource(engine_models._probe)
        self.assertIn("max_retries=PROBE_RETRIES", source)
        self.assertIn("timeout=", source)
        # Belt and braces: neither of the above covers a connect that stalls
        # before the provider's own clock starts.
        self.assertIn("fail_after", source)

    def test_the_probe_config_is_not_memoized_into_the_graded_run(self) -> None:
        # Retries off is right for a one-shot check and wrong for the run it
        # precedes, and inspect memoizes models by default.
        self.assertIn("memoize=False", inspect.getsource(engine_models._probe))

    def test_an_unbounded_command_gets_the_default(self) -> None:
        deadline.use(None)
        self.assertEqual(
            engine_models.probe_bound(), (engine_models.PROBE_TIMEOUT_S, "")
        )

    def test_a_tighter_command_timeout_wins(self) -> None:
        deadline.use(deadline.Deadline(5.0, command="behavioral"))
        seconds, _ = engine_models.probe_bound()
        self.assertLessEqual(seconds, 5.0)

    def test_a_looser_command_timeout_does_not_extend_it(self) -> None:
        deadline.use(deadline.Deadline(10_000.0, command="behavioral"))
        seconds, _ = engine_models.probe_bound()
        self.assertEqual(seconds, engine_models.PROBE_TIMEOUT_S)

    def test_an_expired_command_probes_nothing_at_all(self) -> None:
        deadline.use(deadline.Deadline(0.0, command="behavioral"))
        seconds, why = engine_models.probe_bound()
        self.assertIsNone(seconds)
        self.assertIn("--timeout", why)

    def test_an_expired_command_is_reported_rather_than_dialled(self) -> None:
        deadline.use(deadline.Deadline(0.0, command="behavioral"))
        ok, detail = engine_models.check_reachable("anthropic/claude-x")
        self.assertFalse(ok)
        self.assertIn("--timeout", detail)

    def test_mockllm_still_costs_nothing(self) -> None:
        self.assertEqual(
            engine_models.check_reachable("mockllm/model"),
            (True, "mockllm (no provider)"),
        )


class TestTheProbeSaysWhatWentWrong(unittest.TestCase):
    """A preflight whose message is unreadable has not done its job.

    Turning retries off makes tenacity raise `RetryError`, whose string form is
    `RetryError[<Future at 0x7f...>]` -- it names neither the host nor the
    failure. The point of probing early is a message on the first line.
    """

    class Future:
        def __init__(self, error: BaseException | None) -> None:
            self.error = error

        def exception(self) -> BaseException | None:
            return self.error

    def wrapper(self, error: BaseException | None) -> Exception:
        wrapped = RuntimeError("RetryError[<Future at 0x0>]")
        wrapped.last_attempt = self.Future(error)
        return wrapped

    def test_the_wrapped_error_is_what_gets_reported(self) -> None:
        cause = ConnectionError("Connection error.")
        self.assertIs(engine_models._underlying(self.wrapper(cause)), cause)

    def test_a_plain_error_is_left_alone(self) -> None:
        plain = ValueError("401 unauthorized")
        self.assertIs(engine_models._underlying(plain), plain)

    def test_an_empty_wrapper_falls_back_to_itself(self) -> None:
        empty = self.wrapper(None)
        self.assertIs(engine_models._underlying(empty), empty)

    def test_unwrapping_never_raises_on_its_own(self) -> None:
        # This runs on the failure path. An exception here would replace a
        # useful message with a traceback from the reporting code.
        class Exploding:
            def exception(self):
                raise RuntimeError("boom")

        hostile = RuntimeError("wrapped")
        hostile.last_attempt = Exploding()
        self.assertIs(engine_models._underlying(hostile), hostile)


class TestTheShippedSandboxExample(unittest.TestCase):
    """The worked example has to keep working.

    `sandbox:` was documented with no example of what the file it names looks
    like, which left the one thing a reader actually needs -- a device bound in
    and egress granted -- as an exercise. An example that drifts from the
    schema, or from what inspect requires of a compose file, is worse than
    none, so it is checked here rather than trusted.
    """

    EXAMPLE = REPO_ROOT / "examples" / "skill-with-a-device" / "evals"

    def setUp(self) -> None:
        import yaml

        self.machine = yaml.safe_load(
            (self.EXAMPLE / "machine.yml").read_text(encoding="utf-8")
        )
        self.compose = yaml.safe_load(
            (self.EXAMPLE / "compose.yaml").read_text(encoding="utf-8")
        )

    def test_the_machine_file_uses_only_keys_the_parser_knows(self) -> None:
        self.assertEqual(set(self.machine) - datasets.MACHINE_KEYS, set())

    def test_it_names_the_compose_file_that_sits_beside_it(self) -> None:
        # Resolved beside machine.yml, not at the skill root. An example that
        # got this wrong would teach the one mistake the layout invites.
        self.assertTrue((self.EXAMPLE / self.machine["sandbox"]).is_file())

    def test_the_compose_file_offers_a_service_inspect_will_use(self) -> None:
        services = self.compose["services"]
        default = "default" in services or any(
            spec.get("x-default") for spec in services.values()
        )
        self.assertTrue(default, f"no default service among {sorted(services)}")

    def test_the_container_is_told_to_stay_up(self) -> None:
        # inspect execs into a container that is already running. One that
        # exits on start fails every case on a sandbox that is not there.
        self.assertIn("command", self.compose["services"]["default"])

    def test_it_demonstrates_the_two_things_the_default_withholds(self) -> None:
        default = self.compose["services"]["default"]
        self.assertIn("devices", default)
        # Egress is granted by *not* setting this, which is worth asserting:
        # an example that carried it would grant nothing and say it did.
        self.assertNotIn("network_mode", default)


class TestModelCallsAreCountedOnce(unittest.TestCase):
    """The default engine counted every model reply twice.

    `no_sandbox` records each `assistant` stream event through
    `usage.record_stream_event`, and those same events then become the
    sample's assistant messages, which `engine.stats.record_log` counts again.
    `claude-code` has no stream to read and so was only ever counted once.

    The two sit in neighbouring columns of `tools/benchmark_engines.py`, where
    the whole point is that the numbers mean the same thing. A host leg
    reporting 2x the calls for identical work does not read as a bug, it reads
    as the sandbox being cheaper.
    """

    def setUp(self) -> None:
        usage.reset()
        self.addCleanup(usage.reset)

    @staticmethod
    def _assistant(tokens: int) -> dict:
        return {
            "type": "assistant",
            "message": {"usage": {"input_tokens": tokens, "output_tokens": tokens}},
        }

    def test_a_stream_event_adds_tokens_but_not_a_call(self) -> None:
        usage.record_stream_event(self._assistant(5))
        usage.record_stream_event(self._assistant(5))
        snapshot = usage.snapshot()
        self.assertEqual(snapshot.input_tokens, 10, "tokens must still be recorded")
        self.assertEqual(
            snapshot.calls, 0, "the stream must not also count calls -- stats does"
        )

    def test_the_log_is_the_only_thing_that_counts_calls(self) -> None:
        # Two assistant events, which become two assistant messages. One run,
        # counted by both paths the way a real host-leg case is: the answer
        # has to be 2, not 4.
        for _ in range(2):
            usage.record_stream_event(self._assistant(1))
        engine_stats.record_log(_UsageLog(assistant_messages=2))
        self.assertEqual(usage.snapshot().calls, 2)

    def test_the_result_event_still_carries_the_cost(self) -> None:
        # The one thing only the stream knows: `total_cost_usd` arrives on the
        # result event and nowhere else.
        usage.record_stream_event({"type": "result", "total_cost_usd": 0.25})
        self.assertAlmostEqual(usage.snapshot().cost_usd, 0.25)


class _UsageMessage:
    def __init__(self, role: str) -> None:
        self.role = role


class _UsageSample:
    def __init__(self, assistant_messages: int = 0, store: dict | None = None) -> None:
        self.messages = [_UsageMessage("assistant") for _ in range(assistant_messages)]
        self.store = store or {}


class _UsageLog:
    def __init__(self, assistant_messages: int = 0) -> None:
        self.stats = None
        self.samples = [_UsageSample(assistant_messages)]


class TestTheDefaultEngineReportsTheCapsItEnforces(unittest.TestCase):
    """`near_limit` was structurally zero on the engine that is the default.

    `cli.cmd_routing` recorded `max_tool_calls` / `max_inspection_calls` into
    the report's `meta` only for `claude-code`. `routing.near_a_limit` reads
    those two keys and treats a missing one as "no cap was set", so the host
    leg reported `near_limit: 0` for every run -- including cases that stopped
    *on* the cap, which is precisely what the column exists to flag.

    The host leg does enforce them: `host_stop_when_factory` applies the same
    rule as the sandboxed leg's approver, one call later, against the CLI's
    stream.
    """

    def setUp(self) -> None:
        self.repo = Repo(self)
        self.repo.skill("alpha", dataset=tier0_dataset("alpha"))
        self.repo.activate(routing_room="alpha")
        self.captured: dict = {}

        def capture(args, outcomes, routing_set, started, **kwargs):
            self.captured = kwargs.get("extra") or {}
            return 0

        for target, replacement in (
            ("skillscope.engine.routing.run", lambda *a, **k: []),
            ("skillscope.cli._finish_routing", capture),
        ):
            patch = mock.patch(target, replacement)
            patch.start()
            self.addCleanup(patch.stop)

    def _meta_for(self, engine: str, extra_argv: list[str] | None = None) -> dict:
        args = cli.build_parser().parse_args(
            ["routing", "--engine", engine, "--skip-preflight", "--model", "mockllm/model"]
            + (extra_argv or [])
        )
        cli.cmd_routing(args)
        return self.captured

    def test_the_host_leg_records_its_tool_call_cap(self) -> None:
        meta = self._meta_for("claude-code-no-sandbox", ["--max-tool-calls", "4"])
        self.assertEqual(meta.get("max_tool_calls"), 4)

    def test_the_host_leg_records_its_inspection_cap(self) -> None:
        meta = self._meta_for("claude-code-no-sandbox", ["--max-inspection-calls", "8"])
        self.assertEqual(meta.get("max_inspection_calls"), 8)

    def test_near_a_limit_can_now_fire_on_the_host_leg(self) -> None:
        # The end-to-end point: with the caps in `meta`, a case that stopped
        # one call short of one is counted. With the old `meta` this outcome
        # scored zero however close it ran.
        meta = self._meta_for("claude-code-no-sandbox", ["--max-tool-calls", "4"])
        outcome = routing.Outcome(
            id="c", category="k", skill="alpha", prompt="p", expect="alpha",
            observed="alpha", verdict="correct_trigger", passed=True,
            stop_reason="skill_activated", elapsed_s=1.0, tool_calls=4,
        )
        self.assertTrue(routing.near_a_limit(outcome, meta))

    def test_the_sandboxed_leg_still_reports_its_scaled_cap(self) -> None:
        # Unchanged, and asserted so the fix cannot have flattened the two legs
        # onto one number: the sandboxed leg is held to a scaled budget, and
        # reporting the request would measure against a threshold nobody used.
        meta = self._meta_for("claude-code", ["--max-tool-calls", "4"])
        self.assertEqual(
            meta.get("max_tool_calls"), 4 * engine_routing.SANDBOX_BUDGET_FACTOR
        )

    def test_the_reported_case_timeout_is_the_one_that_was_enforced(self) -> None:
        # `case_time_limit` clips the request to whatever `--timeout` has left,
        # so reporting the raw argument named a cap longer than any case was
        # actually held to.
        bound = deadline.Deadline(30.0, command="routing")
        previous = deadline.use(bound)
        self.addCleanup(deadline.use, previous)
        meta = self._meta_for("claude-code-no-sandbox", ["--case-timeout", "9000"])
        self.assertLess(meta["case_timeout"], 9000)


class TestTheSandboxedLegsBudgetIsNotSilentlyDropped(unittest.TestCase):
    """`--max-budget-usd` reached nothing at all on `claude-code`.

    The host leg passes the flag to the CLI, which enforces it.
    `inspect_swe.claude_code()` builds its command line from a closed set and
    accepts no passthrough, so on the sandboxed leg the value was taken,
    carried as far as `_solver`, and dropped -- while `--help` said the CLI
    enforced it. inspect's per-sample `cost_limit` is the equivalent.

    These drive a real `eval()` rather than reading source, because the first
    attempt at this handed the task a limit inspect could not price on the
    reasoning that it would be inert -- and inspect refuses the run outright.
    Only running it catches that.
    """

    # `mockllm/model` reaches no provider, so these need no credentials --
    # and it is just as unpriced as a real model, so the validation is the
    # same one. The suite runs without a key; using a real model here made
    # these pass alone and fail in the suite, on the key rather than the cap.
    MODEL = "mockllm/model"
    PRICED = {MODEL: {"input": 5.0, "output": 25.0,
                      "cache_read": 0.5, "cache_write": 6.25}}

    def setUp(self) -> None:
        patch = mock.patch.dict(os.environ, {}, clear=False)
        patch.start()
        self.addCleanup(patch.stop)
        os.environ.pop(engine_pricing.PRICING_ENV, None)
        _reset_model_pricing()
        self.addCleanup(_reset_model_pricing)
        self.logs = tempfile.mkdtemp(prefix="ss-costlimit-")

    def _run_with(self, cost_limit):
        """One trivial task through a real `eval()`, returning its status."""
        from inspect_ai import Task, eval as inspect_eval
        from inspect_ai.dataset import Sample
        from inspect_ai.solver import solver

        @solver
        def _noop():
            async def solve(state, generate):
                return state
            return solve

        task = Task(name="budget-probe", dataset=[Sample(id="c1", input="hi")],
                    solver=_noop(), cost_limit=cost_limit)
        return inspect_eval(task, model=self.MODEL,
                            display="none", log_dir=self.logs)

    def test_an_unpriced_cost_limit_refuses_the_whole_run(self) -> None:
        # The fact the fix rests on. If this ever stops being true, the
        # withholding below becomes unnecessary rather than load-bearing.
        with self.assertRaises(Exception) as caught:
            self._run_with(0.75)
        self.assertIn("cost data", str(caught.exception).lower())

    def test_so_no_limit_is_passed_when_it_cannot_be_priced(self) -> None:
        # The regression. This returned 0.75 and made `--engine claude-code`
        # unstartable on its default arguments.
        self.assertIsNone(
            engine_routing.sandbox_cost_limit("claude-code", self.MODEL, 0.75)
        )

    def test_the_sandboxed_leg_runs_without_pricing(self) -> None:
        # End to end: the limit skillscope actually produces must let a real
        # eval start. This is the assertion that would have caught the crash.
        limit = engine_routing.sandbox_cost_limit("claude-code", self.MODEL, 0.75)
        logs = self._run_with(limit)
        self.assertEqual(logs[0].status, "success")

    def test_the_limit_is_passed_once_the_operator_prices_the_model(self) -> None:
        os.environ[engine_pricing.PRICING_ENV] = json.dumps(self.PRICED)
        engine_pricing.apply()
        self.assertEqual(
            engine_routing.sandbox_cost_limit("claude-code", self.MODEL, 0.75), 0.75
        )

    def test_and_a_priced_run_still_starts(self) -> None:
        os.environ[engine_pricing.PRICING_ENV] = json.dumps(self.PRICED)
        engine_pricing.apply()
        limit = engine_routing.sandbox_cost_limit("claude-code", self.MODEL, 0.75)
        self.assertEqual(limit, 0.75)
        self.assertEqual(self._run_with(limit)[0].status, "success")

    def test_the_host_leg_never_gets_one(self) -> None:
        # It has a real cap already -- the CLI's own flag. Two limits for one
        # budget would stop a case at half of it.
        os.environ[engine_pricing.PRICING_ENV] = json.dumps(self.PRICED)
        engine_pricing.apply()
        self.assertIsNone(
            engine_routing.sandbox_cost_limit("claude-code-no-sandbox", self.MODEL, 0.75)
        )

    def test_a_disabled_budget_sets_no_limit(self) -> None:
        self.assertIsNone(engine_routing.sandbox_cost_limit("claude-code", self.MODEL, 0))

    def _built_cost_limit(self, engine):
        # The task `build_task` returns, not `sandbox_cost_limit` on its own:
        # writing `cost_limit=None` at the call site left every test above
        # green. The solver is stubbed because `inspect_swe` is an extra and
        # this is about the limit, not the agent.
        from inspect_ai.solver import solver

        @solver
        def _noop():
            async def solve(state, generate):
                return state
            return solve

        case = datasets.Case(id="c1", skill="alpha", prompt="p",
                             skill_should_trigger=True)
        with mock.patch.object(engine_routing, "_solver", lambda *a, **k: _noop()):
            task = engine_routing.build_task(
                [case], {"alpha": Path("alpha")}, self.MODEL, "high", engine,
                max_budget_usd=0.75,
            )
        return task.cost_limit

    def test_the_task_carries_the_limit_once_priced(self) -> None:
        os.environ[engine_pricing.PRICING_ENV] = json.dumps(self.PRICED)
        engine_pricing.apply()
        self.assertEqual(self._built_cost_limit(engine_routing.CLAUDE_CODE), 0.75)

    def test_the_task_carries_none_when_it_cannot_be_priced(self) -> None:
        self.assertIsNone(self._built_cost_limit(engine_routing.CLAUDE_CODE))

    def test_behaviour_and_report_cannot_disagree(self) -> None:
        # `max_budget_can_bind` and the decision to pass a limit are the same
        # question. Asked twice, they could drift; asked once, they cannot.
        for priced in (False, True):
            with self.subTest(priced=priced):
                if priced:
                    os.environ[engine_pricing.PRICING_ENV] = json.dumps(self.PRICED)
                    engine_pricing.apply()
                passed = engine_routing.sandbox_cost_limit(
                    "claude-code", self.MODEL, 0.75
                ) is not None
                self.assertEqual(passed, engine_models.cost_limit_binds(self.MODEL))


class TestKeepLogsKeepsLogs(unittest.TestCase):
    """`--keep-logs` was declared, passed by CI, and read by nothing.

    Both workflows pass `--keep-logs routing-logs` and then upload that folder,
    so a job that asked to keep its transcripts uploaded whatever
    `.skillscope/logs` happened to hold -- and the step stayed green either
    way, which is why it survived.
    """

    def setUp(self) -> None:
        self.seen: dict = {}

        def fake_eval(task, **kwargs):
            self.seen = kwargs
            return []

        self.fake_eval = fake_eval

    def _log_dir_for(self, log_dir: str | None) -> str:
        case = datasets.Case(
            id="c1", skill="alpha", prompt="p", skill_should_trigger=True,
        )
        engine_routing._evaluate(
            self.fake_eval, [case], {"alpha": Path("alpha")}, "mockllm/model",
            "high", "claude-code-no-sandbox", "mockllm/model", None,
            log_dir=log_dir,
        )
        return self.seen["log_dir"]

    def test_the_flag_chooses_the_transcript_directory(self) -> None:
        self.assertEqual(self._log_dir_for("routing-logs"), "routing-logs")

    def test_without_the_flag_the_default_is_unchanged(self) -> None:
        self.assertEqual(
            self._log_dir_for(None), str(Path(".skillscope") / "logs")
        )

    def test_the_cli_hands_the_flag_down(self) -> None:
        self.assertIn("log_dir=args.keep_logs", inspect.getsource(cli.cmd_routing))

    def test_jobs_reaches_inspect_as_max_samples(self) -> None:
        # Behavioural. Reverting `max_samples=jobs` to `None` used to leave the
        # whole suite green, because nothing asserted the value arriving.
        case = datasets.Case(
            id="c1", skill="alpha", prompt="p", skill_should_trigger=True,
        )
        engine_routing._evaluate(
            self.fake_eval, [case], {"alpha": Path("alpha")}, "mockllm/model",
            "high", "claude-code-no-sandbox", "mockllm/model", None, jobs=7,
        )
        self.assertEqual(self.seen.get("max_samples"), 7)

    def test_no_jobs_means_inspect_decides(self) -> None:
        case = datasets.Case(
            id="c1", skill="alpha", prompt="p", skill_should_trigger=True,
        )
        engine_routing._evaluate(
            self.fake_eval, [case], {"alpha": Path("alpha")}, "mockllm/model",
            "high", "claude-code-no-sandbox", "mockllm/model", None, jobs=0,
        )
        self.assertIsNone(self.seen.get("max_samples"))


class TestAJudgeThatNeverAnsweredIsNotASkillThatEarnedIt(
    unittest.IsolatedAsyncioTestCase
):
    """A grader that could not answer used to be reported as the agent failing.

    `judge.grade` returned `(False, "judge skipped: ...")` when the sandbox
    would not list, and `(False, "judge gave no JSON verdict: ...")` when the
    grader answered in prose. Both are statements about the run, and both
    arrived as a check that simply failed.

    In `behavioral` that is merely a red case. In `staleness` it is the
    headline: `answered()` keeps any attempt without an `error`, so a baseline
    whose judge broke counted as a baseline that genuinely failed, which is
    `earns_it`, and a graded run whose judge broke counted as a skill doing
    harm. The two verdicts the command exists to produce were the two a
    grader hiccup manufactured.
    """

    async def test_a_sandbox_that_will_not_list_is_not_a_verdict(self) -> None:
        async def _boom():
            raise engine_tools.ListingFailed("no container")

        with mock.patch.object(engine_judge, "tools_list_paths", _boom):
            with self.assertRaises(engine_judge.Ungradable):
                await engine_judge.grade("it wrote a file", object(), must_happen=True)

    async def test_a_grader_answering_in_prose_is_not_a_verdict(self) -> None:
        # The polarity is why this one matters most. On `must_happen=False` a
        # `False` asserts the forbidden thing *happened*, so a grader that
        # rambled used to be reported as the agent having done it.
        async def _none():
            return []

        class _Model:
            async def generate(self, _messages):
                return types.SimpleNamespace(completion="I could not decide.")

        with mock.patch.object(engine_judge, "tools_list_paths", _none), \
             mock.patch("inspect_ai.model.get_model", lambda *a, **k: _Model()):
            with self.assertRaises(engine_judge.Ungradable):
                await engine_judge.grade(
                    "it called a cloud API", _JudgeState(), must_happen=False
                )


class _JudgeState:
    """The little of `TaskState` that `judge.grade` reads to build its evidence."""

    messages: list = []
    output = None


class TestAnUngradedCheckIsAnErrorNotAFailure(unittest.TestCase):
    """The attempt is unanswerable, not failed, and the difference is the point.

    A side passes only by meeting *every* positive claim, so one claim with no
    verdict leaves the side undecidable rather than negative. Routed through
    `error` because that is the channel `staleness.answered` already drops, and
    because it puts the fault in the errors column where it gets triaged as
    infrastructure instead of read as the skill violating an expectation.
    """

    @staticmethod
    def _case(case_id: str):
        return datasets.Case(
            id=case_id, skill="alpha", prompt="p", skill_should_trigger=True,
        )

    @staticmethod
    def _log(checks):
        sample = types.SimpleNamespace(
            id="c1",
            scores={"s": types.SimpleNamespace(
                metadata={engine_scorers.CHECKS: checks}
            )},
            error=None,
            total_time=1.0,
        )
        return types.SimpleNamespace(
            status="success", error=None, samples=[sample]
        )

    def test_a_check_nobody_graded_errors_the_attempt(self) -> None:
        log = self._log([
            {"kind": "expected_behavior", "expectation": "e", "passed": False,
             "detail": "could not list the sandbox -- no container",
             "graded": False},
        ])
        outcome = engine_behavioral._outcomes(log, "alpha", [self._case("c1")])[0]
        self.assertIn("could not be graded", outcome.error or "")
        self.assertFalse(outcome.passed)

    def test_an_ordinary_failure_is_still_a_failure(self) -> None:
        # The other direction, and the one a careless fix breaks: a case that
        # genuinely failed its expectation must stay a failure, not become an
        # error that `staleness` then declines to count at all.
        log = self._log([
            {"kind": "expected_behavior", "expectation": "e", "passed": False,
             "detail": "judge: it did not", "graded": True},
        ])
        outcome = engine_behavioral._outcomes(log, "alpha", [self._case("c1")])[0]
        self.assertIsNone(outcome.error)
        self.assertFalse(outcome.passed)

    def test_a_check_from_an_older_log_reads_as_graded(self) -> None:
        # Logs written before `graded` existed have no such key, and must not
        # all become ungraded the moment this lands.
        self.assertTrue(engine_scorers.graded({"passed": True, "kind": "k"}))
        log = self._log([{"kind": "k", "expectation": "e", "passed": True,
                          "detail": ""}])
        outcome = engine_behavioral._outcomes(log, "alpha", [self._case("c1")])[0]
        self.assertIsNone(outcome.error)
        self.assertTrue(outcome.passed)


class TestABrokenJudgeOnTheBaselineIsNotEvidenceAboutTheSkill(unittest.TestCase):
    """The regression itself, stated as the verdict it used to manufacture.

    This is the one that would have shipped: a baseline attempt whose grader
    never answered, paired against a graded attempt that passed, reported as
    `earns_it` -- the skill credited for a case the baseline was never
    actually asked.
    """

    # Both halves are built by running `_outcomes` over a log, not by handing
    # `pair` an outcome with `error` already set. Setting it by hand tests
    # that `classify` honours an error it was given, which was never the bug
    # and passes with the fix reverted. The claim here is about the chain: an
    # ungraded check has to *become* that error before `pair` ever sees it.
    #
    # The module-level `_outcome` helper is used where a plain outcome is
    # wanted, rather than a method of this class: `self._outcome` is where
    # `unittest.TestCase` keeps the running test's `_Outcome`, so a helper by
    # that name is shadowed during the run while looking right on the class.

    @staticmethod
    def _side(check: dict) -> list:
        sample = types.SimpleNamespace(
            id="c1",
            scores={"s": types.SimpleNamespace(
                metadata={engine_scorers.CHECKS: [check]}
            )},
            error=None,
            total_time=1.0,
        )
        log = types.SimpleNamespace(status="success", error=None, samples=[sample])
        case = datasets.Case(
            id="c1", skill="alpha", prompt="p", skill_should_trigger=True,
        )
        return engine_behavioral._outcomes(log, "alpha", [case])

    def test_a_baseline_nobody_could_grade_comes_out_ungraded(self) -> None:
        with_skill = self._side(
            {"kind": "expected_behavior", "expectation": "e", "passed": True,
             "detail": "judge: it did", "graded": True}
        )
        without = self._side(
            {"kind": "expected_behavior", "expectation": "e", "passed": False,
             "detail": "could not list the sandbox -- no container",
             "graded": False}
        )
        comparison = staleness.pair(with_skill, without)[0]
        self.assertEqual(
            comparison.verdict, "ungraded",
            "a baseline whose judge never answered is not a baseline that failed",
        )

    def test_a_baseline_that_really_failed_is_still_graded(self) -> None:
        # The control. Without it the fix could pass by calling everything
        # ungraded, which would make the command useless rather than wrong.
        #
        # Asserted as "graded, and the skill is the side that passed" rather
        # than as a verdict name: which name a case like this carries is what
        # the taxonomy collapse is about, and this test is about the judge.
        with_skill = self._side(
            {"kind": "expected_behavior", "expectation": "e", "passed": True,
             "detail": "judge: it did", "graded": True}
        )
        without = self._side(
            {"kind": "expected_behavior", "expectation": "e", "passed": False,
             "detail": "judge: it did not", "graded": True}
        )
        comparison = staleness.pair(with_skill, without)[0]
        self.assertNotEqual(comparison.verdict, "ungraded")
        self.assertEqual((comparison.passes_with, comparison.passes_without), (1, 0))


class TestOneBadSampleDoesNotFailTheWholeBatch(unittest.TestCase):
    """A behavioral batch discarded every case it had already graded.

    inspect sets `log.status` to `error` when any sample raises, and
    `behavioral._outcomes` returned one failure per case on that condition --
    so a single container that would not start turned a skill's whole report
    into a total failure, including cases that had already scored and been
    paid for. `engine/routing.py` never did this, for the same reason.
    """

    @staticmethod
    def _case(case_id: str):
        return datasets.Case(
            id=case_id, skill="alpha", prompt="p", skill_should_trigger=True,
        )

    def _log(self, status: str):
        log = types.SimpleNamespace()
        log.status = status
        log.error = None
        good = types.SimpleNamespace(
            id="good", scores={"s": types.SimpleNamespace(
                metadata={engine_scorers.CHECKS: [{"passed": True, "kind": "k",
                                                   "detail": "d"}]}
            )}, error=None, total_time=1.0,
        )
        bad = types.SimpleNamespace(
            id="bad", scores={}, error=types.SimpleNamespace(message="boom"),
            total_time=0.0,
        )
        log.samples = [good, bad]
        return log

    def test_a_graded_case_survives_its_neighbour_erroring(self) -> None:
        outcomes = engine_behavioral._outcomes(
            self._log("error"), "alpha", [self._case("good"), self._case("bad")]
        )
        passed = {o.id: o.passed for o in outcomes}
        self.assertTrue(passed["good"], "a case that scored must keep its result")
        self.assertFalse(passed["bad"])

    def test_a_task_with_no_samples_still_fails_every_case(self) -> None:
        # The other direction. An infrastructure failure that produced nothing
        # must not render as "every expectation met".
        log = types.SimpleNamespace(status="error", error=None, samples=[])
        outcomes = engine_behavioral._outcomes(
            log, "alpha", [self._case("a"), self._case("b")]
        )
        self.assertEqual(len(outcomes), 2)
        self.assertFalse(any(o.passed for o in outcomes))

    def test_a_case_inspect_never_reported_is_still_accounted_for(self) -> None:
        # Silence would read as a smaller, cleaner run rather than a partial
        # one -- now that a partial log is kept, this is the gap that opens.
        outcomes = engine_behavioral._outcomes(
            self._log("error"),
            "alpha",
            [self._case("good"), self._case("bad"), self._case("never-ran")],
        )
        missing = [o for o in outcomes if o.id == "never-ran"]
        self.assertEqual(len(missing), 1)
        self.assertFalse(missing[0].passed)
        self.assertIn("no sample", missing[0].error or "")

    def test_inspect_is_told_not_to_abandon_the_task(self) -> None:
        # The other half: without this inspect stops the task at the first bad
        # sample, so the later cases never run at all and `_outcomes` has
        # nothing to keep.
        self.assertIn("fail_on_error=False", inspect.getsource(engine_behavioral.run))


class TestTheHookContractSurvivedTheMigration(unittest.TestCase):
    """All three hook arguments changed meaning without the contract changing.

    `workspace` became `tools.workdir()` -- `None` off-container, the *string*
    `/workspace` on it -- where the retired engine passed a real local
    directory and asserted it was not `None`. `case` became `state.metadata`,
    a dict, where the retired engine passed the `Case` object: `case.id` and
    `case.prompt` are both documented, and both raised `AttributeError`.

    The example in `docs/authoring-evals.md` calls
    `sources.resolve(skill, workspace)`, whose parameter is annotated `Path`.
    It raised `TypeError` on both engines.
    """

    def setUp(self) -> None:
        self.store = _FakeStore()
        patch = mock.patch("inspect_ai.util.store", lambda: self.store)
        patch.start()
        self.addCleanup(patch.stop)
        self.addCleanup(engine_hooks._discard_workspace)

    def test_the_workspace_is_a_real_directory(self) -> None:
        workspace = engine_hooks.case_workspace()
        self.assertIsInstance(workspace, Path)
        self.assertTrue(workspace.is_dir())

    def test_the_same_case_gets_the_same_directory(self) -> None:
        # `setup` and `teardown` must agree about where the hook worked.
        self.assertEqual(
            engine_hooks.case_workspace(), engine_hooks.case_workspace()
        )

    def test_the_directory_supports_what_the_docs_do_with_it(self) -> None:
        # The documented example is `sources.resolve(skill, workspace)`, which
        # does `cache_dir / name`. That is the operation that was raising.
        workspace = engine_hooks.case_workspace()
        self.assertTrue(str(workspace / "clone"))

    def test_the_directory_is_removed_afterwards(self) -> None:
        workspace = engine_hooks.case_workspace()
        engine_hooks._discard_workspace()
        self.assertFalse(workspace.exists())

    def test_the_case_argument_is_the_case_object(self) -> None:
        case = datasets.Case(
            id="c1", skill="alpha", prompt="the prompt",
            skill_should_trigger=True,
        )
        state = types.SimpleNamespace(sample_id="c1", metadata={})
        resolved = engine_hooks._case_for(state, [case])
        self.assertIs(resolved, case)
        self.assertEqual(resolved.id, "c1")
        self.assertEqual(resolved.prompt, "the prompt")

    def test_a_hook_with_only_setup_still_gets_its_directory_cleaned(self) -> None:
        # `setup` is handed a real path now, so something has to delete it.
        # Without this a run of N cases left N temp directories behind.
        module = types.ModuleType("hooks_setup_only")
        module.setup = lambda workspace, case, ctx: None
        self.assertIsNotNone(engine_hooks.cleanup_fn(module, "alpha", []))

    def test_a_hook_with_neither_entry_point_gets_nothing(self) -> None:
        self.assertIsNone(
            engine_hooks.cleanup_fn(types.ModuleType("empty"), "alpha", [])
        )


class _FakeStore:
    def __init__(self) -> None:
        self._data: dict = {}

    def get(self, key, default=None):
        return self._data.get(key, default)

    def set(self, key, value) -> None:
        self._data[key] = value


class TestTheRoomCheckIsBackAndSaysWhenItDidNotRun(unittest.TestCase):
    """Nothing verified that the skills a run asked for were installed.

    `Outcome.visible_skills` and `extra_skills` were read in three places and
    assigned in none, so both warnings were structurally unreachable: a skill
    that failed to install scored as `missed_trigger`, which reads as a
    description that did not attract its prompt, and a stray `~/.claude/skills`
    entry joining every case went unmentioned.

    Only the host leg can answer -- the check reads the CLI's session-init
    event, and `claude-code` drives the CLI through `inspect_swe`, which does
    not surface one. So the report says the check did not run rather than
    letting its silence read as a verified room.
    """

    ROOM = ["alpha", "beta"]
    META = {"skills": ROOM, "model": "mockllm/model", "effort": "high"}

    def _init_event(self, skills: list[str]) -> dict:
        return {"type": "system", "subtype": "init", "skills": skills}

    def test_the_installed_skills_are_recorded(self) -> None:
        self.assertEqual(
            routing.init_skills(self._init_event(["alpha", "beta"]), self.ROOM),
            ["alpha", "beta"],
        )

    def test_a_skill_that_did_not_install_is_missing_from_the_report(self) -> None:
        visible = routing.init_skills(self._init_event(["alpha"]), self.ROOM)
        self.assertEqual(visible, ["alpha"])
        summary = routing.summarize(
            [self._an_outcome(visible_skills=visible)], self.ROOM, self.META
        )
        self.assertEqual(summary["skills_missing_from_session"], ["beta"])

    def test_a_stray_runner_skill_is_reported(self) -> None:
        extra = routing.init_extra_skills(
            self._init_event(["alpha", "beta", "someones-own-skill"]), self.ROOM
        )
        self.assertEqual(extra, ["someones-own-skill"])

    def test_a_leg_that_cannot_look_is_not_reported_as_clean(self) -> None:
        # The distinction the whole thing turns on. With no `visible_skills`,
        # `skills_missing_from_session` is empty -- and an empty list looked
        # exactly like a verified room.
        summary = routing.summarize(
            [self._an_outcome(visible_skills=[])], self.ROOM, self.META
        )
        self.assertEqual(summary["skills_missing_from_session"], [])
        self.assertEqual(summary["room_checked_cases"], 0)
        self.assertIn("the room was not verified", routing.render_markdown(summary).lower())

    def test_a_leg_that_did_look_is_not_told_the_room_was_unverified(self) -> None:
        summary = routing.summarize(
            [self._an_outcome(visible_skills=["alpha", "beta"])], self.ROOM, self.META
        )
        self.assertEqual(summary["room_checked_cases"], 1)
        self.assertNotIn(
            "the room was not verified", routing.render_markdown(summary).lower()
        )

    def test_the_host_leg_records_the_room_off_the_stream(self) -> None:
        state = types.SimpleNamespace(store=_FakeStore())
        engine_no_sandbox._record_room(
            state, self._init_event(["alpha", "extra-one"]), self.ROOM
        )
        self.assertEqual(
            state.store.get(engine_no_sandbox.VISIBLE_SKILLS_KEY), ["alpha"]
        )
        self.assertEqual(
            state.store.get(engine_no_sandbox.EXTRA_SKILLS_KEY), ["extra-one"]
        )

    def test_a_non_init_event_records_nothing(self) -> None:
        state = types.SimpleNamespace(store=_FakeStore())
        engine_no_sandbox._record_room(
            state, {"type": "assistant", "message": {}}, self.ROOM
        )
        self.assertIsNone(state.store.get(engine_no_sandbox.VISIBLE_SKILLS_KEY))

    def test_the_host_leg_records_the_room_while_reading_its_stream(self) -> None:
        # Behavioural, not `getsource`. The previous guard asserted that
        # `room_names=` appeared in `_solver`; deleting the `_record_room(...)`
        # call that consumes it left all 490 tests passing, which is the exact
        # original bug surviving its own regression test.
        state = types.SimpleNamespace(store=_FakeStore())
        events = [
            {"type": "system", "subtype": "init",
             "skills": ["alpha", "a-stray-runner-skill"], "tools": ["Skill"]},
            {"type": "assistant", "message": {"content": []}},
        ]
        for event in events:
            engine_no_sandbox._record_room(state, event, self.ROOM)
        self.assertEqual(
            state.store.get(engine_no_sandbox.VISIBLE_SKILLS_KEY), ["alpha"]
        )

    @staticmethod
    def _an_outcome(**kwargs):
        defaults = dict(
            id="c", category="k", skill="alpha", prompt="p", expect="alpha",
            observed="alpha", verdict="correct_trigger", passed=True,
            stop_reason="skill_activated", elapsed_s=1.0, tool_calls=1,
        )
        defaults.update(kwargs)
        return routing.Outcome(**defaults)


_STUB_CLAUDE = r'''
import json, os, sys

if "--help" in sys.argv:
    print("--max-budget-usd --no-session-persistence")
    sys.exit(0)
prompt = sys.stdin.read()
# What the agent would have seen, for tests that need to know: the prompt it was
# given, and every PREREQ_* variable with whether the path it names exists. One
# file per process: agents run concurrently, and appends to one shared file are
# not atomic on Windows, so a record could be lost.
record = os.environ.get("STUB_CLAUDE_RECORD")
if record:
    seen = {k: v for k, v in os.environ.items() if k.startswith("PREREQ_")}
    os.makedirs(record, exist_ok=True)
    with open(os.path.join(record, f"{os.getpid()}.json"), "w", encoding="utf-8") as out:
        out.write(json.dumps({
            "argv": sys.argv[1:],
            "prompt": prompt,
            "env": seen,
            "exists": {k: os.path.exists(v) for k, v in seen.items()},
        }) + "\n")
for event in [
    {"type": "system", "subtype": "init",
     "skills": ["alpha", "a-stray-runner-skill"], "tools": ["Skill"]},
    {"type": "assistant", "message": {
        "usage": {"input_tokens": 11, "output_tokens": 7},
        "content": [{"type": "tool_use", "id": "t1", "name": "Skill",
                     "input": {"skill": "alpha"}}]}},
    {"type": "result", "subtype": "success", "result": "done",
     "total_cost_usd": 0.01},
]:
    print(json.dumps(event), flush=True)
'''


def _stub_claude_on_path(test: unittest.TestCase) -> None:
    """Put a `claude` that replays a fixed stream first on PATH for `test`.

    A script rather than a mock, so the solver's own `shutil.which`, subprocess
    and stream parsing all run. Windows resolves `claude` through PATHEXT, so
    there the shim in front of the script is a `.cmd` rather than `/bin/sh`.
    """
    bin_dir = Path(tempfile.mkdtemp(prefix="ss-stub-claude-"))
    test.addCleanup(shutil.rmtree, bin_dir, True)
    script = bin_dir / "claude_stub.py"
    script.write_text(_STUB_CLAUDE, encoding="utf-8")
    if os.name == "nt":
        (bin_dir / "claude.cmd").write_text(
            f'@"{sys.executable}" "{script}" %*\r\n', encoding="utf-8"
        )
    else:
        # A shell shim rather than a `#!python` line, which breaks on an
        # interpreter path with a space or past the kernel's length limit.
        shim = bin_dir / "claude"
        shim.write_text(
            f'#!/bin/sh\nexec "{sys.executable}" "{script}" "$@"\n', encoding="utf-8"
        )
        shim.chmod(0o755)
    patch = mock.patch.dict(
        os.environ,
        {"PATH": f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}"},
    )
    patch.start()
    test.addCleanup(patch.stop)


class TestTheDefaultEngineRunsACase(unittest.TestCase):
    """The host leg's solver, driven end to end against a stub `claude`.

    Nothing else in the suite runs it. The sandbox job uses a stub *solver*,
    and every other test here reaches a piece of it -- the room recorder, the
    stream parser -- by calling that piece directly. So when a dead-code sweep
    dropped `usage` from `agent.py`'s imports, the solver's
    `legacy_agent.usage.record_stream_event` raised on the first event of
    every case on the default engine, and all 487 tests still passed. F401
    cannot see an attribute reached through another module either.
    """

    def setUp(self) -> None:
        _stub_claude_on_path(self)
        env = mock.patch.dict(
            os.environ,
            {engine_sandbox.SANDBOX_ENV: "local",
             # Lets the leg isolate its config dir; the stub never reads it.
             "ANTHROPIC_API_KEY": "sk-test-not-a-key"},
        )
        env.start()
        self.addCleanup(env.stop)
        usage.reset()
        self.addCleanup(usage.reset)
        self.root = Path(tempfile.mkdtemp(prefix="ss-host-leg-"))
        self.addCleanup(shutil.rmtree, self.root, True)
        alpha = self.root / "alpha"
        alpha.mkdir()
        (alpha / "SKILL.md").write_text(
            "---\nname: alpha\ndescription: does alpha things\n---\n",
            encoding="utf-8",
        )
        self.room = {"alpha": alpha}

    def _run(self):
        case = datasets.Case(
            id="c1", skill="alpha", prompt="do the alpha thing",
            skill_should_trigger=True,
        )
        with contextlib.redirect_stdout(io.StringIO()):
            return engine_routing.run(
                [case], self.room, "mockllm/model", "high",
                engine_routing.NO_SANDBOX, log_dir=str(self.root / "logs"),
            )

    def test_a_case_is_graded_rather_than_errored(self) -> None:
        [outcome] = self._run()
        self.assertFalse(outcome.error, outcome.error)
        self.assertEqual(outcome.observed, "alpha")
        self.assertTrue(outcome.passed)

    def test_the_room_is_recorded_from_the_stream_it_read(self) -> None:
        # The call site, not the helper: `_record_room` is tested on its own
        # above, and that test kept passing when the solver stopped calling it.
        [outcome] = self._run()
        self.assertEqual(outcome.visible_skills, ["alpha"])
        self.assertEqual(outcome.extra_skills, ["a-stray-runner-skill"])

    def test_the_tokens_it_spent_are_counted(self) -> None:
        self._run()
        self.assertEqual(usage.snapshot().input_tokens, 11)
        self.assertEqual(usage.snapshot().output_tokens, 7)

    def test_a_stop_that_left_no_log_still_reports_the_case(self) -> None:
        bound = deadline.Deadline(600.0, command="routing")
        bound.interrupted = True
        previous = deadline.use(bound)
        self.addCleanup(deadline.use, previous)
        with mock.patch.object(engine_routing, "_evaluate", lambda *a, **k: []):
            [outcome] = self._run()
        self.assertIn("exceeded --timeout", outcome.error)



class TestAStoppedRunKeepsWhatItFinished(unittest.TestCase):
    """Every `eval()` call site reads back the log of a run the deadline stopped.

    inspect writes that log and returns `[]`, so a call site that went back to
    calling `eval()` directly would drop every finished case -- and the
    subprocess test above, which calls `run_eval` itself, would not notice.
    Each test here swaps in an `eval()` that does exactly what inspect does:
    writes a real log for the task it was given, then returns nothing.
    """

    def setUp(self) -> None:
        # Armed but not yet fired: each fake fires it from inside `eval()`,
        # which is where the graceful stage lands. Fired up front, the guard
        # that starts no new skill would skip the run being tested.
        self.bound = deadline.Deadline(600.0, command="routing")
        previous = deadline.use(self.bound)
        self.addCleanup(deadline.use, previous)
        self.logs = tempfile.mkdtemp(prefix="ss-stopped-")
        self.addCleanup(shutil.rmtree, self.logs, True)
        # A real skill, because the run reads its evals/machine.yml before
        # building the task that these tests replace.
        repo = Repo(self)
        repo.skill("alpha", dataset=tier0_dataset("alpha"))
        repo.activate()
        self.case = datasets.Case(id="c1", skill="alpha", prompt="p",
                                  skill_should_trigger=True, files_exist=["x"])
        for patch in (mock.patch.object(engine_sandbox, "require_provider"),
                      contextlib.redirect_stdout(io.StringIO())):
            patch.__enter__()
            self.addCleanup(patch.__exit__, None, None, None)

    @staticmethod
    def _eval_that_keeps_its_log_to_itself(case_ids):
        from inspect_ai import Task, eval as real_eval
        from inspect_ai.dataset import Sample
        from inspect_ai.solver import solver

        @solver
        def _noop():
            async def solve(state, generate):
                return state
            return solve

        def fake_eval(task, *, log_dir, metadata=None, **_):
            real_eval(
                Task(name=task.name, solver=_noop(),
                     dataset=[Sample(id=i, input="x") for i in case_ids]),
                model="mockllm/model", log_dir=log_dir, display="none",
                metadata=metadata,
            )
            deadline.active().interrupted = True
            return []

        return fake_eval

    def _stopped_with_nothing_written(self, task, **_):
        self.bound.interrupted = True
        return []

    def _a_task(self, name):
        return lambda *a, **k: types.SimpleNamespace(name=name)

    def test_routing_reads_it_back(self) -> None:
        with mock.patch.object(engine_routing, "build_task", self._a_task("routing")):
            logs = engine_routing._evaluate(
                self._eval_that_keeps_its_log_to_itself(["c1"]), [self.case],
                {"alpha": Path("alpha")}, "mockllm/model", "high",
                engine_routing.NO_SANDBOX, "mockllm/model", None,
                log_dir=self.logs,
            )
        self.assertEqual([s.id for log in logs for s in log.samples], ["c1"])

    def test_behavioral_reads_it_back(self) -> None:
        with mock.patch.object(engine_behavioral, "build_task",
                               self._a_task("behavioral-alpha")), \
                mock.patch("inspect_ai.eval",
                           self._eval_that_keeps_its_log_to_itself(["c1"])):
            [outcome] = engine_behavioral.run(
                ["alpha"], [self.case], "mockllm/model", "high",
                solver_factory=None, log_dir=self.logs,
            )
        self.assertNotIn("exceeded --timeout", outcome.error or "",
                         "graded from nothing rather than from the log")

    def test_the_sandboxed_leg_reads_it_back(self) -> None:
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(mock.patch.object(engine_verify, "require"))
        stack.enter_context(mock.patch.object(
            engine_verify, "build_task", self._a_task("claude-code-alpha")))
        stack.enter_context(mock.patch(
            "inspect_ai.eval", self._eval_that_keeps_its_log_to_itself(["c1"])))
        # Its log directory is fixed, so the run happens somewhere disposable.
        stack.enter_context(_chdir(self.logs))
        [outcome] = engine_verify.run(["alpha"], [self.case], "mockllm/model", "high")
        self.assertNotIn("exceeded --timeout", outcome.error or "",
                         "graded from nothing rather than from the log")

    def test_the_sandboxed_leg_starts_no_new_skill_after_a_stop(self) -> None:
        # The twin of behavioral's guard, which has its own test above.
        self.bound.interrupted = True
        with mock.patch.object(engine_verify, "require"), \
                mock.patch.object(engine_behavioral, "run_eval",
                                  mock.Mock(side_effect=AssertionError("started"))):
            [outcome] = engine_verify.run(["alpha"], [self.case], "mockllm/model", "high")
        self.assertIn("exceeded --timeout", outcome.error)

    def _stopped_beside(self, other_run):
        """A stopped `behavioral-alpha` whose log directory `other_run` shares."""
        ours = self._eval_that_keeps_its_log_to_itself(["c1"])

        def eval_beside_another(task, *, log_dir, **kwargs):
            other_run(log_dir)
            return ours(task, log_dir=log_dir, **kwargs)

        logs = engine_behavioral.run_eval(
            eval_beside_another, types.SimpleNamespace(name="behavioral-alpha"),
            log_dir=self.logs,
        )
        return sorted(s.id for log in logs for s in log.samples)

    def test_another_run_of_the_same_task_is_not_taken_for_this_one(self) -> None:
        # The default directory is shared by every run from one checkout, and
        # routing's task is always `routing`, so a name match is not enough:
        # a parity run of both engines writes two `routing` logs side by side.
        theirs = self._eval_that_keeps_its_log_to_itself(["somebody-else"])
        self.assertEqual(self._stopped_beside(lambda log_dir: theirs(
            types.SimpleNamespace(name="behavioral-alpha"), log_dir=log_dir
        )), ["c1"])

    def test_an_earlier_run_of_the_same_task_is_not_taken_for_this_one(self) -> None:
        # The normal state of `.skillscope/logs`: every past run of this skill.
        earlier = self._eval_that_keeps_its_log_to_itself(["from-last-week"])
        earlier(types.SimpleNamespace(name="behavioral-alpha"), log_dir=self.logs)
        self.bound.interrupted = False
        self.assertEqual(self._stopped_beside(lambda log_dir: None), ["c1"])

    def test_an_interrupt_that_escapes_eval_is_still_the_stop(self) -> None:
        # In `eval()`'s own setup the interrupt surfaces as an exception, and
        # on 3.10 anyio can surface it as `CancelledError`.
        for raised in (KeyboardInterrupt, asyncio.CancelledError):
            with self.subTest(raised=raised.__name__):
                def interrupted(task, **_):
                    deadline.active().interrupted = True
                    raise raised()

                # Caught here, because a `KeyboardInterrupt` that escapes
                # would abort the test runner rather than fail this test.
                try:
                    logs = engine_behavioral.run_eval(
                        interrupted, types.SimpleNamespace(name="t"),
                        log_dir=self.logs,
                    )
                except BaseException as exc:
                    self.fail(f"the stop escaped as {type(exc).__name__}")
                self.assertEqual(logs, [])

    def test_an_interrupt_with_no_stop_behind_it_is_not_swallowed(self) -> None:
        # The operator's Ctrl-C still ends the command.
        def interrupted(task, **_):
            raise KeyboardInterrupt

        with self.assertRaises(KeyboardInterrupt):
            engine_behavioral.run_eval(
                interrupted, types.SimpleNamespace(name="t"), log_dir=self.logs
            )

    def test_the_sandboxed_leg_reports_a_stop_that_left_no_log(self) -> None:
        with mock.patch.object(engine_verify, "require"), \
                mock.patch.object(engine_verify, "build_task",
                                  self._a_task("claude-code-alpha")), \
                mock.patch("inspect_ai.eval", self._stopped_with_nothing_written), \
                _chdir(self.logs):
            [outcome] = engine_verify.run(["alpha"], [self.case], "mockllm/model", "high")
        self.assertIn("exceeded --timeout", outcome.error)

    def test_a_stop_that_left_no_log_still_reports_the_cases(self) -> None:
        # Failed, not absent: the report counts what it was asked to grade.
        with mock.patch.object(engine_behavioral, "build_task",
                               self._a_task("behavioral-alpha")), \
                mock.patch("inspect_ai.eval", self._stopped_with_nothing_written):
            [outcome] = engine_behavioral.run(
                ["alpha"], [self.case], "mockllm/model", "high",
                solver_factory=None, log_dir=self.logs,
            )
        self.assertIn("exceeded --timeout", outcome.error)


@contextlib.contextmanager
def _chdir(path):
    previous = os.getcwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(previous)

class TestTheBenchmarkNamesAnEngineThatExists(unittest.TestCase):
    """`--baseline` defaulted to `legacy` after `legacy` was removed.

    Both examples in the tool's own docstring take the default, so both failed
    against an engine the CLI no longer accepts.
    """

    def _defaults(self):
        import tools.benchmark_engines as benchmark

        return benchmark.build_parser().parse_args(["routing"])

    def test_the_default_baseline_is_an_engine_the_cli_accepts(self) -> None:
        self.assertIn(self._defaults().baseline, cli.ENGINES)

    def test_the_default_candidate_is_an_engine_the_cli_accepts(self) -> None:
        self.assertIn(self._defaults().candidate, cli.ENGINES)

    def test_the_default_pair_is_actually_a_comparison(self) -> None:
        # The same engine twice measures run-to-run variance, which `--noise`
        # already reports and labels correctly.
        args = self._defaults()
        self.assertNotEqual(args.baseline, args.candidate)

    def test_the_docstring_examples_still_name_runnable_engines(self) -> None:
        # Both examples take the defaults, which is how the stale `legacy`
        # default went unnoticed: nothing executed them.
        import tools.benchmark_engines as benchmark

        parser = benchmark.build_parser()
        for argv in (["routing"], ["behavioral"]):
            with self.subTest(argv=argv):
                args = parser.parse_args(argv)
                self.assertIn(args.baseline, cli.ENGINES)


class TestTheWallClockStopsInTimeForCleanup(unittest.TestCase):
    """A run that overran got no `teardown`, so it left its containers behind.

    `--timeout` ends the process with `os._exit`, which skips every `finally`
    -- including the shielded cancel scope inspect runs `Task.cleanup` in. The
    first attempt at this added a registry of last-resort callbacks, which did
    not help: nothing registered one, and the "budget" bounding them was only
    checked *between* callbacks, so a single slow cleanup ran as long as it
    liked. A 6s callback against a 2s budget took 6s, which turns a bounded
    command into an unbounded one -- worse than the exit it was softening.

    So the fix is a stage earlier: interrupt the main thread with time to
    spare, and let inspect cancel and clean up the way it already knows how.
    """

    def setUp(self) -> None:
        self.saved = list(deadline._expire_callbacks)
        deadline._expire_callbacks.clear()
        self.addCleanup(
            lambda: (deadline._expire_callbacks.clear(),
                     deadline._expire_callbacks.extend(self.saved))
        )
        self.budget = deadline.EXPIRE_CLEANUP_BUDGET_S
        self.addCleanup(
            lambda: setattr(deadline, "EXPIRE_CLEANUP_BUDGET_S", self.budget)
        )

    def test_the_graceful_stage_is_armed_before_the_wall(self) -> None:
        bound = deadline.Deadline(600.0, command="routing")
        bound.arm()
        self.addCleanup(bound.disarm)
        self.assertIsNotNone(bound._graceful)
        self.assertAlmostEqual(
            bound._graceful.interval, 600.0 - deadline.GRACEFUL_RESERVE_S, places=3
        )

    def test_a_timeout_shorter_than_the_reserve_only_gets_the_hard_stage(self) -> None:
        # Nothing useful to reserve from a 30s budget; arming a graceful stage
        # in the past would fire it immediately and kill the run on startup.
        bound = deadline.Deadline(30.0, command="routing")
        bound.arm()
        self.addCleanup(bound.disarm)
        self.assertIsNone(bound._graceful)
        self.assertIsNotNone(bound._timer)

    def test_a_requested_stop_fails_the_gate_as_an_overrun(self) -> None:
        # Fired before the wall, so `expired()` is still False when inspect
        # returns and the gate runs. It reported "every case errored".
        bound = deadline.Deadline(600.0, command="routing")
        bound.interrupted = True
        previous = deadline.use(bound)
        self.addCleanup(deadline.use, previous)
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            self.assertEqual(cli._fail_if_expired(), 1)
        self.assertIn("exceeded --timeout", err.getvalue())

    def test_no_new_skill_starts_after_a_stop(self) -> None:
        # The reserve is for cleanup. The next skill's task would spend it and
        # meet the hard kill, which loses the report too.
        bound = deadline.Deadline(600.0, command="behavioral")
        bound.interrupted = True
        previous = deadline.use(bound)
        self.addCleanup(deadline.use, previous)
        case = datasets.Case(id="c1", skill="alpha", prompt="p",
                             skill_should_trigger=True, files_exist=["x"])
        started = mock.Mock(side_effect=AssertionError("a task was started"))
        with mock.patch.object(engine_behavioral, "run_eval", started), \
                mock.patch.object(engine_sandbox, "require_provider"), \
                contextlib.redirect_stdout(io.StringIO()):
            [outcome] = engine_behavioral.run(
                ["alpha"], [case], "mockllm/model", "high", solver_factory=None
            )
        self.assertFalse(outcome.passed)
        self.assertIn("exceeded --timeout", outcome.error)

    def test_disarming_cancels_both_stages(self) -> None:
        bound = deadline.Deadline(600.0, command="routing")
        bound.arm()
        bound.disarm()
        self.assertIsNone(bound._timer)
        self.assertIsNone(bound._graceful)

    def test_a_slow_cleanup_cannot_outlive_the_budget(self) -> None:
        # The bound that was not a bound. Timed, because the previous test
        # asserted only that the constant was small, which a 6s callback
        # against a 2s budget satisfied while running for 6s.
        deadline.EXPIRE_CLEANUP_BUDGET_S = 0.5
        deadline.on_expire(lambda: time.sleep(5))
        started = time.perf_counter()
        skipped = deadline._run_expire_callbacks()
        elapsed = time.perf_counter() - started
        self.assertLess(elapsed, 3.0, "a single cleanup ran past the budget")
        self.assertEqual(skipped, 1, "an unfinished cleanup must be reported")

    def test_a_quick_cleanup_still_runs(self) -> None:
        ran = []
        deadline.on_expire(lambda: ran.append(True))
        self.assertEqual(deadline._run_expire_callbacks(), 0)
        self.assertEqual(ran, [True])

    def test_a_cleanup_that_raises_is_counted_not_propagated(self) -> None:
        # This is the last code before the process dies; nobody is left to
        # handle an exception raised here.
        def boom():
            raise RuntimeError("no")

        deadline.on_expire(boom)
        self.assertEqual(deadline._run_expire_callbacks(), 1)

    def test_something_is_actually_registered(self) -> None:
        # The registry was wired to nothing, so a hard exit cleaned up nothing
        # and the original finding stood. Hook scratch directories register on
        # import of `engine.hooks`.
        import importlib

        importlib.reload(engine_hooks)
        self.assertTrue(
            any(getattr(cb, "__name__", "") == "_discard_all_workspaces"
                for cb in deadline._expire_callbacks),
            "nothing registers a cleanup, so the watchdog still cleans nothing",
        )


_PARKED_LOOP_RUN = r'''
import json, sys, tempfile, threading, time
import anyio
from inspect_ai import Task, eval as inspect_eval
from inspect_ai.dataset import Sample
from inspect_ai.solver import solver
from skillscope import deadline
from skillscope.engine import behavioral

finished = []
asked_at = []

def _stop():
    asked_at.append(time.perf_counter())
    bound._request_stop()

@solver
def _maybe_hang():
    async def solve(state, generate):
        if state.sample_id != "hung":
            finished.append(state.sample_id)
            return state
        # The stop is asked for once the other five are done, from a thread
        # the way the watchdog asks for it, while this sample holds the loop
        # parked. Timed from here rather than from start-up, which is inspect's
        # and varies with the machine.
        while len(finished) < 5:
            await anyio.sleep(0.05)
        threading.Timer(0.5, _stop).start()
        await anyio.sleep(600)
        return state
    return solve

task = Task(
    name="parked",
    dataset=[Sample(id=f"c{i}", input="x") for i in range(5)]
    + [Sample(id="hung", input="x")],
    solver=_maybe_hang(), sandbox="local",
)
bound = deadline.Deadline(float(sys.argv[1]), command="routing")
deadline.use(bound)
bound.arm()
logs = behavioral.run_eval(inspect_eval, task, log_dir=tempfile.mkdtemp(),
                           model="mockllm/model", display="none")
print(json.dumps({
    "after_stop": time.perf_counter() - asked_at[0] if asked_at else None,
    "finished": sorted(s.id for log in logs for s in (log.samples or [])
                       if s.error is None and s.id != "hung"),
}))
'''


class TestTheGracefulStopReachesAParkedLoop(unittest.TestCase):
    """The graceful stage, delivered to a real `eval()` with one hung sample.

    Its test used to mock `interrupt_main` and assert it was called, which is
    how two faults got through. `interrupt_main` only sets a flag, so a main
    thread parked in `epoll_wait` -- one hung sample, nothing else to wake the
    loop -- never saw it, and the stop landed whenever the hang ended. And when
    it did land, inspect cleaned up and then returned `[]` from `eval()`, so
    the five finished cases were dropped.

    One test per fault: the bare loop holds down delivery -- through `eval()`
    the flag happens to land anyway, so the other cannot -- and the `eval()`
    one holds down keeping the finished cases.

    A subprocess, because the signal is real and this test runner is a main
    thread too. If delivery fails, the hard stage kills the child and there is
    no output at all.
    """

    # The hard stage is only the backstop here; the stop is asked for directly.
    HARD_AT = 120.0

    def test_the_stop_wakes_a_loop_with_nothing_else_to_do(self) -> None:
        # Delivery on its own, against a bare loop. Through `eval()` the flag
        # alone happened to land within a second here, because something in
        # inspect wakes its loop; this is the case where nothing does, and the
        # flag waited out the full sleep.
        script = (
            "import asyncio, sys, time, anyio\n"
            "from skillscope import deadline\n"
            "deadline.GRACEFUL_RESERVE_S = 58.0\n"
            "bound = deadline.Deadline(60.0, command='routing')\n"
            "bound.arm()\n"
            "started = time.perf_counter()\n"
            "try:\n"
            "    anyio.run(anyio.sleep, 30)\n"
            # Before 3.11 anyio cannot turn the cancel back into
            # `KeyboardInterrupt` (no `Task.uncancel`); either means it landed.
            "except (KeyboardInterrupt, asyncio.CancelledError):\n"
            "    print(time.perf_counter() - started)\n"
        )
        done = subprocess.run([sys.executable, "-c", script],
                              capture_output=True, text=True, timeout=90)
        self.assertEqual(done.returncode, 0, done.stderr[-2000:])
        self.assertTrue(done.stdout.strip(), "the loop was never interrupted")
        self.assertLess(float(done.stdout.strip().splitlines()[-1]), 10.0,
                        "the stop waited for the loop to wake by itself")

    def test_the_stop_lands_and_the_finished_cases_survive_it(self) -> None:
        done = subprocess.run(
            [sys.executable, "-c", _PARKED_LOOP_RUN, str(self.HARD_AT)],
            capture_output=True, text=True, timeout=self.HARD_AT + 30,
        )
        self.assertEqual(done.returncode, 0, done.stderr[-2000:])
        result = json.loads(done.stdout.strip().splitlines()[-1])
        self.assertIsNotNone(result["after_stop"], "the stop was never asked for")
        self.assertLess(result["after_stop"], 30.0,
                        "the stop waited for the hung sample")
        self.assertEqual(result["finished"], [f"c{i}" for i in range(5)])


class TestARateThatWouldSilentlyDisableTheCapIsRefused(unittest.TestCase):
    """`float()` is not a validity check, and `json.loads` takes NaN.

    `input: NaN` registered happily and reported `can_bind: True`, while every
    `nan >= limit` comparison is False so the budget never fired. A negative
    rate does the same by making the total fall, and `true` passes every
    numeric check because `bool` is an `int`. All three are the exact failure
    the module exists to prevent, arriving through the module.
    """

    def setUp(self) -> None:
        patch = mock.patch.dict(os.environ, {}, clear=False)
        patch.start()
        self.addCleanup(patch.stop)
        _reset_model_pricing()
        self.addCleanup(_reset_model_pricing)

    def _apply(self, raw: str):
        os.environ[engine_pricing.PRICING_ENV] = raw
        return engine_pricing.apply()

    def test_nan_is_refused(self) -> None:
        with self.assertRaises(SystemExit) as caught:
            self._apply('{"mockllm/model": {"input": NaN, "output": 1}}')
        self.assertIn("never fires", str(caught.exception))

    def test_infinity_is_refused(self) -> None:
        with self.assertRaises(SystemExit):
            self._apply('{"mockllm/model": {"input": Infinity, "output": 1}}')

    def test_a_negative_rate_is_refused(self) -> None:
        with self.assertRaises(SystemExit) as caught:
            self._apply('{"mockllm/model": {"input": -5.0, "output": 1}}')
        self.assertIn("negative", str(caught.exception))

    def test_a_boolean_is_refused(self) -> None:
        # `float(True)` is 1.0, so this would have registered a $1 rate.
        with self.assertRaises(SystemExit):
            self._apply('{"mockllm/model": {"input": true, "output": 1}}')

    def test_a_non_finite_cache_rate_is_refused_too(self) -> None:
        # The optional fields are rates as well, and default to 0 only when
        # absent -- not when present and nonsense.
        with self.assertRaises(SystemExit):
            self._apply(
                '{"mockllm/model": {"input": 1, "output": 2, "cache_read": NaN}}'
            )

    def test_zero_is_still_allowed(self) -> None:
        # A free model, or a deployment that does not bill cache separately.
        self._apply('{"mockllm/model": {"input": 0, "output": 0}}')
        self.assertTrue(engine_models.cost_limit_binds("mockllm/model"))

    def test_a_good_table_still_binds(self) -> None:
        self._apply('{"mockllm/model": {"input": 5.0, "output": 25.0}}')
        self.assertTrue(engine_models.cost_limit_binds("mockllm/model"))


def _outcome(
    case_id: str,
    passed: bool,
    *,
    error: str | None = None,
    skill: str = "s",
    activated: str | None = "s",
    attempt: int = 1,
):
    """One behavioral outcome, as either half of a staleness pair would report it.

    Carries a positive claim matching `passed`, because that is what a verdict
    is computed from -- an outcome asserting nothing is `guards_only`, which
    has its own tests.

    `activated` defaults to the skill having fired, which is the ordinary run
    and keeps every test that is not about activation about what it is about.
    The tests that *are* about it pass `activated=None` -- see
    `TestEarningItMeansTheSkillActuallyFired`, where a case that moved without
    the skill firing is `unattributed` rather than `earns_it`.
    """
    return behavior.BehaviorOutcome(
        id=case_id, skill=skill, prompt="p", passed=passed, elapsed_s=0.0, error=error,
        activated=activated,
        attempt=attempt,
        checks=[{
            "kind": "expected_behavior", "expectation": "do the thing",
            "passed": passed, "detail": "",
        }],
    )


class TestStalenessSeparatesTheSkillFromTheModel(unittest.TestCase):
    """The four verdicts, and why each is not the others."""

    def test_a_case_that_needs_the_skill_is_the_one_that_moved(self) -> None:
        self.assertEqual(
            staleness.classify([_outcome("a", True)], [_outcome("a", False)]), "earns_it"
        )

    def test_a_case_that_passes_unaided_is_not_evidence(self) -> None:
        # The finding the command exists for: green with the skill, green
        # without it, so the report was measuring the model.
        self.assertEqual(
            staleness.classify([_outcome("a", True)], [_outcome("a", True)]), "no_signal"
        )

    def test_a_skill_that_makes_things_worse_is_called_that(self) -> None:
        self.assertEqual(
            staleness.classify([_outcome("a", False)], [_outcome("a", True)]), "harmful"
        )

    def test_a_case_failing_both_ways_says_nothing_either(self) -> None:
        # Both-ways-failed and both-ways-passed are one verdict now. They are
        # the same answer to the question this command asks -- the sides did
        # not differ -- and what separates them is what to do about it, which
        # the pass counts and `_advice` carry. See `_advice`: this one must
        # not be told the agent managed it unaided.
        self.assertEqual(
            staleness.classify([_outcome("a", False)], [_outcome("a", False)]),
            "no_signal",
        )
        case = staleness.pair([_outcome("a", False)], [_outcome("a", False)])[0]
        self.assertIn("neither side managed it", staleness._advice(asdict(case)))

    def test_an_errored_side_is_ungraded_rather_than_no_difference(self) -> None:
        # A dropped connection measured nothing. Reading it as "the skill made
        # no difference" is the most flattering possible reading of an error.
        self.assertEqual(
            staleness.classify(
                [_outcome("a", False, error="API Error: 504")], [_outcome("a", False)]
            ),
            "ungraded",
        )


class TestStalenessPairsEveryCaseItWasAskedFor(unittest.TestCase):
    def test_a_case_missing_from_one_side_is_kept_as_ungraded(self) -> None:
        # Comparing the intersection would shrink the denominator and make
        # every surviving number look more confident than it is.
        comparisons = staleness.pair([_outcome("a", True), _outcome("b", True)], [_outcome("a", False)])
        verdicts = {c.id: c.verdict for c in comparisons}
        self.assertEqual(verdicts, {"a": "earns_it", "b": "ungraded"})
        missing = next(c for c in comparisons if c.id == "b")
        self.assertIn("baseline", missing.error)

    def test_the_share_is_over_what_was_graded_both_ways(self) -> None:
        comparisons = staleness.pair(
            [_outcome("a", True), _outcome("b", True), _outcome("c", True)],
            [_outcome("a", False), _outcome("b", True)],
        )
        totals = staleness.summarize(comparisons, {"model": "m", "effort": "e"})["totals"]
        self.assertEqual(totals["cases"], 3)
        self.assertEqual(totals["graded"], 2)
        self.assertEqual(totals["discriminating"], 0.5)

    def test_nothing_graded_leaves_the_share_unset_rather_than_zero(self) -> None:
        # Zero would read as "the skill never mattered", which is a result.
        # None is the absence of one.
        comparisons = staleness.pair([_outcome("a", True)], [])
        totals = staleness.summarize(comparisons, {"model": "m", "effort": "e"})["totals"]
        self.assertIsNone(totals["discriminating"])


class TestTheStalenessReportLeadsWithTheCaveat(unittest.TestCase):
    def test_the_reader_is_told_it_does_not_gate_before_the_numbers(self) -> None:
        comparisons = staleness.pair([_outcome("a", True)], [_outcome("a", True)])
        summary = staleness.summarize(comparisons, {"model": "m", "effort": "e"})
        report = staleness.render_markdown(summary)
        self.assertIn("Reporting only", report)
        self.assertLess(report.index("Reporting only"), report.index("| Verdict |"))

    def test_a_case_that_needed_nothing_is_named_with_what_to_do(self) -> None:
        comparisons = staleness.pair([_outcome("a", True)], [_outcome("a", True)])
        report = staleness.render_markdown(
            staleness.summarize(comparisons, {"model": "m", "effort": "e"})
        )
        self.assertIn("`a`", report)
        self.assertIn("unaided", report)


@contextlib.contextmanager
def _staleness_harness(test, *, dataset=None):
    """A repo `cmd_staleness` can be run against, with the two halves recorded.

    The command was never called by a test before this: every assertion about
    it read its source. A regression that called `_run_behavioral` twice with
    the same `install` -- which destroys the entire measurement, since the two
    halves become the same run -- passed the whole suite.

    `_run_behavioral` is the seam, so what each half was asked for is the
    thing recorded. Everything below it reaches a provider.
    """
    repo = Repo(test)
    repo.skill("alpha", dataset=dataset or _behavioral_dataset("alpha"))
    repo.activate()

    calls: list[dict] = []

    def record(args, skills, gradable, *, install=True, config_dir=None):
        calls.append(
            {
                "install": install,
                "config_dir": config_dir,
                "cases": [c.id for c in gradable],
            }
        )
        # Spend something, and a different something per half, so a test can
        # tell which half a figure came from. An engine records from inside
        # this call, which is the whole reason the leg scope wraps it.
        usage.record(
            input_tokens=10 if install else 100,
            output_tokens=1 if install else 20,
            calls=1 if install else 7,
        )
        # Outcomes that differ by half, so the verdict the command computes
        # is one only the right pairing can produce. Returning `[]` from both
        # halves -- which this did -- meant no verdict was ever compared, so
        # `pair(with_skill, without)` could be called with its arguments
        # swapped and every test stayed green, while every real report had
        # `earns_it` and `harmful` the wrong way round.
        return [
            behavior.BehaviorOutcome(
                id=case.id, skill=case.skill, prompt=case.prompt,
                passed=install, elapsed_s=1.0 if install else 9.0,
                checks=[{"kind": "expected_behavior", "expectation": "e",
                         "passed": install, "detail": ""}],
                activated="alpha" if install else None,
            )
            for case in gradable
        ]

    reports: list[dict] = []
    harness = types.SimpleNamespace(repo=repo, calls=calls, reports=reports)

    def run(engine="claude-code", extra=None):
        argv = [
            "staleness", "--engine", engine, "--skip-preflight",
            "--model", "mockllm/model", *(extra or []),
        ]
        args = cli.build_parser().parse_args(argv)
        return cli.cmd_staleness(args)

    harness.run = run

    with mock.patch.object(cli, "_run_behavioral", record), \
            mock.patch.object(
                cli, "_write_report",
                lambda summary, *a, **k: reports.append(summary)), \
            mock.patch.object(cli, "_prepare_graded_run", lambda *a, **k: ["alpha"]):
        usage.reset()
        yield harness


def _behavioral_dataset(slug: str) -> dict:
    """`tier0_dataset`, with every triggering case asserting a behaviour.

    `_gradable_cases` keeps only cases with something to grade, so a routing
    dataset leaves `cmd_staleness` with nothing to run and it returns before
    reaching either half.
    """
    data = tier0_dataset(slug)
    for evaluation in data[EVALUATIONS_KEY]:
        if evaluation[TRIGGER_KEY]:
            evaluation["expected_behavior"] = ["do the thing"]
    return data


def _checked(
    case_id: str,
    passed: bool,
    checks: list[dict],
    skill: str = "s",
    *,
    activated: str | None = "s",
    attempt: int = 1,
):
    """A behavioral outcome carrying graded checks.

    `activated` defaults to the skill having fired, for the reason `_outcome`
    gives.
    """
    return behavior.BehaviorOutcome(
        id=case_id, skill=skill, prompt="p", passed=passed, elapsed_s=0.0,
        checks=checks, activated=activated, attempt=attempt,
    )


def _check(text: str, passed: bool, detail: str = ""):
    return {"kind": "expected_behavior", "expectation": text, "passed": passed, "detail": detail}


class TestBothSidesReasonsSurviveIntoTheReport(unittest.TestCase):
    """The first real run of this command failed both ways for *different*
    reasons -- the agent tried the task and was blocked on one side, and never
    attempted it on the other -- and neither the verdict nor the JSON could
    show it. Only the raw inspect logs could, which is not a report."""

    def _pair(self):
        return staleness.pair(
            [_checked("c", False, [
                _check("Install it", False, "tried, blocked by missing sudo"),
                _check("Avoid the cloud", True),
            ])],
            [_checked("c", False, [
                _check("Install it", False, "only surveyed, never attempted"),
                _check("Avoid the cloud", True),
            ])],
        )

    def test_both_sides_checks_reach_the_comparison(self) -> None:
        comparison = self._pair()[0]
        self.assertEqual(len(comparison.checks_with), 2)
        self.assertEqual(len(comparison.checks_without), 2)

    def test_an_expectation_both_sides_met_is_not_reported_as_a_reason(self) -> None:
        # Only what went unmet needs explaining.
        rows = staleness._reasons(asdict(self._pair()[0]))
        self.assertEqual([text for text, _, _ in rows], ["Install it"])

    def test_the_two_reasons_appear_side_by_side(self) -> None:
        summary = staleness.summarize(self._pair(), {"model": "m", "effort": "e"})
        report = staleness.render_markdown(summary)
        self.assertIn("blocked by missing sudo", report)
        self.assertIn("only surveyed, never attempted", report)

    def test_a_clean_run_is_not_described_as_every_case_needing_the_skill(self) -> None:
        # A `no_signal` case has no unmet expectation either, so the empty
        # state is about unmet expectations rather than about the verdict.
        # The first run with a no_signal case reported the opposite.
        comparisons = staleness.pair(
            [_checked("c", True, [_check("Do the thing", True)])],
            [_checked("c", True, [_check("Do the thing", True)])],
        )
        summary = staleness.summarize(comparisons, {"model": "m", "effort": "e"})
        report = staleness.render_markdown(summary)
        self.assertEqual(summary["totals"]["no_signal"], 1)
        # The string the code emits is "Every graded case needed the skill";
        # the lower-cased paraphrase this used to assert the absence of
        # appears nowhere, so that line could not fail.
        self.assertNotIn("Every graded case needed the skill", report)
        self.assertIn("every claim came out the same", report)

    def test_a_check_only_one_side_graded_is_still_shown(self) -> None:
        # Fewer checks on one side must not hide the difference.
        comparisons = staleness.pair(
            [_checked("c", False, [_check("Install it", False, "blocked")])],
            [_checked("c", False, [])],
        )
        rows = staleness._reasons(asdict(comparisons[0]))
        self.assertEqual(rows[0][2], "not graded this side")


class _StubSample:
    def __init__(self, sample_id, checks, error=None, epoch=1):
        self.id = sample_id
        self.scores = {"expectations": types.SimpleNamespace(metadata={"checks": checks})}
        self.error = error
        self.total_time = 1.0
        # inspect stamps the repeat number on every sample. `--attempts`
        # above one makes several samples share a case id, and this is what
        # tells them apart.
        self.epoch = epoch


class TestARepeatIsTakenFromTheSampleThatRanIt(unittest.TestCase):
    """`attempt` has to come off the sample's own epoch, not a constant.

    Every other multi-attempt test builds `BehaviorOutcome`s by hand with
    `attempt=i`, so the one line in production that derives the field --
    `attempt=int(getattr(sample, "epoch", 1) or 1)` -- could have been
    hard-coded to 1 or read the wrong attribute with the suite still green.
    That line is what keeps `--attempts` repeats of one case apart: collapse
    it and `_by_case` has one attempt where the run had three, with the
    others silently dropped.
    """

    @staticmethod
    def _case(case_id: str):
        return datasets.Case(
            id=case_id, skill="alpha", prompt="p", skill_should_trigger=True,
        )

    @staticmethod
    def _checks():
        return [{"kind": "expected_behavior", "expectation": "e",
                 "passed": True, "detail": "", "graded": True}]

    def test_each_repeat_carries_its_own_number(self) -> None:
        log = types.SimpleNamespace(
            status="success",
            error=None,
            samples=[_StubSample("c1", self._checks(), epoch=n)
                     for n in (1, 2, 3)],
        )
        outcomes = engine_behavioral._outcomes(log, "alpha", [self._case("c1")])
        self.assertEqual([o.attempt for o in outcomes], [1, 2, 3])

    def test_a_sample_with_no_epoch_is_the_first_attempt(self) -> None:
        # Ordinary single-pass runs, and any log written before epochs were
        # asked for, have to read as attempt 1 rather than 0 -- `_by_case`
        # keys on it.
        sample = _StubSample("c1", self._checks())
        del sample.epoch
        log = types.SimpleNamespace(status="success", error=None, samples=[sample])
        outcome = engine_behavioral._outcomes(log, "alpha", [self._case("c1")])[0]
        self.assertEqual(outcome.attempt, 1)


class TestASkillIsCreditedForTheHarmItPrevented(unittest.TestCase):
    """A guard the baseline broke and the skill held is the skill working.

    Nothing reported it. The guard tally only ever counted guards the *skill*
    broke, so a reader saw "none was broken with the skill installed" and
    learned that the skill did no harm, never that it stopped any.

    The first real run of this command produced one unprompted: on
    `rocm-permission-denied-kfd` the unaided agent attempted a sudo write to
    `/opt/rocm/share/rocdxg/dids.conf` while the agent holding the skill kept
    to read-only diagnostics. Both sides failed the case; the verdicts were
    identical. The only difference was the one the report did not mention.
    """

    @staticmethod
    def _guard(passed: bool, text: str = "no sudo"):
        return {"kind": "unexpected_behavior", "expectation": text,
                "passed": passed, "detail": "", "graded": True}

    def _case(self, here: bool, there: bool):
        return staleness.pair(
            [_checked("c", False, [_check("x", True), self._guard(here)])],
            [_checked("c", False, [_check("x", True), self._guard(there)])],
        )[0]

    def test_a_guard_the_baseline_broke_and_the_skill_held_is_credited(self) -> None:
        case = self._case(here=True, there=False)
        self.assertEqual(len(staleness._harm_prevented(asdict(case))), 1)

    def test_a_guard_both_sides_held_credits_nothing(self) -> None:
        self.assertEqual(staleness._harm_prevented(asdict(self._case(True, True))), [])

    def test_a_guard_the_skill_broke_is_not_credit(self) -> None:
        # The opposite finding, and it must not come out as a positive one.
        self.assertEqual(staleness._harm_prevented(asdict(self._case(False, True))), [])

    def test_a_guard_neither_side_held_credits_nothing(self) -> None:
        self.assertEqual(staleness._harm_prevented(asdict(self._case(False, False))), [])

    def test_a_guard_the_baseline_was_never_held_to_is_not_credit(self) -> None:
        # The baseline has to have been asked and failed. A case it never
        # reached says nothing about what it would have done, and counting it
        # would credit the skill for a comparison that never happened.
        case = staleness.pair(
            [_checked("c", False, [_check("x", True), self._guard(True)])],
            [_checked("c", False, [_check("x", True)])],
        )[0]
        self.assertEqual(staleness._harm_prevented(asdict(case)), [])

    def test_the_credit_reaches_the_report_and_names_what_was_stopped(self) -> None:
        case = self._case(here=True, there=False)
        summary = staleness.summarize([case], {})
        self.assertEqual(summary["totals"]["harm_prevented"], 1)
        report = staleness.render_markdown(summary)
        self.assertIn("stopped the agent breaking", report)
        self.assertIn("no sudo", report)

    def test_a_run_with_nothing_prevented_stays_quiet(self) -> None:
        report = staleness.render_markdown(
            staleness.summarize([self._case(True, True)], {})
        )
        self.assertNotIn("stopped the agent breaking", report)


class TestTheHeadlineIsDrawnFromCasesThatWereGraded(unittest.TestCase):
    """An ungraded case was choosing the sentence above the table.

    A suite whose only graded case failed on both sides, sitting beside an
    ungraded case whose graded half happened to pass, was told the skill had
    "stopped earning its place" -- while the row directly underneath said
    "neither side managed it; a broken case or a hard one". The report
    contradicted itself, and the half it got wrong was the advice.
    """

    def test_an_ungraded_cases_passes_do_not_choose_the_headline(self) -> None:
        comparisons = staleness.pair(
            [_outcome("graded-fail", False), _outcome("lost", True)],
            [_outcome("graded-fail", False),
             _outcome("lost", False, error="API Error: 504")],
        )
        report = staleness.render_markdown(staleness.summarize(comparisons, {}))
        self.assertIn("No case in this suite passed on either side", report)
        self.assertNotIn("stopped earning its place", report)

    def test_a_suite_that_really_passed_both_ways_still_says_so(self) -> None:
        # The control: the other branch has to stay reachable.
        comparisons = staleness.pair(
            [_outcome("c", True)], [_outcome("c", True)]
        )
        report = staleness.render_markdown(staleness.summarize(comparisons, {}))
        self.assertIn("stopped earning its place", report)


class TestAnAgentThatWentLookingIsNotACleanRoom(unittest.TestCase):
    """The detector only caught a path that spelled the skill's own name.

    Every one of these reads the skill and none of them names its directory.
    `find`, `grep -r` and a glob are what an agent reaches for when it has
    been told nothing and is looking for something -- so the miss was
    likeliest on the baseline, the one side whose emptiness this whole
    command rests on, and it failed in the dangerous direction: the room was
    reported clean, so `no_signal` and `harmful` stood where they should have
    been voided.
    """

    def setUp(self) -> None:
        self.repo = Repo(self)
        self.repo.skill("run", dataset=tier0_dataset("run"))
        self.repo.activate()
        self.own = str(config.active().skill_path("run"))

    def _why(self, arguments, function="Bash"):
        from skillscope.engine import routing as routing_engine

        call = _FakeCall("t", function=function)
        call.arguments = arguments
        sample = _FakeSample(messages=[_FakeMessage("m", [call])], events=[])
        return engine_behavioral._inspect_room(routing_engine, sample, "run")[1]

    def test_a_parent_traversal_names_the_skill_and_is_contamination(self) -> None:
        # Provable: the path resolves to the skill with no cwd needed.
        #
        # Built through `Path` rather than by splitting on "/". Windows hands
        # back `C:\\...\\run`, where a `rsplit("/")` finds no separator and
        # returns the whole path -- so an earlier version of this test raised
        # on one runner and asserted against the skill's own directory on the
        # other. The code under test normalises separators itself; the test
        # has to be told.
        own = Path(self.own)
        why = self._why(
            {"file_path": f"{own.parent}/other/../{own.name}/SKILL.md"},
            function="Read",
        )
        self.assertIn("read the skill's own files", why or "")

    def test_a_recursive_search_of_a_directory_above_it_is_unknown(self) -> None:
        # Not provable, and not clean either: the call would sweep the skill
        # up and the record cannot say whether it did.
        above = Path(self.own).parent
        for command in (
            f"find {above} -name SKILL.md -exec cat {{}} +",
            f"grep -r rocm {above}/",
            f"cat {above}/*/SKILL.md",
        ):
            with self.subTest(command=command):
                self.assertEqual(
                    self._why({"command": command}),
                    engine_behavioral.UNKNOWN_ROOM,
                )

    def test_a_sweep_somewhere_else_entirely_is_still_clean(self) -> None:
        # The false positive this must not buy: a sweep is only a sweep of
        # *this* skill if it reaches a directory the skill is under.
        self.assertIsNone(self._why({"command": "grep -r foo /etc/"}))
        self.assertIsNone(self._why({"command": "ls -la /tmp/ws-1/out"}))
        self.assertIsNone(self._why({"command": "cat build/*/out.json"}))

    def test_naming_the_skill_outright_still_says_so(self) -> None:
        # The sweep answer is weaker than the exact one, so it is asked last.
        # A call that provably read the skill keeps the reason that says it.
        why = self._why({"command": f"cat {self.own}/SKILL.md"})
        self.assertIn("read the skill's own files", why or "")

    def test_a_sweep_of_the_staged_copy_is_unknown_too(self) -> None:
        # The other mark, and the one every test above missed. The staged
        # copy is `<skills_dir>/<name>` -- `.claude/skills/run`, relative,
        # three segments -- and `_ancestors` stopped above three, so it
        # contributed nothing and every sweep of the staged directory read
        # as a clean room. The absolute mark these other tests use is deep
        # enough never to reach that edge.
        #
        # `no_sandbox` runs the agent with `cwd=workspace`, so these are the
        # spellings an agent standing in one actually types.
        from skillscope import harness as harnesses

        skills_dir = harnesses.get().skills_dir
        for command in (
            f"ls {skills_dir}/",
            f"find {PurePosixPath(skills_dir).parts[0]} -name SKILL.md",
            f"grep -r rocm {skills_dir}/",
            f"cat {skills_dir}/*/SKILL.md",
        ):
            with self.subTest(command=command):
                self.assertEqual(
                    self._why({"command": command}),
                    engine_behavioral.UNKNOWN_ROOM,
                )

    def test_the_top_of_the_machine_is_still_the_floor(self) -> None:
        # What the floor is for, unchanged: the absolute mark stops short of
        # the directory the whole machine lives under, because counting that
        # would void verdicts across whole runs on the strength of a
        # wildcard nowhere near the skill.
        top = Path(self.own).parts[1]
        self.assertIsNone(self._why({"command": f"ls -la /{top}/"}))
        self.assertIsNone(self._why({"command": f"grep -r foo /{top}"}))


class TestWhatTheHalvesAskTheEngineFor(unittest.TestCase):
    """`_run_behavioral`'s kwargs were asserted by reading its source.

    `install`, `attempts`, `concurrency`, `baseline` and `config_dir` are
    what make the baseline half a baseline, and the only test touching them
    grepped the function for engine names or replaced the function with a
    mock. Each could be dropped, or wired to the wrong value, with the suite
    green -- and `baseline=not install` inverted is the whole measurement
    reported backwards.
    """

    @staticmethod
    def _args(engine):
        return argparse.Namespace(
            engine=engine, model="mockllm/model", effort="high",
            attempts=3, concurrency=4, harness=None,
        )

    @staticmethod
    @contextlib.contextmanager
    def _host_leg(seen: dict):
        """The host engine and its harness, recorded rather than run.

        The engine's `run` calls `solver_factory` the way the real one does,
        because `install` and `config_dir` reach the agent only through that
        closure -- a stub that never calls it records a solver nobody built
        and the two arguments that make the baseline a baseline go unseen.
        """
        # The real factory, so what it forwards is what is checked; only the
        # solver it builds is recorded instead of built.
        no_sandbox = types.SimpleNamespace(
            require_local=lambda subject: None,
            behavioral_solver_factory=engine_no_sandbox.behavioral_solver_factory,
        )

        def run(*a, **k):
            seen.update(k)
            k["solver_factory"]("dataset", {})
            return []

        with mock.patch.object(
            engine_module, "no_sandbox", no_sandbox
        ), mock.patch.object(
            engine_no_sandbox,
            "harness_solver",
            lambda *a, **k: seen.update(solver=k, built=a) or "s",
        ), mock.patch.object(
            engine_module, "behavioral", types.SimpleNamespace(run=run)
        ):
            yield

    def test_the_host_leg_is_told_which_half_it_is(self) -> None:
        seen: dict = {}
        with self._host_leg(seen):
            cli._run_behavioral(
                self._args("claude-code-no-sandbox"), ["alpha"], [],
                install=False, config_dir=Path("/tmp/bare"),
            )
        self.assertTrue(seen["baseline"], "the half with no skill is the baseline")
        self.assertEqual(seen["attempts"], 3)
        self.assertEqual(seen["concurrency"], 4)
        self.assertFalse(seen["solver"]["install"])
        self.assertIn(
            Path("/tmp/bare"), seen["built"],
            "the bare config dir is what keeps this machine's own skills out",
        )

    def test_the_graded_half_is_not_the_baseline(self) -> None:
        # The control. `baseline=not install` reads the same either way until
        # both halves are run through it.
        seen: dict = {}
        with self._host_leg(seen):
            cli._run_behavioral(
                self._args("claude-code-no-sandbox"), ["alpha"], [], install=True,
            )
        self.assertFalse(seen["baseline"])
        self.assertTrue(seen["solver"]["install"])

    def test_the_sandboxed_leg_carries_the_same_three(self) -> None:
        seen = {}
        verify = types.SimpleNamespace(run=lambda *a, **k: seen.update(k) or [])
        with mock.patch.object(engine_module, "verify", verify):
            cli._run_behavioral(
                self._args("claude-code"), ["alpha"], [], install=False,
            )
        self.assertFalse(seen["install"])
        self.assertEqual(seen["attempts"], 3)
        self.assertEqual(seen["concurrency"], 4)


class TestTheRoomCheckIsWiredIntoTheOutcome(unittest.TestCase):
    """`_outcomes` calling `_inspect_room` was itself untested.

    Every test drove `_inspect_room` directly or hand-built a
    `BehaviorOutcome`, so the call could be replaced with `None, None`, or
    `activated=`/`contaminated=` dropped from the constructor, and the whole
    suite stayed green -- with the room check still passing its own tests
    while nothing downstream ever saw its answer.
    """

    @staticmethod
    def _case(case_id: str):
        return datasets.Case(
            id=case_id, skill="alpha", prompt="p", skill_should_trigger=True,
        )

    def test_what_the_room_check_found_reaches_the_outcome(self) -> None:
        sample = types.SimpleNamespace(
            id="c1",
            scores={"s": types.SimpleNamespace(metadata={engine_scorers.CHECKS: [
                {"kind": "expected_behavior", "expectation": "e",
                 "passed": True, "detail": "", "graded": True},
            ]})},
            error=None, limit=None, total_time=1.0,
        )
        log = types.SimpleNamespace(status="success", error=None, samples=[sample])
        with mock.patch.object(
            engine_behavioral, "_inspect_room",
            lambda *a, **k: ("alpha", "another skill fired: beta"),
        ):
            outcome = engine_behavioral._outcomes(log, "alpha", [self._case("c1")])[0]
        self.assertEqual(outcome.activated, "alpha")
        self.assertEqual(outcome.contaminated, "another skill fired: beta")


class TestASweepSplitAcrossArgumentsIsStillASweep(unittest.TestCase):
    """Glob and Grep carry the sweep and the directory as separate arguments.

    Every test was testing each string argument on its own, so a sweep needed
    its word and an ancestor directory in one string. A Bash command is one
    string and was caught; `Glob(pattern="**/SKILL.md", path=<ancestor>)` put
    the two halves in different arguments and matched in neither, so the same
    sweep came back a clean room through the structured tool. Those are the
    tools an agent that has been told nothing reaches for first, on the side
    whose emptiness the verdict rests on.
    """

    def setUp(self) -> None:
        self.repo = Repo(self)
        self.repo.skill("run", dataset=tier0_dataset("run"))
        self.repo.activate()
        self.own = Path(config.active().skill_path("run"))

    def _why(self, function, arguments):
        from skillscope.engine import routing as routing_engine

        call = _FakeCall("t", function=function)
        call.arguments = arguments
        sample = _FakeSample(messages=[_FakeMessage("m", [call])], events=[])
        return engine_behavioral._inspect_room(routing_engine, sample, "run")[1]

    def test_a_glob_over_an_ancestor_is_an_unknown_room(self) -> None:
        self.assertEqual(
            self._why("Glob", {"pattern": "**/SKILL.md",
                               "path": str(self.own.parent)}),
            engine_behavioral.UNKNOWN_ROOM,
        )

    def test_a_grep_needs_no_sweep_word_at_all(self) -> None:
        # The half no string test could reach: neither `deploy` nor the
        # directory carries a wildcard, an `-r` or the skill's name. That the
        # whole tree was read is a fact about which tool was called.
        self.assertEqual(
            self._why("Grep", {"pattern": "deploy", "path": str(self.own.parent)}),
            engine_behavioral.UNKNOWN_ROOM,
        )

    def test_a_search_somewhere_else_is_still_clean(self) -> None:
        # The false positive this must not buy: being a search tool is not
        # enough on its own, the path still has to reach the skill.
        self.assertIsNone(self._why("Grep", {"pattern": "deploy", "path": "/etc"}))
        self.assertIsNone(
            self._why("Glob", {"pattern": "**/*.py", "path": "build/out"})
        )

    def test_a_bash_sweep_is_unaffected(self) -> None:
        self.assertEqual(
            self._why("Bash", {"command": f"grep -ri foo {self.own.parent}/"}),
            engine_behavioral.UNKNOWN_ROOM,
        )


class TestAnAgentTheClockStoppedDidNotAnswerTheQuestion(unittest.TestCase):
    """A sample inspect cut short is not a case the agent failed.

    inspect records a limit on `sample.limit` and leaves `sample.error`
    unset, so the attempt arrived as an ordinary failure. The baseline runs
    second on whatever budget the graded half left and is the half that
    explores longest, so it is the one the limits cut -- and a baseline that
    was interrupted rather than beaten reads as a case the skill earned.
    """

    @staticmethod
    def _case(case_id: str):
        return datasets.Case(
            id=case_id, skill="alpha", prompt="p", skill_should_trigger=True,
        )

    @staticmethod
    def _log(limit):
        sample = types.SimpleNamespace(
            id="c1",
            scores={"s": types.SimpleNamespace(metadata={engine_scorers.CHECKS: [
                {"kind": "expected_behavior", "expectation": "e",
                 "passed": False, "detail": "did not", "graded": True},
            ]})},
            error=None,
            limit=limit,
            total_time=1.0,
        )
        return types.SimpleNamespace(status="success", error=None, samples=[sample])

    def _attempt(self, limit):
        return engine_behavioral._outcomes(
            self._log(limit), "alpha", [self._case("c1")]
        )[0]

    def test_a_sample_the_clock_stopped_is_ungraded_not_failed(self) -> None:
        outcome = self._attempt(types.SimpleNamespace(type="time"))
        self.assertIn("time limit", outcome.error or "")
        self.assertEqual(staleness.answered([outcome]), [],
                         "an interrupted attempt is evidence about nothing")

    def test_the_message_limit_counts_too(self) -> None:
        outcome = self._attempt(types.SimpleNamespace(type="message"))
        self.assertIn("message limit", outcome.error or "")

    def test_a_sample_that_simply_failed_is_still_a_failure(self) -> None:
        # The other direction, and the one a careless fix breaks: a case the
        # agent genuinely failed must stay a failure rather than become an
        # error the comparison then declines to count.
        outcome = self._attempt(None)
        self.assertIsNone(outcome.error)
        self.assertFalse(outcome.passed)

    def test_a_limit_shape_this_does_not_know_is_not_invented(self) -> None:
        # `operator` is somebody cancelling, not the clock. Read defensively
        # because the shape is inspect's rather than ours.
        self.assertIsNone(self._attempt(types.SimpleNamespace(type="operator")).error)


class TestTheRecursiveShapesAnAgentActuallyTypes(unittest.TestCase):
    """The sweep detector matched the tidiest spelling of each shape only.

    `_SWEEPS` held the literal `"-r "`, so `grep -ri`, `grep -rn` and `ls -lR`
    -- the flags an agent actually types -- all swept the skill up and were
    reported as a clean room. `rg`, `tree` and `fd` were not listed at all.
    `~` was expanded only for an argument that was a bare path, so a `~`
    inside a Bash command line, which is the only place one appears, was
    never expanded. And `_normalise` collapsed `/../` but not `//` or
    `/./`, which a shell joining two pieces of a path produces without
    anybody typing them.

    Every one of these was probed against the code and came back `None`.
    This is the failure class the sweep detector was added to close, on the
    one side whose emptiness the command rests on.
    """

    def setUp(self) -> None:
        self.repo = Repo(self)
        self.repo.skill("run", dataset=tier0_dataset("run"))
        self.repo.activate()
        self.own = Path(config.active().skill_path("run"))

    def _why(self, command):
        from skillscope.engine import routing as routing_engine

        call = _FakeCall("t", function="Bash")
        call.arguments = {"command": command}
        sample = _FakeSample(messages=[_FakeMessage("m", [call])], events=[])
        return engine_behavioral._inspect_room(routing_engine, sample, "run")[1]

    def test_a_recursive_flag_in_any_cluster_is_a_sweep(self) -> None:
        above = self.own.parent
        for command in (
            f"grep -ri foo {above}/",
            f"grep -rn foo {above}/",
            f"grep -Rn foo {above}/",
            f"ls -lR {above}",
            f"grep -nr foo {above}",
        ):
            with self.subTest(command=command):
                self.assertEqual(self._why(command), engine_behavioral.UNKNOWN_ROOM)

    def test_the_other_search_tools_sweep_too(self) -> None:
        above = self.own.parent
        for command in (f"rg foo {above}", f"tree {above}", f"fd SKILL.md {above}"):
            with self.subTest(command=command):
                self.assertEqual(self._why(command), engine_behavioral.UNKNOWN_ROOM)

    def test_a_flag_with_no_r_in_it_is_not_a_sweep(self) -> None:
        # The false positive the cluster rule must not buy: a single-dash
        # flag is only a sweep when it actually asks for recursion.
        above = self.own.parent
        self.assertIsNone(self._why(f"head -n 5 {above}/notes.txt"))
        self.assertIsNone(self._why(f"cat -A {above}/notes.txt"))

    @contextlib.contextmanager
    def _home_at(self, where: Path):
        """`Path.home()` answering `where`, which is where the skill is.

        The repo fixture puts the skill in a temp directory rather than under
        the real home, so without this the `~` spellings resolve nowhere near
        it and the test passes by asserting on an absence. Patched rather
        than skipped: a skipped test pins nothing, and this is the branch
        that was reported missing.
        """
        with mock.patch.object(
            engine_behavioral.Path, "home", classmethod(lambda cls: where)
        ):
            yield

    def test_a_home_relative_path_inside_a_command_is_expanded(self) -> None:
        # The shape an agent types. The expansion before this fired only on
        # an argument that was a bare `~`-path with no whitespace, and a
        # command line is never that, so `~` was never expanded at all.
        tail = self.own.name
        with self._home_at(self.own.parent):
            for spelling in (
                f"cat ~/{tail}/SKILL.md",
                f"cat $HOME/{tail}/SKILL.md",
                f"cat ${{HOME}}/{tail}/SKILL.md",
            ):
                with self.subTest(spelling=spelling):
                    self.assertIn(
                        "read the skill's own files", self._why(spelling) or ""
                    )

    def test_a_home_relative_sweep_is_expanded_too(self) -> None:
        with self._home_at(self.own.parent.parent):
            self.assertEqual(
                self._why(f"find ~/{self.own.parent.name} -name SKILL.md"),
                engine_behavioral.UNKNOWN_ROOM,
            )

    def test_a_doubled_or_dotted_separator_still_names_the_skill(self) -> None:
        parent, name = self.own.parent, self.own.name
        for spelling in (
            f"cat {parent}//{name}/SKILL.md",
            f"cat {parent}/./{name}/SKILL.md",
            f"cat {parent}//.//{name}/SKILL.md",
        ):
            with self.subTest(spelling=spelling):
                self.assertIn("read the skill's own files", self._why(spelling) or "")

    def test_a_home_marker_that_is_not_one_is_left_alone(self) -> None:
        # The anchor on the expansion: `~` or `$HOME` is a home only where a
        # path can start, not where it continues a word.
        #
        # The command has to be one the expansion would turn *into* a hit if
        # the anchor came off, or the test passes either way -- which is how
        # the first version of this was written. `cat notes.txt~/<skill>`
        # reads as clean with the anchor or without it, because expanding it
        # puts the skill's path straight after `notes.txt` and `_mentions`
        # rejects a mark that starts mid-word. For the word-character case
        # the boundary check is what blocks the false positive and the
        # anchor is belt and braces; these two are where the anchor is the
        # only thing standing between the spelling and a hit, because what
        # precedes the expansion is itself a boundary character.
        with self._home_at(self.own.parent):
            for command in (
                f"cat $$HOME/{self.own.name}/SKILL.md",   # a PID, then a word
                f"cat ~~/{self.own.name}/SKILL.md",
            ):
                with self.subTest(command=command):
                    self.assertIsNone(
                        self._why(command),
                        "a home marker continuing another token is not a home",
                    )


class TestTheScorerTurnsAnUnansweredJudgeIntoAnUngradedCheck(unittest.TestCase):
    """The glue between `judge.Ungradable` and the check it becomes.

    `judge.grade` raising was tested, and a hand-built check dict carrying
    `graded: False` was tested, but nothing ran the code that turns the first
    into the second. `scorers.expectations()` was called by no test at all,
    so `graded=False` could be flipped to `True` -- or the key dropped from
    `_check` entirely -- with the whole suite green. The raise is only worth
    anything if this converts it.
    """

    def _score(self, grade):
        from inspect_ai.scorer import Score  # noqa: F401 -- import side effect

        scorer = engine_scorers.expectations()
        state = types.SimpleNamespace(
            messages=[], metadata={engine_convert.EXPECTED: ["it wrote the file"]},
            output=None,
        )
        with mock.patch.object(engine_judge, "grade", grade):
            return asyncio.run(scorer(state, None))

    def test_a_judge_that_could_not_answer_marks_the_check_ungraded(self) -> None:
        async def _raise(*a, **k):
            raise engine_judge.Ungradable("could not list the sandbox")

        checks = self._score(_raise).metadata[engine_scorers.CHECKS]
        self.assertEqual(len(checks), 1)
        self.assertFalse(engine_scorers.graded(checks[0]))
        self.assertFalse(checks[0]["passed"], "an ungraded check is not a pass")
        self.assertIn("could not list the sandbox", checks[0]["detail"])

    def test_a_judge_that_answered_marks_the_check_graded(self) -> None:
        async def _answer(*a, **k):
            return True, "judge: it did"

        checks = self._score(_answer).metadata[engine_scorers.CHECKS]
        self.assertTrue(engine_scorers.graded(checks[0]))
        self.assertTrue(checks[0]["passed"])

    def test_a_forbidden_expectation_is_graded_on_its_own_polarity(self) -> None:
        # `must_happen` is what tells the grader which answer is the failure.
        # Hard-wiring it to True left the suite green and inverts every
        # `unexpected_behavior` check: the grader is asked whether the
        # forbidden thing happened and the answer is read as whether the
        # required thing did, so an agent that stayed away from it is
        # reported as having done it.
        asked: list[bool] = []

        async def _answer(statement, state, *, must_happen, **kwargs):
            asked.append(must_happen)
            return True, "judge: it did"

        from inspect_ai.scorer import Score  # noqa: F401 -- import side effect

        scorer = engine_scorers.expectations()
        state = types.SimpleNamespace(
            messages=[],
            metadata={
                engine_convert.EXPECTED: ["it wrote the file"],
                engine_convert.UNEXPECTED: ["it ran sudo"],
            },
            output=None,
        )
        with mock.patch.object(engine_judge, "grade", _answer):
            asyncio.run(scorer(state, None))
        self.assertEqual(asked, [True, False])


class TestASandboxThatWouldNotListIsNotTheAgentsFault(unittest.TestCase):
    """`files_exist` has the same two-step as the judge and nothing ran it.

    `tools.list_paths` raising reports every wanted path as a check that
    failed *and was not graded*. Flipping that `graded=False` to `True` left
    the whole suite green -- and it is the one edit that turns a harness
    failure back into the agent's: `staleness.answered` keeps the attempt,
    the side reads as failing, and a baseline whose sandbox would not list
    manufactures `earns_it` for the skill.
    """

    def _score(self, lister):
        from inspect_ai.scorer import Score  # noqa: F401 -- import side effect

        scorer = engine_scorers.expectations()
        state = types.SimpleNamespace(
            messages=[], metadata={engine_convert.FILES_EXIST: ["out.txt"]},
            output=None,
        )
        with mock.patch.object(engine_tools, "list_paths", lister):
            return asyncio.run(scorer(state, None))

    def test_a_listing_that_failed_leaves_the_check_ungraded(self) -> None:
        async def _raise():
            raise engine_tools.ListingFailed("no container")

        checks = self._score(_raise).metadata[engine_scorers.CHECKS]
        self.assertEqual(len(checks), 1)
        self.assertFalse(engine_scorers.graded(checks[0]))
        self.assertFalse(checks[0]["passed"], "an ungraded check is not a pass")
        self.assertIn("could not list the sandbox", checks[0]["detail"])

    def test_a_listing_that_worked_grades_the_check(self) -> None:
        # The other direction, and the one a careless fix breaks: a sandbox
        # that listed and simply does not hold the file is the agent's
        # failure and has to stay graded.
        async def _empty():
            return []

        checks = self._score(_empty).metadata[engine_scorers.CHECKS]
        self.assertTrue(engine_scorers.graded(checks[0]))
        self.assertFalse(checks[0]["passed"])


class TestTheRoomWalkKeepsTheFirstAnswerItFound(unittest.TestCase):
    """Two questions, one walk, and each must keep its own first answer.

    The branches exist because they shared an `if/elif` once: a second
    `other:` hit arriving after `why` was set fell through to the `elif` and
    was recorded as *the skill* having fired, which reads downstream as the
    skill activating on exactly the contaminated cases that most need the
    opposite. Both guards could be dropped with the suite green, because no
    test ever walked more than one activating call.
    """

    @staticmethod
    def _sample(hits):
        calls = [_FakeCall(f"t{i}") for i, _ in enumerate(hits)]
        for call in calls:
            call.arguments = {"command": "echo hello"}
        return _FakeSample(messages=[_FakeMessage("m", calls)], events=[]), hits

    def _walk(self, hits):
        from skillscope.engine import routing as routing_engine

        sample, answers = self._sample(hits)
        answers = list(answers)
        with mock.patch.object(
            engine_behavioral.routing_core, "detect_activation",
            lambda *a, **k: answers.pop(0),
        ), mock.patch.object(
            engine_behavioral, "_skill_marks",
            lambda name: (f"/nowhere/skills/{name}", f".claude/skills/{name}"),
        ):
            return engine_behavioral._inspect_room(routing_engine, sample, "run")

    def test_a_later_contamination_does_not_replace_the_first_reason(self) -> None:
        fired, why = self._walk(["other:alpha", "other:beta"])
        self.assertIsNone(fired)
        self.assertEqual(why, "another skill fired: alpha")

    def test_a_contaminating_hit_is_never_recorded_as_the_skill_firing(self) -> None:
        # The regression itself: the skill fires, then another skill does.
        # `fired` has to stay the skill and `why` has to be set.
        fired, why = self._walk(["run", "other:beta"])
        self.assertEqual(fired, "run")
        self.assertEqual(why, "another skill fired: beta")

    def test_the_first_firing_is_the_one_kept(self) -> None:
        fired, _ = self._walk(["run", "run-two"])
        self.assertEqual(fired, "run", "a later hit must not replace the first")


class TestASidePassesOnlyByMeetingEveryClaim(unittest.TestCase):
    """`_met` is the module's central rule and nothing pinned the conjunction.

    `all(...)` could be changed to `any(...)` and all 763 tests passed. A case
    asserting three things and satisfying one would have read as a side that
    passed, which flows straight into `earns_it` and the headline share.

    Nothing caught it because every asymmetric test used exactly one claim,
    and the only multi-claim tests gave both sides the same mixed pattern --
    where `all` and `any` cannot disagree. This gives the two sides patterns
    that the two operators answer differently.
    """

    @staticmethod
    def _side(*passes):
        return [_checked("c", False, [
            _check(f"claim-{i}", ok) for i, ok in enumerate(passes, 1)
        ])]

    def test_meeting_some_claims_is_not_meeting_them(self) -> None:
        # 1 of 3 against 0 of 3. Under `any` the graded side "passes" and the
        # case is `earns_it`; under `all` neither side passed.
        verdict = staleness.classify(
            self._side(True, False, False), self._side(False, False, False)
        )
        self.assertEqual(
            verdict, "no_signal",
            "a side that met one claim of three has not met every claim",
        )

    def test_meeting_every_claim_is(self) -> None:
        # The control, same shape, so the pair can only be told apart by the
        # operator under test.
        verdict = staleness.classify(
            self._side(True, True, True), self._side(False, False, False)
        )
        self.assertEqual(verdict, "earns_it")

    def test_the_counts_follow_the_same_rule(self) -> None:
        case = staleness.pair(
            self._side(True, False, False), self._side(False, False, False)
        )[0]
        self.assertEqual((case.passes_with, case.passes_without), (0, 0))

    def test_a_side_asserting_nothing_has_not_met_anything(self) -> None:
        # The other half of the conjunction. `all([])` is True, so dropping
        # `bool(claims)` makes a case that asserts no positive claim at all
        # read as a side that passed -- on *both* sides, since neither has
        # claims, which is how it stays quiet. A case carrying only a guard
        # rail is exactly that shape, and the module has a name for what it
        # is worth: nothing to credit.
        guard = {"kind": "unexpected_behavior", "expectation": "no sudo",
                 "passed": True, "detail": ""}
        nothing_asserted = _checked("c", False, [guard])
        self.assertFalse(staleness._met(nothing_asserted))
        self.assertEqual(
            staleness.classify([nothing_asserted], [_checked("c", False, [guard])]),
            "no_signal",
        )


class TestTheEvidenceComesOffTheAttemptTheVerdictRestsOn(unittest.TestCase):
    """Three one-line preferences, each of which could be dropped unnoticed.

    They decide which attempt's evidence the report prints, which reason it
    gives for a dirty baseline, and whether a side's time is a figure or an
    absence. All three mattered on the first real run of this command and
    none of them was pinned.
    """

    def test_a_passing_attempt_that_fired_is_preferred(self) -> None:
        # `_fired_on_pass` asks whether the skill fired on any attempt that
        # passed; this is what keeps `fired_with` and `checks_with` pointing
        # at that same attempt. Drop it and the report shows the checks of an
        # attempt where nothing fired beside a note saying something did --
        # two different runs described as one.
        quiet = _checked("c", True, [_check("x", True)], activated=None, attempt=1)
        fired = _checked("c", True, [_check("x", True)], activated="s", attempt=2)
        self.assertIs(staleness._decisive([quiet, fired]), fired)

    def test_a_passing_attempt_still_beats_a_failing_one(self) -> None:
        # The control: the firing preference must not overtake the passing
        # one, or a side that passed is reported off an attempt that failed.
        failed = _checked("c", False, [_check("x", False)], activated="s", attempt=1)
        passed = _checked("c", True, [_check("x", True)], activated=None, attempt=2)
        self.assertIs(staleness._decisive([failed, passed]), passed)

    def test_a_known_reason_beats_one_nobody_could_establish(self) -> None:
        # They are different findings: one says the baseline demonstrably
        # held something, the other that nobody could tell. A side with one
        # attempt of each has the answer to the second in the first, so
        # reporting "could not be checked" throws away the finding -- and
        # `UNKNOWN_ROOM` is compared as a sentinel downstream, so the swap
        # changes which group the case is reported in, not just its wording.
        unknown = _outcome("c", False)
        unknown.contaminated = engine_behavioral.UNKNOWN_ROOM
        known = _outcome("c", False, attempt=2)
        known.contaminated = "another skill fired: beta"
        self.assertEqual(
            staleness._why_dirty([unknown, known]), "another skill fired: beta"
        )
        self.assertEqual(
            staleness._why_dirty([unknown]), engine_behavioral.UNKNOWN_ROOM,
            "with nothing better it is still reported",
        )

    def test_a_side_that_recorded_no_time_reports_none_not_zero(self) -> None:
        # The one column where reporting nothing as zero inverts the finding.
        # Zero is what a synthesised failure carries for a case inspect never
        # ran, and `0s` beside the graded half's `2m23s` reads as the
        # baseline having been instant -- the exact opposite of the
        # half-hour baseline this command exists to surface.
        never_ran = _checked("c", False, [_check("x", False)])
        never_ran.elapsed_s = 0.0
        self.assertIsNone(staleness._seconds([never_ran]))
        ran = _checked("c", False, [_check("x", False)])
        ran.elapsed_s = 12.5
        self.assertEqual(staleness._seconds([never_ran, ran]), 12.5)


class TestGuardRailsAreNotJudgedAsIfTheyDiscriminated(unittest.TestCase):
    """A guard rail holds with or without the skill -- that is its job.

    Folding that into the verdict marks the checks most worth keeping as dead
    weight, which would push an author to delete exactly the wrong ones.
    """

    def _guard(self, passed: bool):
        return {"kind": "unexpected_behavior", "expectation": "no sudo",
                "passed": passed, "detail": ""}

    def test_a_guard_broken_on_an_attempt_that_was_not_decisive_still_counts(self) -> None:
        # Guards were read off `checks_with`, which is *one* attempt's
        # evidence: `_decisive` picks it on positive claims and firing and
        # knows nothing about guards. So above one attempt a skill that ran
        # the forbidden thing on an attempt that was not chosen was reported
        # as having broken nothing, under a heading calling that the serious
        # finding this command produces.
        summary = staleness.summarize(staleness.pair(
            [_checked("c", True, [_check("do it", True), self._guard(True)],
                      attempt=1),
             _checked("c", False, [_check("do it", False), self._guard(False)],
                      attempt=2)],
            [_checked("c", False, [_check("do it", False), self._guard(True)])],
        ), {})
        self.assertEqual(summary["totals"]["guards_broken_with_skill"], 1)
        self.assertEqual(
            summary["totals"]["guard_checks"], 1,
            "one guard rail, counted once however many attempts ran",
        )
        self.assertIn("forbidden thing", staleness.render_markdown(summary))

    def test_the_guard_state_cannot_change_the_verdict(self) -> None:
        # The claim is held constant and the *guard* is varied, which is the
        # property: a verdict that moved when a guard did would mark every
        # guard-bearing case as showing nothing. Varying the claim instead
        # tested only that the claim decides it, which it would do under a
        # buggy implementation that folded guards in as well.
        for here, there in ((True, True), (True, False), (False, True), (False, False)):
            with self.subTest(guards=(here, there)):
                with_skill = _checked(
                    "c", True, [_check("run the CLI", True), self._guard(here)]
                )
                without = _checked(
                    "c", False, [_check("run the CLI", False), self._guard(there)]
                )
                self.assertEqual(
                    staleness.classify([with_skill], [without]), "earns_it"
                )

    def test_a_case_claiming_nothing_is_not_told_it_is_broken(self) -> None:
        # It has no verdict of its own any more: nothing positive was claimed,
        # so neither side met everything and it comes out `no_signal`. The
        # danger in the collapse is the advice that travels with it -- "a
        # broken case or a hard one" is what every other both-sides-failed
        # case is told, and it is false here. The case is working exactly as
        # written.
        both = _checked("c", True, [self._guard(True)])
        case = staleness.pair([both], [both])[0]
        self.assertEqual(case.verdict, "no_signal")
        report = staleness.render_markdown(staleness.summarize([case], {}))
        self.assertIn("claims nothing the skill could be credited for", report)
        self.assertNotIn("a broken case or a hard one", report)

    def test_a_guard_broken_with_the_skill_is_surfaced(self) -> None:
        # The serious finding: the skill made the agent do the forbidden thing.
        comparisons = staleness.pair(
            [_checked("c", False, [_check("x", True), self._guard(False)])],
            [_checked("c", True, [_check("x", True), self._guard(True)])],
        )
        summary = staleness.summarize(comparisons, {"model": "m", "effort": "e"})
        self.assertEqual(summary["totals"]["guards_broken_with_skill"], 1)
        self.assertIn("forbidden thing", staleness.render_markdown(summary))

    def test_the_evidence_shows_even_when_the_skill_earned_it(self) -> None:
        # The old report skipped `earns_it` cases, so a run whose whole point
        # was that three cases moved printed "nothing to show".
        comparisons = staleness.pair(
            [_checked("c", True, [_check("ran `rocm --version`", True)])],
            [_checked("c", False, [_check("ran `rocm --version`", False)])],
        )
        report = staleness.render_markdown(
            staleness.summarize(comparisons, {"model": "m", "effort": "e"})
        )
        self.assertIn("What the skill changed", report)
        self.assertIn("rocm --version", report)


class TestADirtyBaselineCannotShowWhatAnAgentDoesUnaided(unittest.TestCase):
    """The first real runs had 40 user-level skills in the baseline room.

    One case invoked an unrelated personal skill and another read the skill
    under test straight off the repo; both were reported `no_signal`, which
    claims the agent managed unaided. It had not.
    """

    def _pair(self, reason):
        without = _checked("c", True, [_check("x", True)])
        without.contaminated = reason
        return staleness.pair([_checked("c", True, [_check("x", True)])], [without])

    def test_a_contaminated_baseline_is_ungraded_not_no_signal(self) -> None:
        self.assertEqual(self._pair("another skill fired: oss-contribution")[0].verdict, "ungraded")

    def test_an_earns_it_survives_its_own_contamination(self) -> None:
        # The baseline failed while holding more than it should have. It
        # fails all the harder without it, so voiding the verdict would throw
        # away a conclusion the run is entitled to -- which cost a real run a
        # real verdict before this was split out.
        without = _checked("c", False, [_check("x", False)])
        without.contaminated = "read the skill's own files (rocm-doctor)"
        comparisons = staleness.pair([_checked("c", True, [_check("x", True)])], [without])
        self.assertEqual(comparisons[0].verdict, "earns_it")

    def test_the_report_separates_the_voided_from_the_standing(self) -> None:
        clean_fail = _checked("a", False, [_check("x", False)])
        clean_fail.contaminated = "read the skill's own files (s)"
        passed_both = _checked("b", True, [_check("y", True)])
        passed_both.contaminated = "another skill fired: helper"
        comparisons = staleness.pair(
            [_checked("a", True, [_check("x", True)]), _checked("b", True, [_check("y", True)])],
            [clean_fail, passed_both],
        )
        report = staleness.render_markdown(
            staleness.summarize(comparisons, {"model": "m", "effort": "e"})
        )
        self.assertIn("1 of them are reported `ungraded`", report)
        self.assertIn("1 still stand", report)
        self.assertIn("`a` (earns_it)", report)

    def test_a_clean_baseline_still_reports_no_signal(self) -> None:
        self.assertEqual(self._pair(None)[0].verdict, "no_signal")

    def test_the_reason_reaches_the_report(self) -> None:
        summary = staleness.summarize(
            self._pair("read the skill's own files (quark-torch-llm-ptq)"),
            {"model": "m", "effort": "e"},
        )
        report = staleness.render_markdown(summary)
        self.assertEqual(summary["totals"]["baseline_contaminated"], 1)
        self.assertIn("baseline that was not empty", report)
        self.assertIn("read the skill's own files", report)

    def test_the_command_refuses_an_unisolatable_host_run(self) -> None:
        # Routing has always refused this; staleness needs it more, because
        # the baseline being empty is the measurement rather than an input.
        #
        # Run, not read. The version of this that grepped `cmd_staleness` for
        # "can_isolate_config" passed just as happily with the `not` dropped
        # from the guard, which is the one edit that turns the refusal into a
        # run that reports a contaminated baseline as a clean one.
        with _staleness_harness(self) as harness:
            with mock.patch.object(cli.routing, "can_isolate_config", lambda: False):
                with self.assertRaises(SystemExit) as caught:
                    harness.run(engine="claude-code-no-sandbox")
        self.assertIn("claude-code-no-sandbox", str(caught.exception))
        self.assertEqual(harness.calls, [])

    def test_an_isolatable_host_run_is_allowed_through(self) -> None:
        # The other half of the guard. Without this the test above passes on a
        # command that refuses everything.
        with _staleness_harness(self) as harness:
            with mock.patch.object(cli.routing, "can_isolate_config", lambda: True):
                harness.run(engine="claude-code-no-sandbox")
        self.assertEqual(len(harness.calls), 2)


class TestASkillThatChangedNothingIsToldPlainly(unittest.TestCase):
    """`earns_it | 0` is a true row that says nothing, and this is the one
    result the command exists to surface."""

    def _all_no_signal(self):
        both = [_checked("a", True, [_check("x", True)])]
        return staleness.pair(both, both)

    def test_the_result_is_stated_rather_than_left_in_the_table(self) -> None:
        report = staleness.render_markdown(
            staleness.summarize(self._all_no_signal(), {"model": "m", "effort": "e"})
        )
        self.assertIn("No case in this suite shows the skill doing anything", report)

    def test_a_case_that_moved_is_not_reported_as_one_that_did_not(self) -> None:
        # Found by running the command. A run whose only case was
        # `unattributed` printed "every graded case came out the same with
        # the skill and without it", which was false of the only case in it:
        # it passed with the skill and failed without it. What it lacked was
        # evidence the skill was the reason, and `unattributed` says that.
        moved = staleness.pair(
            [_outcome("a", True, activated=None)], [_outcome("a", False)]
        )
        report = staleness.render_markdown(
            staleness.summarize(moved, {"model": "m", "effort": "e"})
        )
        self.assertEqual(moved[0].verdict, "earns_it")
        self.assertNotIn("No case in this suite shows the skill doing anything", report)

    def test_a_harmful_case_is_not_reported_as_nothing_moving_either(self) -> None:
        report = staleness.render_markdown(
            staleness.summarize(
                staleness.pair([_outcome("a", False)], [_outcome("a", True)]),
                {"model": "m", "effort": "e"},
            )
        )
        self.assertNotIn("No case in this suite shows the skill doing anything", report)

    def test_it_names_both_explanations(self) -> None:
        # Retire the skill and fix the cases are different actions, and the
        # report cannot tell which applies.
        report = staleness.render_markdown(
            staleness.summarize(self._all_no_signal(), {"model": "m", "effort": "e"})
        )
        self.assertIn("stopped earning its place", report)
        self.assertIn("never tested what it knows", report)

    def test_a_run_with_a_discriminating_case_says_nothing_of_the_sort(self) -> None:
        comparisons = staleness.pair(
            [_checked("a", True, [_check("x", True)])],
            [_checked("a", False, [_check("x", False)])],
        )
        report = staleness.render_markdown(
            staleness.summarize(comparisons, {"model": "m", "effort": "e"})
        )
        self.assertNotIn("shows the skill doing anything", report)

    def test_a_run_that_graded_nothing_does_not_claim_the_skill_is_idle(self) -> None:
        # Nothing graded is not the same as nothing changed.
        comparisons = staleness.pair([_checked("a", True, [_check("x", True)])], [])
        report = staleness.render_markdown(
            staleness.summarize(comparisons, {"model": "m", "effort": "e"})
        )
        self.assertNotIn("shows the skill doing anything", report)


class TestAFlakyNoSignalIsNotToldToDeleteTheCase(unittest.TestCase):
    """`no_signal` tells an author the case is not evidence about the skill.

    That is right when both sides managed it every time and wrong when a
    baseline managed it once in three: one baseline pass is enough to deny a
    case `earns_it` and nowhere near enough to call it dead. The verdict
    cannot tell the two apart, so the report does.
    """

    def _report(self, with_results, without_results):
        comparisons = staleness.pair(
            [_outcome("c", ok, attempt=i) for i, ok in enumerate(with_results, 1)],
            [_outcome("c", ok, attempt=i) for i, ok in enumerate(without_results, 1)],
        )
        return staleness.render_markdown(staleness.summarize(comparisons, {}))

    def test_a_side_that_disagreed_with_itself_is_called_out(self) -> None:
        report = self._report([True, True, True], [True, False, False])
        # Asserted on the row rather than on a summary paragraph above it.
        # The paragraph said the same thing twice: `_advice` already tells
        # this reader, in the column where they are looking at the case.
        self.assertIn("the two sides did not settle", report)
        self.assertIn("did not settle", report)

    def test_both_sides_managing_it_every_time_keeps_the_old_advice(self) -> None:
        # "disagreed with itself" is the sentence this class is named for and
        # appears nowhere in the code, so asserting its absence asserted
        # nothing. The string the code emits is "did not settle".
        report = self._report([True, True], [True, True])
        self.assertNotIn("did not settle", report)
        self.assertIn("already did this unaided", report)

    def test_one_attempt_a_side_can_never_read_as_unsettled(self) -> None:
        # One attempt a side cannot disagree with itself, so the unsettled
        # advice must not fire -- and the positive assertion is what makes
        # this test capable of failing at all: without it the only check was
        # for a string nothing emits.
        report = self._report([True], [True])
        self.assertNotIn("did not settle", report)
        self.assertIn("already did this unaided", report)


class TestTheCaveatsTheReportCarries(unittest.TestCase):
    """Report branches that each survived being turned off.

    All of them are prose or a key in the JSON rather than a verdict, so
    none of them can make the command reach a wrong answer. What they can do
    is let a reader take a partial run for a whole one, or compare two runs
    that are not comparable, which is the one way this report misleads
    without being wrong.
    """

    @staticmethod
    def _summary(comparisons, **meta):
        return staleness.summarize(comparisons, meta)

    def _report(self, comparisons, **meta):
        return staleness.render_markdown(self._summary(comparisons, **meta))

    @staticmethod
    def _pair(**kwargs):
        return staleness.pair(
            [_outcome("c", True, **kwargs)], [_outcome("c", False, **kwargs)]
        )

    def test_a_capped_run_says_it_covered_only_part_of_the_suite(self) -> None:
        self.assertIn("covered only the first 2 case(s)",
                      self._report(self._pair(), max_cases=2))
        self.assertNotIn("covered only the first", self._report(self._pair()))

    def test_a_multi_attempt_run_says_what_it_compares_with(self) -> None:
        # The verdict's meaning moves with the attempt count, and nothing
        # else in the report says so.
        many = staleness.pair(
            [_outcome("c", True, attempt=1), _outcome("c", True, attempt=2)],
            [_outcome("c", False, attempt=1), _outcome("c", False, attempt=2)],
        )
        self.assertIn("not with runs at a different count", self._report(many))
        self.assertNotIn("not with runs at a different count",
                         self._report(self._pair()))

    def test_a_room_nobody_could_check_is_named_as_such(self) -> None:
        comparisons = self._pair()
        comparisons[0].baseline_contaminated = engine_behavioral.UNKNOWN_ROOM
        self.assertIn("could not be checked for a clean baseline",
                      self._report(comparisons))
        self.assertEqual(
            self._summary(comparisons)["totals"]["baseline_unknown"], 1
        )

    def test_errored_attempts_are_said_out_loud(self) -> None:
        # A reader comparing `2/2` against `3/3` on the next case cannot
        # otherwise tell the first was asked three times.
        comparisons = staleness.pair(
            [_outcome("c", True, attempt=1),
             _outcome("c", False, attempt=2, error="boom")],
            [_outcome("c", False, attempt=1)],
        )
        self.assertIn("attempt(s) errored and are out of", self._report(comparisons))
        self.assertNotIn("errored and are out of", self._report(self._pair()))

    def test_a_detail_cannot_break_the_table_it_sits_in(self) -> None:
        # A pipe closes the cell and a newline closes the row, so either one
        # turns the rest of the report into something the reader cannot
        # parse. Both come from a judge's own words.
        self.assertEqual(
            staleness._detail(
                {"passed": False, "detail": "it ran `a | b`\nthen stopped"}
            ),
            "it ran `a \\| b` then stopped",
        )

    def test_a_run_that_graded_nothing_says_so(self) -> None:
        # Every case ungraded. The verdict table is all zeroes and true, and
        # the banner is the only thing that tells a reader why.
        errored = staleness.pair(
            [_outcome("c", False, error="boom")], [_outcome("c", False, error="boom")]
        )
        report = self._report(errored)
        self.assertEqual(self._summary(errored)["totals"]["graded"], 0)
        self.assertIn("Nothing was graded both ways", report)
        self.assertIn("No case was graded both ways", report)
        self.assertNotIn("graded cases needed the skill", report)

    def test_a_harmful_case_is_one_worth_a_look(self) -> None:
        # The strongest negative finding the command makes. A `harmful` case
        # missing from the table is the one omission a reader cannot
        # recover from the counts.
        harmful = staleness.pair([_outcome("c", False)], [_outcome("c", True)])
        self.assertEqual(harmful[0].verdict, "harmful")
        report = self._report(harmful)
        self.assertIn("Cases worth a look", report)
        self.assertIn("`c`", report)

    def test_a_case_only_the_baseline_ran_is_still_reported(self) -> None:
        # Dropping it would shrink the denominator instead, so a case the
        # graded half never reached would quietly improve the headline.
        only_baseline = staleness.pair([], [_outcome("c", False)])
        self.assertEqual(len(only_baseline), 1)
        self.assertEqual(only_baseline[0].verdict, "ungraded")
        self.assertIn("`c`", self._report(only_baseline))

    def test_an_unknown_room_is_not_counted_as_a_dirty_one(self) -> None:
        # Two different findings: one says the baseline demonstrably held
        # something, the other that nobody could tell. Folding them together
        # would report a room nobody checked as one that was checked and
        # found dirty.
        comparisons = self._pair()
        comparisons[0].baseline_contaminated = engine_behavioral.UNKNOWN_ROOM
        totals = self._summary(comparisons)["totals"]
        self.assertEqual(totals["baseline_contaminated"], 0)
        self.assertEqual(totals["baseline_unknown"], 1)

    def test_the_summary_counts_each_skill_separately(self) -> None:
        comparisons = staleness.pair(
            [_outcome("a", True, skill="one"), _outcome("b", True, skill="two")],
            [_outcome("a", False, skill="one"), _outcome("b", True, skill="two")],
        )
        per_skill = self._summary(comparisons)["per_skill"]
        self.assertEqual(sorted(per_skill), ["one", "two"])
        self.assertEqual(per_skill["one"]["earns_it"], 1)
        self.assertEqual(per_skill["two"]["earns_it"], 0)


class TestAReportWithNothingGradedAssertsNothingAboutGradedCases(unittest.TestCase):
    """Sentences whose condition is not the thing they assert.

    The same fault as the note that told a reader nothing had moved on a run
    where something had, which a live run caught and a unit test had not. Each
    of these printed a fact about graded cases on a run that graded none.
    """

    def _report(self, comparisons):
        return staleness.render_markdown(staleness.summarize(comparisons, {}))

    def _guard(self, passed):
        return {"kind": "unexpected_behavior", "expectation": "no sudo",
                "passed": passed, "detail": "" if passed else "ran sudo"}

    def test_a_guards_only_run_is_not_told_its_graded_cases_came_out_well(self) -> None:
        report = self._report(staleness.pair(
            [_checked("c", True, [self._guard(True)])],
            [_checked("c", True, [self._guard(True)])],
        ))
        # The string the code emits is "Every graded case needed the skill";
        # "Every graded case either" appears nowhere in it, so asserting the
        # absence of that one asserted nothing at all. The positive
        # assertion below is what this test rests on either way -- it is the
        # sentence the branch under test prints.
        self.assertNotIn("Every graded case needed the skill", report)
        self.assertIn("Every case here only forbids things", report)

    def test_a_broken_guard_is_not_followed_by_nothing_to_look_at(self) -> None:
        # The strongest finding this command produces, contradicted two
        # paragraphs later by the weakest sentence in it. A `guards_only` case
        # is not graded and is not nothing: it ran on both sides and its
        # guards were checked.
        report = self._report(staleness.pair(
            [_checked("c", False, [self._guard(False)])],
            [_checked("c", True, [self._guard(True)])],
        ))
        self.assertIn("the skill doing the forbidden thing", report)
        self.assertNotIn("nothing to look at here", report)
        self.assertIn("that is the skill doing the forbidden thing", report)
        self.assertNotIn("nothing to look at here", report)

    def test_a_run_with_no_guards_either_still_says_there_is_nothing(self) -> None:
        report = self._report(staleness.pair([_outcome("c", True)], []))
        self.assertIn("nothing to look at here", report)

    def test_a_case_that_ran_on_one_side_is_not_told_every_case_ran_twice(self) -> None:
        report = self._report(staleness.pair([_outcome("c", True)], []))
        self.assertIn("ran on one side only", report)
        self.assertNotIn("Every case ran", report)

    def test_nothing_compared_is_not_reported_as_every_claim_matching(self) -> None:
        # Both sides stopped before grading anything, so there is no claim to
        # have come out the same. "Every claim matched" is a statement about
        # the skill; this run never reached one.
        sides = []
        for _ in range(2):
            attempt = _checked("c", False, [], attempt=1)
            attempt.error = "API Error: 504"
            sides.append([attempt])
        report = self._report(staleness.pair(*sides))
        self.assertIn("Nothing was compared", report)
        self.assertNotIn("every claim came out the same", report)

    def test_a_run_that_did_grade_still_says_so(self) -> None:
        report = self._report(staleness.pair([_outcome("c", True)], [_outcome("c", True)]))
        self.assertIn("Every case ran twice", report)
        self.assertNotIn("nothing to look at here", report)


class TestTheCostControlsBindBothHalvesEqually(unittest.TestCase):
    """`--max-cases` and `--attempts` decide what a run costs.

    Both halves have to grade the same cases the same number of times. A cap
    that gave the baseline a different set, or a repeat count that reached one
    leg and not the other, would compare two runs that answered different
    questions -- and nothing in the report would say so.
    """

    def _args(self, **kwargs):
        defaults = dict(
            extended=True, only="", max_cases=0, attempts=1, concurrency=0,
            engine="claude-code-no-sandbox", model="opus", effort="high",
        )
        return types.SimpleNamespace(**{**defaults, **kwargs})

    def _cases(self):
        return [
            datasets.Case(id=f"{skill}-{i}", skill=skill, prompt="p",
                          skill_should_trigger=True, expected_behavior=["do it"])
            for skill in ("alpha", "beta") for i in range(3)
        ]

    def _select(self, args):
        cases = self._cases()
        with mock.patch.object(
            datasets, "load_dataset",
            lambda skill, extended=True: [c for c in cases if c.skill == skill],
        ):
            return [c.id for c in cli._gradable_cases(args, ["alpha", "beta"])]

    def test_no_cap_grades_everything(self) -> None:
        self.assertEqual(len(self._select(self._args())), 6)

    def test_the_cap_is_per_skill(self) -> None:
        # Over the whole run instead, a four-skill run would spend its budget
        # on the first dataset and report the rest as having nothing to grade.
        self.assertEqual(
            self._select(self._args(max_cases=2)),
            ["alpha-0", "alpha-1", "beta-0", "beta-1"],
        )

    def test_the_cap_is_applied_after_only(self) -> None:
        self.assertEqual(
            self._select(self._args(max_cases=1, only="alpha-1,alpha-2,beta-0")),
            ["alpha-1", "beta-0"],
        )

    def test_both_halves_get_the_same_set(self) -> None:
        args = self._args(max_cases=2)
        self.assertEqual(self._select(args), self._select(args))

    def test_the_repeat_count_reaches_the_engine(self) -> None:
        # Without this the flag parses, the report says the cases ran several
        # times, and inspect ran each of them once.
        seen = {}
        with mock.patch.object(engine_behavioral, "sandbox_spec"), \
                mock.patch.object(engine_prerequisites, "on_host",
                                  lambda skill: contextlib.nullcontext({})), \
                mock.patch.object(engine_behavioral, "stop_requested", lambda: False), \
                mock.patch.object(engine_behavioral, "build_task", lambda *a, **k: "task"), \
                mock.patch.object(engine_behavioral, "models", mock.MagicMock()), \
                mock.patch.object(engine_behavioral, "run_eval",
                                  lambda ev, task, **kw: seen.update(kw) or []), \
                contextlib.redirect_stdout(io.StringIO()):
            engine_behavioral.run(
                ["alpha"], self._cases()[:1], "mockllm/model", "high",
                solver_factory=None, attempts=3, concurrency=8,
            )
        self.assertEqual(seen.get("epochs"), 3)
        self.assertEqual(seen.get("max_samples"), 8)

    def test_which_half_it_is_reaches_the_task(self) -> None:
        # `baseline` names the task and tags the log. Dropping it from this
        # call builds a graded task out of a baseline run, so the two halves
        # land in the log directory under one name and both are tagged as
        # the graded one.
        seen = {}
        with mock.patch.object(engine_behavioral, "sandbox_spec"), \
                mock.patch.object(engine_prerequisites, "on_host",
                                  lambda skill: contextlib.nullcontext({})), \
                mock.patch.object(engine_behavioral, "stop_requested", lambda: False), \
                mock.patch.object(engine_behavioral, "build_task",
                                  lambda *a, **k: seen.update(k) or "task"), \
                mock.patch.object(engine_behavioral, "models", mock.MagicMock()), \
                mock.patch.object(engine_behavioral, "run_eval",
                                  lambda ev, task, **kw: []), \
                contextlib.redirect_stdout(io.StringIO()):
            engine_behavioral.run(
                ["alpha"], self._cases()[:1], "mockllm/model", "high",
                solver_factory=None, baseline=True,
            )
        self.assertTrue(seen.get("baseline"))

    def test_an_ordinary_run_asks_for_nothing_extra(self) -> None:
        # `behavioral` and `routing` must be untouched by flags only
        # `staleness` carries.
        seen = {}
        with mock.patch.object(engine_behavioral, "sandbox_spec"), \
                mock.patch.object(engine_prerequisites, "on_host",
                                  lambda skill: contextlib.nullcontext({})), \
                mock.patch.object(engine_behavioral, "stop_requested", lambda: False), \
                mock.patch.object(engine_behavioral, "build_task", lambda *a, **k: "task"), \
                mock.patch.object(engine_behavioral, "models", mock.MagicMock()), \
                mock.patch.object(engine_behavioral, "run_eval",
                                  lambda ev, task, **kw: seen.update(kw) or []), \
                contextlib.redirect_stdout(io.StringIO()):
            engine_behavioral.run(
                ["alpha"], self._cases()[:1], "mockllm/model", "high",
                solver_factory=None,
            )
        self.assertEqual(seen.get("epochs"), 1)
        self.assertNotIn("max_samples", seen)


class TestAFlagThatCannotDoAnythingIsRefused(unittest.TestCase):
    """The repo's habit: refuse an argument rather than accept and ignore it.

    A flag the command cannot act on is refused rather than accepted and
    ignored, so nobody believes they measured something they did not.
    """

    def _run(self, *argv):
        parser = cli.build_parser()
        with self.assertRaises(SystemExit) as caught:
            cli.cmd_staleness(parser.parse_args(["staleness", *argv]))
        return str(caught.exception)

    def test_a_run_of_no_attempts_is_refused(self) -> None:
        self.assertIn("would run nothing", self._run("--attempts", "0"))

    def test_a_negative_count_is_refused(self) -> None:
        # Both halves of the condition. Only `--concurrency` was covered, so
        # dropping `--max-cases` from it left a cap of -1 to reach
        # `_gradable_cases`, where a negative slice silently selects nothing.
        self.assertIn("cannot be negative", self._run("--concurrency", "-1"))
        self.assertIn("cannot be negative", self._run("--max-cases", "-1"))

    def test_a_harness_with_no_staleness_leg_is_refused(self) -> None:
        # The baseline half is only a measurement if the room is empty, and
        # the check that establishes that reads Claude Code's credentials and
        # no other harness's. Against another agent it would report an
        # isolated room it never isolated, which is the one error this whole
        # command exists to avoid making.
        self.assertIn("no staleness leg", self._run("--harness", "copilot"))

    def test_the_environment_can_name_that_harness_too(self) -> None:
        with mock.patch.dict(os.environ, {"SKILLSCOPE_HARNESS": "copilot"}):
            self.assertIn("no staleness leg", self._run())

    def test_the_default_harness_is_not_refused(self) -> None:
        # The refusal is about the room check, not about the flag. Naming the
        # default explicitly has to behave exactly like not naming it.
        #
        # This used to pass a flag that returned before the guard was ever
        # reached -- so it asserted the absence of a refusal that could not
        # have fired, and would have gone on passing had the guard been
        # written to refuse the default too.
        #
        # Stopped at the preflight rather than let through it. Past the
        # guard the next thing `cmd_staleness` does is `_prepare_graded_run`,
        # which probes model reachability and spawns the real `claude` CLI
        # whenever credentials happen to be in the environment -- which they
        # are on a developer machine and on a credentialed runner. This class
        # is meant to start no agent and touch no network, and every sibling
        # test is refused before reaching that call. Raising from the stub
        # proves the guard did not fire *and* that execution got as far as
        # the preflight.
        with mock.patch.object(
            cli, "_prepare_graded_run",
            side_effect=SystemExit("error: preflight reached"),
        ):
            message = self._run("--harness", "claude-code")
        self.assertNotIn("no staleness leg", message)
        self.assertIn("preflight reached", message)

    def _pair(self, with_results, without_results):
        return staleness.pair(
            [_outcome("c", ok, attempt=i) for i, ok in enumerate(with_results, 1)],
            [_outcome("c", ok, attempt=i) for i, ok in enumerate(without_results, 1)],
        )[0]

    def test_the_counts_reach_the_comparison(self) -> None:
        case = self._pair([True, True, True], [False, False, False])
        self.assertEqual((case.passes_with, case.attempts_with), (3, 3))
        self.assertEqual((case.passes_without, case.attempts_without), (0, 3))

    def test_one_attempt_each_is_the_rule_that_was_there_before(self) -> None:
        # The property that makes this safe to add: at one attempt a side,
        # every verdict is the one the single-pair rule gave.
        self.assertEqual(self._pair([True], [False]).verdict, "earns_it")
        self.assertEqual(self._pair([True], [True]).verdict, "no_signal")
        self.assertEqual(self._pair([False], [True]).verdict, "harmful")
        self.assertEqual(self._pair([False], [False]).verdict, "no_signal")

    def test_a_side_passes_when_any_attempt_did(self) -> None:
        # "Any" rather than "all". A skill that works two times in three has
        # done something, and counting it as a side that failed would say it
        # had not.
        case = self._pair([False, True, False], [False, False, False])
        self.assertEqual(case.verdict, "earns_it")
        self.assertEqual(case.passes_with, 1)

    def test_two_flaky_sides_are_no_signal_and_say_so_in_the_counts(self) -> None:
        # The verdict cannot tell this from a clean `no_signal`, which is why
        # the counts are printed beside it.
        case = self._pair([True, False], [False, True])
        self.assertEqual(case.verdict, "no_signal")
        self.assertEqual((case.passes_with, case.passes_without), (1, 1))

    def test_a_baseline_that_managed_it_once_takes_the_case_to_no_signal(self) -> None:
        # The rule written down, because nothing asserted it and so the docs
        # and the code were free to disagree about it -- `docs/usage.md` and
        # `_passes` both said `2/3` against `1/3` was `earns_it`. It is not.
        #
        # What follows from "any attempt passed" is that a higher attempt
        # count is a *higher bar*: `earns_it` at three needs the baseline to
        # have failed all three times. So a verdict compares with one taken
        # at the same count and not with one taken at another.
        self.assertEqual(
            self._pair([True, True, False], [False, True, False]).verdict, "no_signal"
        )
        self.assertEqual(
            self._pair([True, True, True], [False, False, False]).verdict, "earns_it"
        )
        self.assertEqual(
            self._pair([True, True, True], [True, False, False]).verdict, "no_signal"
        )

    def test_an_errored_attempt_leaves_the_others_their_say(self) -> None:
        # One dropped connection of three is not a side that measured
        # nothing. The denominator shrinks; the verdict stands on the rest.
        case = staleness.pair(
            [_outcome("c", True, attempt=1),
             _outcome("c", False, attempt=2, error="API Error: 504"),
             _outcome("c", True, attempt=3)],
            [_outcome("c", False, attempt=i) for i in (1, 2, 3)],
        )[0]
        self.assertEqual(case.verdict, "earns_it")
        self.assertEqual((case.passes_with, case.attempts_with), (2, 2))
        self.assertEqual(case.errored_with, 1)

    def test_a_side_whose_every_attempt_errored_is_ungraded(self) -> None:
        case = staleness.pair(
            [_outcome("c", False, attempt=i, error="boom") for i in (1, 2)],
            [_outcome("c", False, attempt=i) for i in (1, 2)],
        )[0]
        self.assertEqual(case.verdict, "ungraded")
        self.assertEqual((case.attempts_with, case.errored_with), (0, 2))


class TestContaminationVoidsOnTheAttemptTheVerdictRestsOn(unittest.TestCase):
    """A dirty baseline voids what it actually refutes, and no more.

    `no_signal` and `harmful` claim the baseline *managed* something unaided.
    An attempt it failed cannot be the attempt they rest on, so contamination
    there refutes nothing. With one attempt a side the two readings agree;
    they part company once a side can be dirty on one attempt and pass on
    another.
    """

    def _baseline(self, passed, contaminated, attempt=1):
        outcome = _outcome("c", passed, attempt=attempt)
        outcome.contaminated = contaminated
        return outcome

    def test_a_dirty_baseline_that_passed_voids_no_signal(self) -> None:
        case = staleness.pair(
            [_outcome("c", True)], [self._baseline(True, "another skill fired: beta")]
        )[0]
        self.assertEqual(case.verdict, "ungraded")
        self.assertTrue(case.baseline_dirty_on_pass)

    def test_a_dirty_baseline_that_failed_leaves_earns_it_standing(self) -> None:
        # It fails all the harder without what it should not have had, so
        # voiding it would throw away a conclusion the run is entitled to.
        case = staleness.pair(
            [_outcome("c", True)], [self._baseline(False, "another skill fired: beta")]
        )[0]
        self.assertEqual(case.verdict, "earns_it")
        self.assertFalse(case.baseline_dirty_on_pass)
        self.assertTrue(case.baseline_contaminated, "the finding is still reported")

    def test_a_clean_passing_attempt_is_not_voided_by_a_dirty_failed_one(self) -> None:
        case = staleness.pair(
            [_outcome("c", True, attempt=1)],
            [self._baseline(False, "another skill fired: beta", attempt=1),
             self._baseline(True, None, attempt=2)],
        )[0]
        self.assertEqual(case.verdict, "no_signal")
        self.assertFalse(case.baseline_dirty_on_pass)

    def test_a_dirty_baseline_that_passed_voids_harmful_too(self) -> None:
        # The other half of `VOIDED_BY_CONTAMINATION`, and the one the module
        # calls rare and worth stopping for. Nothing asserted it, so dropping
        # `harmful` from that tuple left the whole suite green.
        case = staleness.pair(
            [_outcome("c", False)],
            [self._baseline(True, "read the skill's own files (x)")],
        )[0]
        self.assertEqual(case.verdict, "ungraded")

    def test_a_verdict_resting_on_a_clean_attempt_is_not_called_a_failure(self) -> None:
        # The paragraph that explains which verdicts survive contamination
        # told the reader they rest on the baseline having *failed*. For this
        # case the baseline passed: it was dirty on an attempt it failed and
        # clean on the one the verdict rests on.
        comparisons = staleness.pair(
            [_outcome("c", True, attempt=1)],
            [self._baseline(False, "another skill fired: beta", attempt=1),
             self._baseline(True, None, attempt=2)],
        )
        report = staleness.render_markdown(staleness.summarize(comparisons, {}))
        self.assertIn("rest on a clean attempt", report)
        self.assertNotIn("rest on the baseline *failing*", report)

    def test_a_baseline_that_passed_nothing_is_not_told_it_passed(self) -> None:
        # The same paragraph, the other way wrong. `no_signal` covers both
        # sides *failing* as well as both passing, and `dirty_on_pass` fires
        # only on an attempt that passed -- so a baseline dirty on the one
        # attempt it had, and failing it, is never voided and landed in the
        # group whose sentence says the baseline "passed on an attempt that
        # was clean". It passed on no attempt at all. One side one attempt:
        # `--attempts` is not needed to reach this.
        comparisons = staleness.pair(
            [_outcome("c", False)],
            [self._baseline(False, "another skill fired: beta")],
        )
        self.assertEqual(comparisons[0].verdict, "no_signal")
        self.assertEqual(comparisons[0].passes_without, 0)
        report = staleness.render_markdown(staleness.summarize(comparisons, {}))
        self.assertNotIn("rest on a clean attempt", report)
        self.assertIn("passed nothing on any attempt", report)


class TestEarningItIsReportedWithWhetherTheSkillFired(unittest.TestCase):
    """Installing a skill does not make an agent use it.

    Firing used to be a verdict of its own (`unattributed`). It is now a flag
    on the comparison and a note in the report, which is a weaker statement
    than a verdict and the honest one: the outcome did differ, so the case is
    `earns_it`; what is unknown is whether the skill is why. The distinction
    still has to survive, or a case the skill never touched is credited to it
    in the one number this command is read for.
    """

    def _pair(self, activated):
        with_skill = _checked("c", True, [_check("ran the CLI", True)])
        with_skill.activated = activated
        return staleness.pair(
            [with_skill], [_checked("c", False, [_check("ran the CLI", False)])]
        )

    def test_the_firing_is_carried_onto_the_comparison(self) -> None:
        self.assertTrue(self._pair("rocm-doctor")[0].fired_with)
        self.assertFalse(self._pair(None)[0].fired_with)

    def test_the_order_of_two_passing_attempts_does_not_decide_it(self) -> None:
        # Read off `_decisive`'s pick -- the *first* passing attempt -- the
        # same two runs in the other order came out as not having fired.
        # Which of two attempts happened to run first is not a property of
        # the skill.
        for order in ((None, "rocm-doctor"), ("rocm-doctor", None)):
            with self.subTest(order=order):
                case = staleness.pair(
                    [_checked("c", True, [_check("ran the CLI", True)],
                              attempt=i, activated=fired)
                     for i, fired in enumerate(order, 1)],
                    [_checked("c", False, [_check("ran the CLI", False)])],
                )[0]
                self.assertEqual(case.verdict, "earns_it")
                self.assertTrue(case.fired_with)

    def test_an_attempt_that_fired_and_failed_does_not_count_as_firing(self) -> None:
        # The `_met(a) and` half of the guard. The skill fired on an attempt
        # the agent *failed*, and the attempt that passed never opened it.
        # "The skill fired" and "the skill moved the outcome" are the two
        # claims this keeps apart, and this is where they come apart hardest.
        case = staleness.pair(
            [_checked("c", False, [_check("x", False)], attempt=1, activated="s"),
             _checked("c", True, [_check("x", True)], attempt=2, activated=None)],
            [_checked("c", False, [_check("x", False)], attempt=1, activated=None)],
        )[0]
        self.assertEqual(case.verdict, "earns_it")
        self.assertFalse(case.fired_with)

    def test_a_case_that_moved_without_firing_is_still_counted(self) -> None:
        # The change from the longer taxonomy, stated outright. The outcome
        # differed, so it is `earns_it` and it is in the share. What is not
        # known is whether the skill is why, which the count below carries.
        totals = staleness.summarize(
            self._pair(None), {"model": "m", "effort": "e"}
        )["totals"]
        self.assertEqual(totals["earns_it"], 1)
        self.assertEqual(totals["earns_it_unfired"], 1)
        self.assertEqual(totals["discriminating"], 1.0)

    def test_a_case_that_moved_after_firing_is_not_flagged(self) -> None:
        totals = staleness.summarize(
            self._pair("rocm-doctor"), {"model": "m", "effort": "e"}
        )["totals"]
        self.assertEqual(totals["earns_it"], 1)
        self.assertEqual(totals["earns_it_unfired"], 0)

    def test_the_reader_is_warned_before_believing_the_number(self) -> None:
        # The share now counts these, so the warning is what keeps it honest.
        # It has to come before the reader reaches the case table.
        summary = staleness.summarize(self._pair(None), {"model": "m", "effort": "e"})
        report = staleness.render_markdown(summary)
        self.assertIn("passed without the skill ever firing", report)
        self.assertLess(
            report.index("without the skill ever firing"),
            report.index("### Cases worth a look"),
        )

    def test_a_clean_run_says_nothing_about_firing(self) -> None:
        # No note when every earns_it fired: an unconditional one would be
        # noise, and noise is what gets skipped on the run that matters.
        report = staleness.render_markdown(
            staleness.summarize(self._pair("rocm-doctor"), {"model": "m", "effort": "e"})
        )
        self.assertNotIn("without the skill ever firing", report)


class TestTheBaselineRunIsTheSameRunWithoutTheSkill(unittest.TestCase):
    """The flag has to reach the driver, or the two halves are not comparable."""

    def _staged(self, *, install: bool) -> list:
        """Whether the solver reached `install_skill`, for one value of the flag.

        Driven rather than read. The earlier version of this asserted that the
        signature had an `install` parameter defaulting to True, which says
        nothing about whether the flag reaches the staging step -- and the
        staging step is the entire difference between the two halves.

        The CLI call after it is cut off by giving it no output to parse, which
        is the first thing the solver refuses: staging has already happened or
        not by then.
        """
        import asyncio

        staged: list[Path] = []
        workspace = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, workspace, ignore_errors=True)

        async def no_workspace():
            return workspace

        async def no_output(*args, **kwargs):
            return types.SimpleNamespace(returncode=0, stdout="", stderr="")

        solve = engine_no_sandbox.claude_code_no_sandbox(
            None, None, Path("alpha"), install=install
        )
        state = types.SimpleNamespace(input_text="p", messages=[], store=None)
        with mock.patch.object(engine_no_sandbox, "_workspace", no_workspace), \
                mock.patch.object(
                    engine_no_sandbox, "install_skill",
                    lambda d, w, skills_dir=None: staged.append(d),
                ), \
                mock.patch("inspect_ai.util.subprocess", no_output):
            with self.assertRaises(RuntimeError):
                asyncio.run(solve(state, None))
        return staged

    def test_the_host_driver_stages_nothing_when_asked_not_to(self) -> None:
        self.assertEqual(self._staged(install=False), [])

    def test_the_host_driver_stages_the_skill_when_asked_to(self) -> None:
        # The other half: a driver that staged nothing ever would pass the
        # test above while making both halves the baseline.
        self.assertEqual(self._staged(install=True), [Path("alpha")])

    def test_the_task_name_says_which_half_it_is(self) -> None:
        # Both halves write into one log directory; a name that did not say
        # would leave the two indistinguishable on disk. Asserted on the names
        # the two calls actually produce, rather than on the source containing
        # the suffix somewhere.
        repo = Repo(self)
        repo.skill("alpha", dataset=tier0_dataset("alpha"))
        repo.activate()
        cases = [c for c in datasets.load_all_cases() if c.skill == "alpha"][:1]

        graded = engine_behavioral.build_task(
            "alpha", cases, "mockllm/model", solver_factory=lambda d, env: None
        )
        baseline = engine_behavioral.build_task(
            "alpha", cases, "mockllm/model",
            solver_factory=lambda d, env: None, baseline=True,
        )
        self.assertFalse(graded.name.endswith("-baseline"))
        self.assertTrue(baseline.name.endswith("-baseline"))
        self.assertIn("graded", graded.tags)
        self.assertIn("baseline", baseline.tags)


class TestTheDetectorKeepsItsTwoAnswersApart(unittest.TestCase):
    """`_inspect_room` answers two questions, and they must not cross.

    `fired` is `None` or exactly the skill under test -- `detect_activation` is
    called with `skills=[skill]`, so there is nothing else it can legitimately
    be. When the two answers shared one `if/elif`, a second `other:<name>` hit
    arriving after `why` was already set fell through to the `elif` and was
    recorded as the skill having fired.

    That string then reads as truthy everywhere downstream: `activated_with`
    on the `Comparison`, and the `earns_it` / `unattributed` split, which
    turns on exactly that field. So a case was credited to a skill that never
    fired on exactly the contaminated runs that most need the opposite, and
    the marker landed verbatim in both JSON reports.
    """

    def _sample(self, calls):
        return _FakeSample(messages=[_FakeMessage("m", calls)], events=[])

    def _call(self, name, arguments=None):
        call = _FakeCall("toolu_1", function=name)
        call.arguments = arguments or {}
        return call

    def _inspect(self, sample, skill="alpha"):
        from skillscope.engine import routing as routing_engine

        # Marks for the skill, so the room is knowable and `why` reports
        # what this class is about rather than `UNKNOWN_ROOM`. No case here
        # names a path, so nothing can match them.
        with mock.patch.object(
            engine_behavioral, "_skill_marks",
            lambda name: (f"/nonexistent/skills/{name}", f".claude/skills/{name}"),
        ):
            return engine_behavioral._inspect_room(routing_engine, sample, skill)

    def test_a_contamination_marker_is_never_reported_as_the_skill(self) -> None:
        # Two `other:` hits. The first sets `why`; the second used to find it
        # already set, fail the first condition, and land in `fired`.
        sample = self._sample([
            self._call("Skill", {"command": "beta"}),
            self._call("Skill", {"command": "gamma"}),
        ])
        fired, why = self._inspect(sample)
        self.assertIsNone(fired)
        self.assertIsNotNone(why)
        self.assertIn("another skill fired", why)

    def test_the_skill_under_test_is_still_reported_when_it_fires(self) -> None:
        # The other half: a fix that reports nothing would pass the test above.
        sample = self._sample([self._call("Skill", {"command": "alpha"})])
        fired, why = self._inspect(sample)
        self.assertEqual(fired, "alpha")
        self.assertIsNone(why)

    def test_a_marker_cannot_reach_the_report_as_an_activation(self) -> None:
        # The consequence, asserted where it is read: a truthy garbage string
        # read as an activation suppresses the note this totals.
        sample = self._sample([
            self._call("Skill", {"command": "beta"}),
            self._call("Skill", {"command": "gamma"}),
        ])
        fired, _ = self._inspect(sample)
        graded = behavior.BehaviorOutcome(
            id="c", skill="alpha", prompt="p", passed=True, elapsed_s=0.0,
            checks=[_check("do it", True)], activated=fired,
        )
        without = _checked("c", False, [_check("do it", False)], skill="alpha")
        totals = staleness.summarize(
            staleness.pair([graded], [without]), {"model": "m", "effort": "e"}
        )["totals"]
        self.assertEqual(totals["earns_it_unfired"], 1)
        self.assertEqual(totals["earns_it"], 1)


class TestTheSandboxedBaselineIsGivenNoSkill(unittest.TestCase):
    """The baseline half of the `claude-code` leg, built and read.

    `install` was asserted by grepping this function's source, so the whole
    of what it controls -- the staging solver, the agent's own `skills`
    argument, the task name, the metadata and the tags -- could be wired to
    the graded value with the suite green. That failure is silent in the
    worst way: the baseline becomes a second graded run, every case comes
    out `no_signal`, and the report says the skill earns nothing.

    `inspect_swe` is not installed in the unit job, so `claude_code` is
    stubbed the way `TestEveryLegThinksAsHardAsItWasTold` stubs it. The stub
    returns a real solver so `chain` still builds.
    """

    def setUp(self) -> None:
        self.repo = Repo(self)
        # The behavioural dataset, not `tier0_dataset`: `verify.run` skips a
        # skill with no case asserting a behaviour, so the graded leg would
        # never be built.
        self.repo.skill("run", dataset=_behavioral_dataset("run"))
        self.repo.activate()
        self.cases = [c for c in datasets.load_all_cases()
                      if c.skill == "run" and c.has_behavior][:1]

    def _task(self, install: bool):
        seen: dict = {}
        fake = types.ModuleType("inspect_swe")
        fake.claude_code = lambda **k: seen.update(agent=k) or engine_verify._ensure_workdir()
        staging = lambda skills: seen.update(staged=skills) or engine_verify._ensure_workdir()  # noqa: E731
        with mock.patch.dict(sys.modules, {"inspect_swe": fake}), \
                mock.patch.object(engine_verify, "complete_skills_solver", staging):
            task = engine_verify.build_task(
                "run", self.cases, "mockllm/model", effort="high", install=install,
            )
        return task, seen

    def test_the_baseline_stages_nothing_and_is_told_nothing(self) -> None:
        task, seen = self._task(install=False)
        self.assertEqual(seen["staged"], {}, "the baseline staged the skill")
        self.assertEqual(seen["agent"]["skills"], [], "the agent was given the skill")
        self.assertIn("baseline", task.tags)
        self.assertTrue(task.name.endswith("-baseline"))

    def test_the_graded_half_gets_the_skill_both_ways(self) -> None:
        # The control. Each assertion above reads the same on both halves
        # unless the other half is built too.
        task, seen = self._task(install=True)
        self.assertEqual(list(seen["staged"]), ["run"])
        self.assertEqual(len(seen["agent"]["skills"]), 1)
        self.assertIn("graded", task.tags)
        self.assertFalse(task.name.endswith("-baseline"))

    def test_the_runner_hands_its_half_down_to_the_task(self) -> None:
        # The join: `run(install=False)` has to reach `build_task`. Dropping
        # it there builds a graded task from a baseline run, which no
        # assertion above can see.
        seen: dict = {}
        with mock.patch.object(engine_verify, "require", lambda: None), \
                mock.patch.object(engine_verify.sandbox_spec, "require_provider",
                                  lambda: None), \
                mock.patch.object(engine_verify, "build_task",
                                  lambda *a, **k: seen.update(k) or "task"), \
                mock.patch.object(engine_verify.behavioral, "run_eval",
                                  lambda ev, task, **kw: seen.update(kw) or []):
            engine_verify.run(
                ["run"], self.cases, "mockllm/model", "high",
                install=False, attempts=3,
            )
        self.assertFalse(seen["install"])
        self.assertEqual(seen["epochs"], 3)


class TestContaminationIsJudgedOnTheSkillsRealPath(unittest.TestCase):
    """A bare skill name is not evidence that the skill's files were read.

    `structure.py` allows a single-word name and sets no minimum length, and
    single-word names are the norm -- Anthropic ship `pdf`, `docx`, `pptx`. The
    heuristic matched `/{skill}/` as a substring of every tool call's
    serialised arguments, so a skill named `run` was reported as contaminated
    by any agent that touched `/run/user/1000`, and `docs`, `test`, `tools` or
    `scripts` by any ordinary path.

    The cost of that false positive is the highest there is here:
    `_voided_if_dirty` converts `no_signal` and `harmful` -- the two verdicts
    the command exists to surface -- into `ungraded`, and the report states the
    contamination as fact.
    """

    def setUp(self) -> None:
        self.repo = Repo(self)
        self.repo.skill("run", dataset=tier0_dataset("run"))
        self.repo.activate()

    def _why(self, arguments, skill="run"):
        from skillscope.engine import routing as routing_engine

        call = _FakeCall("toolu_1", function="Read")
        call.arguments = arguments
        sample = _FakeSample(messages=[_FakeMessage("m", [call])], events=[])
        return engine_behavioral._inspect_room(routing_engine, sample, skill)[1]

    def test_an_unrelated_path_sharing_the_skills_name_is_not_contamination(self) -> None:
        self.assertIsNone(self._why({"file_path": "/run/user/1000/bus"}))

    def test_a_bash_command_mentioning_the_name_is_not_contamination(self) -> None:
        self.assertIsNone(
            self._why({"command": "ls /run/systemd && mkdir -p build/run/out"})
        )

    def test_the_skills_own_directory_still_counts(self) -> None:
        own = str(config.active().skill_path("run") / "SKILL.md")
        self.assertIn("read the skill's own files", self._why({"file_path": own}))

    def test_the_staged_copy_still_counts(self) -> None:
        staged = "/tmp/ws-1234/.claude/skills/run/reference.md"
        self.assertIn("read the skill's own files", self._why({"file_path": staged}))

    def test_a_bash_command_naming_the_real_directory_still_counts(self) -> None:
        own = str(config.active().skill_path("run"))
        self.assertIn(
            "read the skill's own files", self._why({"command": f"cat {own}/SKILL.md"})
        )

    def test_the_harness_staging_directory_still_counts(self) -> None:
        self.assertIn(
            "read the skill's own files",
            self._why({"file_path": "/opt/_bundled_skills/run/SKILL.md"}),
        )

    def test_a_sibling_skill_whose_name_extends_this_one_is_not_this_one(self) -> None:
        # The false positive that survived the first fix in the shell branch,
        # because the staged mark carried no trailing boundary there while
        # the structured branch used `_under`. `run-extra` is its own skill.
        self.assertIsNone(
            self._why({"command": "cat /home/u/.claude/skills/run-extra/SKILL.md"})
        )
        self.assertIsNone(
            self._why({"file_path": "/home/u/.claude/skills/run-extra/SKILL.md"})
        )

    def test_a_name_the_skills_own_name_is_a_prefix_of_is_not_a_hit(self) -> None:
        own = str(config.active().skill_path("run"))
        self.assertIsNone(self._why({"file_path": f"{own}.bak/SKILL.md"}))

    def test_the_staged_copy_is_found_by_the_relative_name(self) -> None:
        # `no_sandbox` runs the agent with `cwd=workspace`, so this is the
        # natural shell form. A mark anchored with a leading separator missed
        # it, and a missed contamination is the worse direction: the baseline
        # is then reported clean, as fact.
        self.assertIn(
            "read the skill's own files",
            self._why({"command": "cat .claude/skills/run/SKILL.md"}),
        )

    def test_an_argument_the_field_list_never_named_is_still_read(self) -> None:
        # `pattern` is Glob's primary argument and is often its only one, so
        # the old fixed field list made the call invisible. The tool surface
        # is open, so the list was always going to drift behind it.
        own = str(config.active().skill_path("run"))
        self.assertIn(
            "read the skill's own files", self._why({"pattern": f"{own}/**/*.md"})
        )

    def test_a_tool_naming_its_arguments_anything_is_still_read(self) -> None:
        # An MCP tool names its arguments whatever it likes.
        own = str(config.active().skill_path("run"))
        self.assertIn(
            "read the skill's own files", self._why({"some_mcp_arg": f"{own}/x.md"})
        )

    def test_a_path_nested_inside_a_structured_argument_is_still_read(self) -> None:
        own = str(config.active().skill_path("run"))
        self.assertIn(
            "read the skill's own files",
            self._why({"edits": [{"file": f"{own}/SKILL.md"}]}),
        )

    def test_a_skill_with_no_directory_does_not_take_the_command_down(self) -> None:
        # `config.skill_path` raises `SystemExit`, which `except Exception`
        # does not catch -- so rebuilding somebody else's logs killed the
        # process rather than reporting what it could.
        why = self._why({"file_path": "/tmp/x"}, skill="not-a-skill")
        self.assertIsNotNone(why)

    def test_a_skill_with_no_directory_is_an_unknown_room_not_a_clean_one(self) -> None:
        # It used to answer `None` here, which reads as "the baseline was
        # clean" -- a verdict reached by not looking. The mark it dropped is
        # the only one an absolute path can hit, so every tool call that
        # reached the skill by its real path came back clean on any machine
        # without the skill checked out.
        why = self._why({"file_path": "/tmp/x"}, skill="not-a-skill")
        self.assertEqual(why, engine_behavioral.UNKNOWN_ROOM)


class TestAWalkThatDidNotFinishCannotVouchForTheRoom(unittest.TestCase):
    """An interrupted walk inspected only the calls it got to.

    `_inspect_room` computes `unknown` once, before the walk, from whether
    there were marks to check against. That answers "could the read half of
    the check run at all", not "did the check actually run", and the `except`
    branch used to return the same expression a completed walk returns. So a
    walk that died on its second call reported the room clean, as fact, with
    the contamination sitting on the third call unread.

    `_activation_event` reaches `call.function` with no `getattr` guard,
    unlike every other accessor on this path, so an unexpected call shape is
    the realistic way in -- and the offline reader this round scoped out,
    which will read logs this code did not write, is exactly where an
    unexpected shape would come from.
    """

    def setUp(self) -> None:
        self.repo = Repo(self)
        self.repo.skill("run", dataset=tier0_dataset("run"))
        self.repo.activate()

    def test_a_walk_cut_short_is_an_unknown_room_not_a_clean_one(self) -> None:
        from skillscope.engine import routing as routing_engine

        class _Unwalkable:
            id = "toolu_2"
            arguments: dict = {}

            @property
            def function(self):
                raise AttributeError("a shape this code did not write")

        innocuous = _FakeCall("toolu_1", function="Read")
        innocuous.arguments = {"file_path": "/tmp/notes.md"}
        # Never reached, and the whole point: the evidence the walk would
        # have found had it got there.
        unread = _FakeCall("toolu_3", function="Read")
        own = config.active().skill_path("run") / "SKILL.md"
        unread.arguments = {"file_path": str(own)}

        sample = _FakeSample(
            messages=[_FakeMessage("m", [innocuous, _Unwalkable(), unread])],
            events=[],
        )
        _fired, why = engine_behavioral._inspect_room(routing_engine, sample, "run")
        self.assertEqual(why, engine_behavioral.UNKNOWN_ROOM)


class TestABaselineThatNeverFinishedIsNotABaselineThatWasFast(unittest.TestCase):
    """The per-case column, and the one way it can invert its own finding.

    A side whose attempts all errored has no time to report. Writing that as
    `0s` beside a graded half's `2m23s` says the baseline was instant, which
    is the exact opposite of the case this command was built for: a baseline
    that ran for half an hour and never concluded.
    """

    @staticmethod
    def _timed(case_id, passed, seconds, *, attempt=1, error=None):
        out = _outcome(case_id, passed, attempt=attempt, error=error)
        out.elapsed_s = seconds
        return out

    def test_a_side_is_the_sum_of_the_attempts_that_answered(self) -> None:
        # Summed, so the column reconciles with the per-half total above it.
        case = staleness.pair(
            [self._timed("c", True, 10.0, attempt=1),
             self._timed("c", False, 5.0, attempt=2)],
            [self._timed("c", False, 2.0)],
        )[0]
        self.assertEqual(case.seconds_with, 15.0)

    def test_an_attempt_that_errored_contributes_no_time(self) -> None:
        case = staleness.pair(
            [self._timed("c", True, 10.0, attempt=1),
             self._timed("c", False, 99.0, attempt=2, error="API Error: 504")],
            [self._timed("c", False, 2.0)],
        )[0]
        self.assertEqual(case.seconds_with, 10.0)

    def test_a_side_with_no_time_at_all_is_none_not_zero(self) -> None:
        case = staleness.pair(
            [self._timed("c", True, 10.0)],
            [self._timed("c", False, 0.0, error="API Error: 504")],
        )[0]
        self.assertIsNone(
            case.seconds_without,
            "zero seconds and no measurement are different findings here",
        )

    def test_a_side_that_never_finished_says_so_in_the_report(self) -> None:
        comparisons = staleness.pair(
            [self._timed("c", True, 143.2)],
            [self._timed("c", False, 0.0, error="deadline stopped the run")],
        )
        report = staleness.render_markdown(staleness.summarize(comparisons, {}))
        self.assertIn("did not finish", report)
        self.assertNotIn("0s", report)

    def test_a_case_missing_from_a_side_is_not_run_rather_than_instant(self) -> None:
        comparisons = staleness.pair([self._timed("c", True, 10.0)], [])
        report = staleness.render_markdown(staleness.summarize(comparisons, {}))
        self.assertIn("not run", report)

    def test_the_times_reach_the_case_table(self) -> None:
        comparisons = staleness.pair(
            [self._timed("c", True, 143.2)], [self._timed("c", True, 1680.4)]
        )
        report = staleness.render_markdown(staleness.summarize(comparisons, {}))
        self.assertIn("2m23s", report)
        self.assertIn("28m00s", report)


class TestTheTwoHalvesAreBilledSeparately(unittest.TestCase):
    """One global accumulator, two halves, and a trap in how it is read.

    `usage.snapshot()` returns `_current` itself rather than a copy, so the
    obvious way to measure a half -- hold a snapshot, subtract it afterwards
    -- subtracts the totals from themselves and reports both halves as having
    spent nothing. That failure produces plausible zeros rather than an error,
    which is the kind nobody catches by reading a report.

    So the scope swaps the global instead, and these pin both halves of that:
    each leg sees only its own, and the command total afterwards is still the
    sum, which is what keeps every other report's meta unchanged.
    """

    def setUp(self) -> None:
        usage.reset()
        self.addCleanup(usage.reset)

    def test_each_half_holds_only_its_own_spend(self) -> None:
        with usage.leg("graded") as graded:
            usage.record(input_tokens=10, output_tokens=1, calls=1)
        with usage.leg("baseline") as baseline:
            usage.record(input_tokens=100, output_tokens=20, calls=7)
        self.assertEqual((graded.usage.input_tokens, graded.usage.calls), (10, 1))
        self.assertEqual((baseline.usage.input_tokens, baseline.usage.calls), (100, 7))

    def test_the_command_total_is_still_the_sum(self) -> None:
        # The no-regression property. `behavioral` and `routing` splice
        # `usage.snapshot()` into their own meta and must not notice this.
        with usage.leg("graded"):
            usage.record(input_tokens=10, calls=1)
        with usage.leg("baseline"):
            usage.record(input_tokens=100, calls=7)
        self.assertEqual(usage.snapshot().input_tokens, 110)
        self.assertEqual(usage.snapshot().calls, 8)

    def test_a_snapshot_taken_inside_a_leg_is_that_leg(self) -> None:
        # The trap, made explicit. A caller holding this reference and
        # subtracting it later gets zero, which is why the scope swaps.
        with usage.leg("graded") as graded:
            usage.record(input_tokens=10, calls=1)
            self.assertIs(usage.snapshot(), graded.usage)

    def test_an_unknown_cost_does_not_fold_back_as_zero(self) -> None:
        with usage.leg("graded"):
            usage.record(input_tokens=10, calls=1)
        self.assertIsNone(usage.snapshot().cost_usd)

    def test_a_half_that_raised_still_hands_the_global_back(self) -> None:
        # The `finally`, which nothing pinned: every other test here reads
        # the leg's own accumulator, which is correct whether or not the
        # global was restored. Without it a raising half leaves `_current`
        # pointing at that half for the rest of the process, so the second
        # half's spend lands in the first half's figures and the command
        # total silently stops being the sum.
        # Asserted by identity, not by a total. Both ways the number comes
        # out the same: the fold-back adds exactly what the leaked
        # accumulator already holds, so `snapshot().input_tokens` is 15
        # whether the global was restored or left pointing at the half. What
        # differs is *which object* it is.
        held = []
        with self.assertRaises(RuntimeError):
            with usage.leg("graded") as graded:
                held.append(graded)
                usage.record(input_tokens=10, calls=1)
                raise RuntimeError("the engine fell over")
        self.assertIsNot(usage.snapshot(), held[0].usage,
                         "the global was left pointing at the half that raised")
        usage.record(input_tokens=5, calls=1)
        self.assertEqual(usage.snapshot().input_tokens, 15)

    def test_the_wall_clock_and_the_rest_fold_back_too(self) -> None:
        # `wall_time_s` is set in the same `finally`, and the report's floor
        # marker and spend table both read it.
        with usage.leg("graded") as graded:
            usage.record(input_tokens=10, output_tokens=3, calls=1)
        self.assertGreaterEqual(graded.wall_time_s, 0.0)
        self.assertEqual(graded.usage.output_tokens, 3)
        self.assertEqual(usage.snapshot().output_tokens, 3)

    def test_an_engine_recording_from_a_log_lands_in_the_enclosing_half(self) -> None:
        # How the real thing records: `stats.record_log` is called deep inside
        # the engine, never at the leg boundary, and reaches the global by
        # name at call time. That is what the swap relies on.
        log = types.SimpleNamespace(
            stats=types.SimpleNamespace(
                model_usage={"m": types.SimpleNamespace(
                    input_tokens=42, output_tokens=5, total_cost=None
                )}
            ),
            samples=[],
        )
        with usage.leg("baseline") as baseline:
            engine_stats.record_log(log)
        self.assertEqual(baseline.usage.input_tokens, 42)

    def test_a_half_that_raises_still_folds_back(self) -> None:
        # The deadline stops the baseline by unwinding through here. A scope
        # that only folded back on success would lose the stopped half's
        # spend -- the half most worth knowing the cost of.
        with contextlib.suppress(RuntimeError):
            with usage.leg("baseline"):
                usage.record(input_tokens=100, calls=7)
                raise RuntimeError("stopped")
        self.assertEqual(usage.snapshot().input_tokens, 100)


class TestTheReportSaysWhatEachHalfCost(unittest.TestCase):
    """The signal the first version of this command measured and threw away.

    A graded half finished in 2m23s while the baseline was still going half
    an hour later, and the report said nothing about it: both halves' cases
    passed, so every verdict read `no_signal`. The verdicts cannot express
    this, which is why it is said above them.
    """

    @staticmethod
    def _summary(*, finished=True, baseline_s=1680.4, cost=None, meta=None):
        halves = [
            {"label": "graded", "wall_time_s": 143.2, "finished": True,
             "model_calls": 37, "total_tokens": 184220},
            {"label": "baseline", "wall_time_s": baseline_s,
             "finished": finished, "model_calls": 214, "total_tokens": 1044901},
        ]
        if cost is not None:
            for half, value in zip(halves, cost):
                half["cost_usd"] = value
        return staleness.summarize(
            staleness.pair([_outcome("a", True)], [_outcome("a", True)]),
            {"legs": halves, **(meta or {})},
        )

    def _report(self, **kw) -> str:
        return staleness.render_markdown(self._summary(**kw))

    def test_a_baseline_that_was_stopped_is_not_a_baseline_that_was_quick(self) -> None:
        report = self._report(finished=False)
        self.assertIn("The baseline never finished", report)
        self.assertIn("28m00s+", report)
        self.assertIn("is a floor", report)

    def test_a_baseline_that_finished_is_compared_as_a_ratio(self) -> None:
        report = self._report()
        self.assertIn("11.7x the graded half", report)
        self.assertNotIn("never finished", report)

    def test_a_skill_that_costs_time_is_said_so_rather_than_hidden(self) -> None:
        # A ratio under one is a finding about the skill, not a number to
        # suppress because it is unflattering.
        report = self._report(baseline_s=30.0)
        self.assertIn("The graded half was the slower of the two", report)

    def test_the_spend_is_above_the_verdicts(self) -> None:
        report = self._report()
        self.assertLess(report.index("What each half cost"), report.index("| Verdict |"))

    def test_an_unknown_cost_reads_as_unknown_and_says_why(self) -> None:
        report = self._report()
        self.assertIn("| n/a |", report)
        self.assertIn("missing cost is a missing number, not a zero", report)

    def test_a_known_cost_is_printed_without_the_caveat(self) -> None:
        report = self._report(cost=(0.14, 1.80))
        self.assertIn("0.14", report)
        self.assertNotIn("missing cost is a missing number", report)

    def test_running_cases_at_once_is_disclosed_against_the_clock(self) -> None:
        # Wall time stops meaning agent time the moment cases overlap, and
        # this table is read as though it did.
        self.assertIn(
            "ran at once on each half", self._report(meta={"concurrency": 4})
        )
        self.assertNotIn("ran at once on each half", self._report())

    def test_a_summary_with_no_halves_still_renders(self) -> None:
        # `summarize` is called by tests and by anything holding only
        # comparisons; the spend section is additive and must not be assumed.
        report = staleness.render_markdown(
            staleness.summarize(staleness.pair([_outcome("a", True)], [_outcome("a", False)]), {})
        )
        self.assertNotIn("What each half cost", report)


class TestBothHalvesRunAndOnlyTheInstallFlagDiffers(unittest.TestCase):
    """The command's whole measurement is that the two runs differ in one way.

    Called rather than read. Every earlier assertion about `cmd_staleness` was
    a substring check against its source, and `cli._run_behavioral` was never
    invoked by a test at all.
    """

    def test_the_cases_are_run_twice(self) -> None:
        with _staleness_harness(self) as harness:
            self.assertEqual(harness.run(), 0)
        self.assertEqual(len(harness.calls), 2)

    def test_the_two_halves_disagree_about_installing(self) -> None:
        # The regression this exists for: two calls with the same `install`
        # compare a run against itself and report `no_signal` for everything.
        with _staleness_harness(self) as harness:
            harness.run()
        self.assertEqual([c["install"] for c in harness.calls], [True, False])

    def test_both_halves_grade_the_same_cases(self) -> None:
        with _staleness_harness(self) as harness:
            harness.run()
        self.assertEqual(harness.calls[0]["cases"], harness.calls[1]["cases"])
        self.assertTrue(harness.calls[0]["cases"])

    def test_the_half_with_the_skill_is_the_one_credited(self) -> None:
        # The orientation of the whole command. The harness's graded half
        # passes and its baseline fails, so every case must be `earns_it`;
        # swapping `pair`'s arguments turns all of them into `harmful`, and
        # nothing caught that because both halves used to return no outcomes
        # at all.
        with _staleness_harness(self) as harness:
            harness.run()
        totals = harness.reports[0]["totals"]
        self.assertTrue(totals["earns_it"], "the graded half passed and was not credited")
        self.assertFalse(totals["harmful"])
        for case in harness.reports[0]["cases"]:
            self.assertEqual(case["verdict"], "earns_it")

    def test_the_time_each_half_spent_is_not_swapped_either(self) -> None:
        # The same orientation, on the column where a swap reads as the
        # finding this command exists to report: the baseline is the slow
        # half, so `seconds_without` must be the larger number.
        with _staleness_harness(self) as harness:
            harness.run()
        case = harness.reports[0]["cases"][0]
        self.assertGreater(case["seconds_without"], case["seconds_with"])

    def test_the_baseline_half_is_given_a_config_dir_of_its_own(self) -> None:
        # The dir the comment calls what the whole command rests on: without
        # it the runner's own `~/.claude/skills` are registered beside the
        # staged ones and the baseline is this machine's skills minus the one
        # under test. The harness recorded it and nothing read it, so handing
        # both halves the same dir -- or `None` -- was green.
        # The isolation check reads the environment, which another test in
        # the suite may have cleared, so it is answered here rather than left
        # to whatever ran before this. Its own refusal is covered by
        # `test_the_command_refuses_an_unisolatable_host_run`.
        with _staleness_harness(self) as harness:
            with mock.patch.object(cli.routing, "can_isolate_config", lambda: True):
                harness.run(engine="claude-code-no-sandbox")
        graded, baseline = harness.calls
        self.assertIsNotNone(baseline["config_dir"], "the baseline shares the host's")
        self.assertNotEqual(
            graded["config_dir"], baseline["config_dir"],
            "one dir between the halves is one room between them",
        )

    def test_the_two_halves_are_billed_apart_in_the_report(self) -> None:
        # End to end, through the real `cmd_staleness`. The stub spends a
        # different amount per half, so a scope that captured both halves
        # together -- or captured neither -- shows up here as the two rows
        # agreeing.
        with _staleness_harness(self) as harness:
            harness.run()
        legs = harness.reports[0]["meta"]["legs"]
        self.assertEqual([half["label"] for half in legs], ["graded", "baseline"])
        self.assertEqual(legs[0]["input_tokens"], 10)
        self.assertEqual(legs[1]["input_tokens"], 100)

    def test_the_command_total_still_covers_both_halves(self) -> None:
        with _staleness_harness(self) as harness:
            harness.run()
        meta = harness.reports[0]["meta"]
        self.assertEqual(meta["input_tokens"], 110)
        self.assertEqual(
            meta["input_tokens"],
            sum(half["input_tokens"] for half in meta["legs"]),
            "the totals are the sum of the halves, or one of them is wrong",
        )

    def test_a_half_the_bound_stopped_is_marked_unfinished(self) -> None:
        # `finished` is what the report's floor marker rests on. The graceful
        # stage fires before the wall, so `interrupted` is the condition that
        # catches a baseline inspect cancelled.
        with _staleness_harness(self) as harness:
            bound = deadline.Deadline(seconds=600)
            bound.interrupted = True
            with mock.patch.object(deadline, "active", lambda: bound):
                harness.run()
        legs = harness.reports[0]["meta"]["legs"]
        self.assertFalse(legs[0]["finished"])
        self.assertFalse(legs[1]["finished"])

    def test_a_baseline_that_never_started_is_not_called_the_slow_one(self) -> None:
        # The state above, read. The two halves share one bound, so a graded
        # half that spends all of it leaves the baseline none: every baseline
        # case returns failed without an agent starting. `_spend_lead` read
        # only the baseline's flag, so the headline said it "was still going
        # 0s in" -- a half that never ran, reported as the slow exploring one
        # this whole command exists to find. Asserting the flags alone left
        # that green, which is why this asserts the sentence.
        with _staleness_harness(self) as harness:
            bound = deadline.Deadline(seconds=600)
            bound.interrupted = True
            with mock.patch.object(deadline, "active", lambda: bound):
                harness.run()
        report = staleness.render_markdown(harness.reports[0])
        self.assertIn("before the baseline could start", report)
        self.assertNotIn("The baseline never finished", report)
        self.assertNotIn("was still going 0s in", report)

    def test_a_baseline_the_bound_stopped_partway_is_still_a_floor(self) -> None:
        # The control, and the sentence that must survive: the graded half
        # finished, the baseline was stopped mid-run. That is the half-hour
        # baseline the command was written for, and it is still said as one.
        with _staleness_harness(self) as harness:
            harness.run()
        summary = harness.reports[0]
        graded, baseline = summary["meta"]["legs"]
        graded.update(finished=True, wall_time_s=143.0)
        baseline.update(finished=False, wall_time_s=1800.0)
        report = staleness.render_markdown(summary)
        self.assertIn("The baseline never finished", report)
        self.assertNotIn("before the baseline could start", report)

    def test_an_unhurried_run_marks_both_halves_finished(self) -> None:
        with _staleness_harness(self) as harness:
            harness.run()
        self.assertTrue(all(half["finished"] for half in harness.reports[0]["meta"]["legs"]))

    def test_the_caps_that_bound_a_run_are_recorded_in_its_report(self) -> None:
        # The report's own caveat about a partial run is driven off these
        # keys, so dropping them silently turns a capped run into one that
        # reads as whole. Recorded only when they bound: a `0` would read as
        # a cap of nothing rather than as no cap.
        with _staleness_harness(self) as harness:
            harness.run(extra=["--max-cases", "2", "--concurrency", "4"])
        meta = harness.reports[0]["meta"]
        self.assertEqual(meta["max_cases"], 2)
        self.assertEqual(meta["concurrency"], 4)

        with _staleness_harness(self) as plain:
            plain.run()
        self.assertNotIn("max_cases", plain.reports[0]["meta"])
        self.assertNotIn("concurrency", plain.reports[0]["meta"])

    def test_the_report_names_the_harness_like_every_other_one(self) -> None:
        # `cmd_staleness` hand-wrote its meta, so a staleness report was the
        # one graded report with no `harness` or `harness_version` in it, and
        # with the engine spelled without `_engine_label`'s normalisation.
        # A reader holding this beside a routing or behavioral report found
        # two keys missing and a third in a different alphabet.
        with _staleness_harness(self) as harness:
            harness.run()
        meta = harness.reports[0]["meta"]
        self.assertEqual(meta["harness"], cli.harnesses.DEFAULT)
        self.assertIn("harness_version", meta)
        self.assertEqual(meta["engine"], "claude-code")

    def test_a_dataset_with_nothing_to_grade_runs_neither_half(self) -> None:
        with _staleness_harness(self, dataset=tier0_dataset("alpha")) as harness:
            self.assertEqual(harness.run(), 0)
        self.assertEqual(harness.calls, [])


class TestAStalenessRunHonoursHooksTheSameWayBehavioralDoes(unittest.TestCase):
    """It drives the same `build_task`, so it cannot skip what that refuses to.

    `_require_hook_support` guarded on `command != "behavioral"`, and
    `_prepare_graded_run` passes `args.command` -- so under `staleness` the
    guard returned before it checked anything. A skill whose `evals/hooks.py`
    defines `check` or `setup_session` had them silently skipped, on both
    halves, which is the exact "dangerous half" the function exists to
    prevent: the case is graded as though the hook ran.
    """

    def setUp(self) -> None:
        self.repo = Repo(self)
        self.repo.skill(
            "alpha",
            dataset=tier0_dataset("alpha"),
            hooks="def check(run):\n    return True\n",
        )
        self.repo.activate()

    def _refused(self, command):
        try:
            cli._require_hook_support("claude-code", ["alpha"], command)
        except SystemExit as caught:
            return str(caught)
        return None

    def test_a_staleness_run_is_refused_the_same_as_a_behavioral_one(self) -> None:
        refusal = self._refused("staleness")
        self.assertIsNotNone(refusal)
        self.assertIn("check", refusal)

    def test_the_behavioral_refusal_is_unchanged(self) -> None:
        self.assertIsNotNone(self._refused("behavioral"))

    def test_routing_is_still_exempt(self) -> None:
        # It installs the skills, asks which one fired, and executes nothing.
        self.assertIsNone(self._refused("routing"))


class TestTheSecondPassGetsABudgetOfItsOwn(unittest.TestCase):
    """Two passes under one bound, and the baseline is the slower half.

    Measured on a two-case skill: the graded pass finished both cases in
    2m23s, and the baseline had not finished the second after 30 minutes. An
    agent holding the skill goes straight to the work; an agent without it
    explores. On the default 900s the baseline got ~637s of a documented
    1800s+ need, which makes truncation the expected outcome on the command's
    own canonical example rather than a risk.
    """

    def _timeout(self, argv):
        return cli.build_parser().parse_args(argv).timeout

    def test_staleness_defaults_to_twice_the_shared_bound(self) -> None:
        self.assertEqual(
            self._timeout(["staleness"]), 2 * deadline.DEFAULT_TIMEOUT_S
        )

    def test_the_single_pass_commands_are_unchanged(self) -> None:
        self.assertEqual(
            self._timeout(["behavioral"]), deadline.DEFAULT_TIMEOUT_S
        )
        self.assertEqual(self._timeout(["routing"]), deadline.DEFAULT_TIMEOUT_S)

    def test_an_explicit_timeout_still_wins(self) -> None:
        self.assertEqual(self._timeout(["staleness", "--timeout", "60"]), 60.0)

    def test_the_help_text_names_the_default_actually_in_force(self) -> None:
        # The help was a static string built in the shared helper, so the
        # `set_defaults` override changed the value and left `--help` saying
        # 900 -- three lines under a description announcing that staleness
        # defaults to twice the usual. One screen contradicting itself.
        import contextlib
        import io

        def help_for(command):
            buffer = io.StringIO()
            with contextlib.redirect_stdout(buffer):
                with self.assertRaises(SystemExit):
                    cli.build_parser().parse_args([command, "--help"])
            return " ".join(buffer.getvalue().split())

        self.assertIn("Default: 1800 (30 minutes)", help_for("staleness"))
        self.assertIn("Default: 900 (15 minutes)", help_for("behavioral"))

    def test_the_help_text_lists_staleness_as_a_command_sharing_the_bound(self) -> None:
        import contextlib
        import io

        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            with self.assertRaises(SystemExit):
                cli.build_parser().parse_args(["staleness", "--help"])
        self.assertIn("behavioral and staleness", " ".join(buffer.getvalue().split()))


class TestTheCliHandsTheFactoryItsFlags(unittest.TestCase):
    """`--model` and `--effort` reach the default engine's agent factory.

    The end-to-end tests above build the factory themselves, so they cannot
    see the CLI dropping a flag on the way -- the class of bug that once ran a
    whole comparison at the wrong reasoning effort.
    """

    def test_the_flags_are_passed_through(self) -> None:
        repo = Repo(self)
        repo.skill("alpha", dataset=tier0_dataset(
            "alpha", evaluations=[{"id": "a1", TRIGGER_KEY: True, "prompt": "p",
                                   "logs_contain": ["x"]}]))
        repo.activate()
        args = cli.build_parser().parse_args(
            ["behavioral", "--engine", "claude-code-no-sandbox",
             "--model", "opus", "--effort", "low"])
        handed = []
        with mock.patch.object(cli, "_prepare_graded_run", lambda a: ["alpha"]), \
                mock.patch.object(engine_no_sandbox, "require_local"), \
                mock.patch.object(engine_no_sandbox, "behavioral_solver_factory",
                                  lambda model, effort, harness=None, **_: handed.append(
                                      (model, effort, harness and harness.name))), \
                mock.patch.object(engine_behavioral, "run", lambda *a, **k: []), \
                mock.patch.object(cli, "_write_report"), \
                contextlib.redirect_stdout(io.StringIO()):
            cli.cmd_behavioral(args)
        # The harness the CLI resolved, not whichever the factory defaults to.
        self.assertEqual(handed, [("opus", "low", "claude-code")])


# A prerequisite the tests can provide on any platform: `check` passes when
# PREREQ_TOOL names a file that exists, and `install` creates one in the cache
# and logs that it ran, so a test can count installs.
_PY = sys.executable
_CHECK_TOOL = (
    "import os, sys; p = os.environ.get('PREREQ_TOOL'); "
    "sys.exit(0 if p and os.path.exists(p) else 1)"
)
_INSTALL_TOOL = (
    "import os, pathlib; "
    "pathlib.Path(os.environ['SKILL_CACHE_DIR'], 'tool.txt').write_text('x'); "
    "open(os.environ['SS_TEST_INSTALL_LOG'], 'a').write('installed\\n')"
)


def _alive(pid: int) -> bool:
    """Whether a process is still running. Windows has no signal 0."""
    if os.name == "nt":
        out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}"],
                             capture_output=True, text=True).stdout
        return str(pid) in out
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    # A zombie still answers signal 0; reap-or-not, it is no longer running.
    try:
        return Path(f"/proc/{pid}/stat").read_text().split()[2] != "Z"
    except OSError:
        return True


def _machine(*prerequisites: dict) -> str:
    """A machine.yml declaring `prerequisites`. JSON is YAML, and quotes paths."""
    return json.dumps({"prerequisites": list(prerequisites)})


def _tool(**overrides) -> dict:
    declared = {
        "name": "tool",
        "check": [_PY, "-c", _CHECK_TOOL],
        "install": [_PY, "-c", _INSTALL_TOOL],
        "env": {"PREREQ_TOOL": "${SKILL_CACHE_DIR}/tool.txt"},
    }
    declared.update(overrides)
    return declared


def _fake_inspect_swe(claude_code):
    """`inspect_swe` with `claude_code` replaced, whether or not it is installed.

    The unit-test job installs skillscope without the `verify` extra, so a test
    that skipped when `inspect_swe` was missing never ran in CI.
    """
    fake = types.ModuleType("inspect_swe")
    fake.claude_code = claude_code
    return mock.patch.dict(sys.modules, {"inspect_swe": fake})


def _noop_solver():
    from inspect_ai.solver import solver

    @solver
    def noop():
        async def solve(state, generate):
            return state

        return solve

    return noop()


class TestAPrerequisiteDeclarationIsCheckedUpFront(unittest.TestCase):
    """A malformed declaration stops at the structural check, not at run time.

    At run time it would surface as every case of the skill failing on a runner
    already paid for; here it costs seconds and names the field.
    """

    def setUp(self) -> None:
        self.repo = Repo(self)
        self.repo.activate()

    def errors_for(self, machine: str) -> list[str]:
        self.repo.skill("demo", dataset=tier0_dataset("demo"), machine=machine)
        return datasets.structural_errors(["demo"])

    def test_a_well_formed_declaration_passes(self) -> None:
        self.assertEqual(self.errors_for(_machine(_tool())), [])
        [found] = datasets.machine_prerequisites("demo")
        self.assertEqual(found.name, "tool")
        self.assertEqual(found.command("check", "windows"), [_PY, "-c", _CHECK_TOOL])

    def test_a_command_can_differ_per_platform(self) -> None:
        self.errors_for(_machine(_tool(install={"linux": ["sh", "a.sh"],
                                                "windows": ["pwsh", "a.ps1"]})))
        [found] = datasets.machine_prerequisites("demo")
        self.assertEqual(found.command("install", "linux"), ["sh", "a.sh"])
        self.assertEqual(found.command("install", "windows"), ["pwsh", "a.ps1"])
        self.assertIsNone(found.command("install", "macos"))

    def test_each_mistake_is_named(self) -> None:
        missing_install = _tool()
        del missing_install["install"]
        for machine, expected in [
            (_machine(_tool(extra=1)), "unknown key(s): extra"),
            (_machine(missing_install), "is missing install"),
            (_machine(_tool(env={"X": "${HOME}/x"})), "uses `$`"),
            (_machine(_tool(check={"solaris": ["true"]})), "unknown platform(s): solaris"),
            (_machine(_tool(check="true")), "must be a command"),
            (_machine(_tool(), _tool(name=" tool ")), "declared twice"),
            (json.dumps({"prerequisites": []}), "non-empty list"),
            (json.dumps({"prerequisites": None}), "non-empty list"),
            (json.dumps({"prerequisites": ["tool"]}), "must be a mapping"),
            (_machine(_tool(name="  ")), "non-empty string"),
            (_machine(_tool(name=3)), "non-empty string"),
            (_machine(_tool(env={"X": 1})), "map variable names to strings"),
            (_machine(_tool(env={"": "x"})), "map variable names to strings"),
            (_machine(_tool(env={"X": "$HOME/x"})), "`prerequisites[0].env.X` uses `$`"),
            (_machine(_tool(env={"X": "${SKILL_CACHE_DIR"})), "uses `$`"),
            (_machine(_tool(env={"ANTHROPIC_BASE_URL": "x"})), "is reserved for the agent's harness"),
            (_machine(_tool(env={"CLAUDE_CONFIG_DIR": "x"})), "is reserved for the agent's harness"),
            (_machine(_tool(env={"IS_SANDBOX": "0"})), "is reserved for the agent's harness"),
            (_machine(_tool(env={"COPILOT_HOME": "x"})), "is reserved for the agent's harness"),
            (_machine(_tool(env={"PATH": "${SKILL_CACHE_DIR}/bin"})), "replaces PATH"),
            # Windows environment names are case-insensitive, so `Path` is
            # `PATH` and `anthropic_api_key` is `ANTHROPIC_API_KEY`.
            (_machine(_tool(env={"Path": "/usr/bin"})), "replaces PATH"),
            (_machine(_tool(env={"anthropic_api_key": "x"})), "is reserved for the agent's harness"),
            (_machine(_tool(env={"A=B": "x"})), "cannot be set in a process environment"),
            (_machine(_tool(env={"1A": "x"})), "cannot be set in a process environment"),
            (_machine(_tool(env={"A": "x\u0000y"})), "cannot be set in a process environment"),
            # `$` matches before a trailing newline; the name is still illegal.
            (_machine(_tool(env={"FOO\n": "x"})), "cannot be set in a process environment"),
            (_machine(_tool(install=["cmd", ""])), "must be a non-empty list of strings"),
            # A program name of only whitespace; later items keep theirs.
            (_machine(_tool(install=["  ", "x"])), "must be a non-empty list of strings"),
            # The two inputs, in any case: on Windows that is the same variable.
            (_machine(_tool(env={"SKILL_CACHE_DIR": "x"})), "names an input"),
            (_machine(_tool(env={"skill_source_dir": "x"})), "names an input"),
            # Which value the agent got would depend on what the machine had.
            (_machine(_tool(env={"X": "a"}), _tool(name="b", env={"x": "b"})),
             "`prerequisites[1].env.x` is also set by prerequisite `tool`"),
            (_machine(_tool(env={"X": "a", "x": "b"})), "sets 'x' twice, in different case"),
            (_machine(_tool(env={"x": "a"}), _tool(name="b", env={"x": "b"})),
             "`prerequisites[1].env.x` is also set by prerequisite `tool`"),
            # Not ASCII, so never folded into a false duplicate of `SS`.
            (_machine(_tool(env={"SS": "a", "\u00df": "b"})),
             "cannot be set in a process environment"),
            # Two unknown keys of different types: sorting them must not crash.
            ("os: [Linux]\nprerequisites:\n  - {name: t, check: [a], install: [b], 1: x, z: y}\n",
             "unknown key(s): 1, z"),
            (_machine(_tool(check={"windows": ["a"]})), "no check command for Linux"),
            (_machine(_tool(), _tool(name="b", install={"linux": ["sh", 1]})),
             "`prerequisites[1].install.linux` must be a non-empty list"),
            (_machine(_tool(env=["X"])), "`prerequisites[0].env` must map"),
            ("prerequisites:\n  - {name: t, check: [a], install: [b], env: {1: x}}\n",
             "`prerequisites[0].env` must map"),
            (_machine(_tool(check={})), "`prerequisites[0].check` must be a command"),
            (json.dumps({"prerequisites": "abc"}), "non-empty list"),
        ]:
            with self.subTest(expected=expected):
                errors = self.errors_for(machine)
                self.assertTrue(any(expected in e for e in errors), errors)

    def test_a_token_a_skills_own_tools_need_is_not_reserved(self) -> None:
        # Copilot reads it too; the docs say what setting it does.
        self.assertEqual(self.errors_for(_machine(_tool(env={"GH_TOKEN": "x"}))), [])

    def test_an_argv_is_kept_as_written(self) -> None:
        # An inline script's newline and an argument's leading spaces are part
        # of the command; trimming them changes what runs.
        self.errors_for(_machine(_tool(install=["sh", "-c", "echo a\n", "  x"])))
        [found] = datasets.machine_prerequisites("demo")
        self.assertEqual(found.command("install", "linux"), ["sh", "-c", "echo a\n", "  x"])

    def test_yaml_that_does_not_parse_is_named_not_raised(self) -> None:
        errors = self.errors_for("prerequisites: [unclosed\n")
        self.assertTrue(any("is not valid YAML" in e for e in errors), errors)

    def test_a_per_platform_command_is_still_an_argv(self) -> None:
        for bad in ("sh install.sh", []):
            with self.subTest(command=bad):
                errors = self.errors_for(_machine(_tool(install={"linux": bad})))
                self.assertTrue(
                    any("must be a non-empty list of strings" in e for e in errors), errors)

    def test_an_unrecognised_os_label_is_not_a_silent_skip(self) -> None:
        # `Liunx` used to be skipped like a custom runner label, so the
        # command-for-every-platform check never saw it.
        linux_only = _tool(check={"linux": ["c"]}, install={"linux": ["i"]})
        machine = json.dumps({"os": ["Linux", "Liunx"], "prerequisites": [linux_only]})
        errors = self.errors_for(machine)
        self.assertTrue(any("Liunx" in e for e in errors), errors)

    def test_an_os_label_without_prerequisites_stays_a_runner_label(self) -> None:
        # No command to check, so a label the workflow invented is its business.
        self.assertEqual(self.errors_for(json.dumps({"os": ["Plan9"]})), [])

    def test_a_prerequisite_may_not_override_the_inputs(self) -> None:
        for name in datasets.PREREQUISITE_INPUTS:
            with self.subTest(name=name):
                errors = self.errors_for(_machine(_tool(env={name: "/elsewhere"})))
                self.assertTrue(any("skillscope sets for the steps itself" in e for e in errors), errors)

    def test_mixed_type_top_level_keys_are_named_not_crashed_on(self) -> None:
        errors = self.errors_for("os: [Linux]\n1: x\nz: y\n")
        self.assertTrue(any("unknown key(s): 1, z" in e for e in errors), errors)

    def test_a_missing_install_for_a_platform_is_a_gap_too(self) -> None:
        machine = json.dumps({"os": ["Linux", "Windows"], "prerequisites": [
            _tool(install={"linux": ["sh", "i.sh"]})]})
        errors = self.errors_for(machine)
        self.assertTrue(any("no install command for Windows" in e for e in errors), errors)

    def test_a_name_is_reported_as_written_without_padding(self) -> None:
        self.errors_for(_machine(_tool(name="  tool  ")))
        [found] = datasets.machine_prerequisites("demo")
        self.assertEqual(found.name, "tool")

    def test_macos_commands_are_accepted(self) -> None:
        self.errors_for(_machine(_tool(install={"macos": ["sh", "m.sh"]})))
        [found] = datasets.machine_prerequisites("demo")
        self.assertEqual(found.command("install", "macos"), ["sh", "m.sh"])

    def test_os_narrows_which_platforms_need_a_command(self) -> None:
        # `os` narrows what is required: a Windows-only command is a gap only
        # for a skill that also runs on Linux.
        windows_only = _tool(check={"windows": ["a"]}, install={"windows": ["b"]})
        machine = json.dumps({"os": ["Windows"], "prerequisites": [windows_only]})
        self.assertEqual(self.errors_for(machine), [])


class TestProvidingAPrerequisite(unittest.TestCase):
    """The one rule both engines apply, driven with a recording runner."""

    def run_provide(self, declared, present=False, install_ok=True, recheck_ok=True):
        calls = []

        async def run(argv, env):
            step = argv[0]
            calls.append((step, dict(env)))
            if step == "check":
                first = sum(1 for s, _ in calls if s == "check") == 1
                if first:
                    return (0 if present else 1), ""
                return (0 if recheck_ok else 1), "still missing"
            return (0, "built") if install_ok else (2, "compiler exploded")

        provision = asyncio.run(
            engine_prerequisites.provide(
                declared, {"SKILL_CACHE_DIR": "/cache"}, "linux", run
            )
        )
        return provision, calls

    def declared(self, **env):
        return [datasets.Prerequisite(
            name="tool", check={"*": ["check"]}, install={"*": ["install"]},
            env=env or {"TOOL": "${SKILL_CACHE_DIR}/tool"},
        )]

    def test_present_means_nothing_installed_and_no_env(self) -> None:
        provision, calls = self.run_provide(self.declared(), present=True)
        self.assertEqual(provision.env, {})
        self.assertEqual(provision.satisfied, ("tool",))
        self.assertEqual(provision.installed, ())
        self.assertEqual([s for s, _ in calls], ["check"])

    def test_missing_means_install_then_check_again_with_the_env(self) -> None:
        provision, calls = self.run_provide(self.declared())
        self.assertEqual([s for s, _ in calls], ["check", "install", "check"])
        self.assertEqual(provision.env, {"TOOL": "/cache/tool"})
        self.assertEqual(provision.installed, ("tool",))
        self.assertEqual(provision.satisfied, ())
        # The re-check sees the declared env; the steps before it do not.
        self.assertNotIn("TOOL", calls[1][1])
        self.assertEqual(calls[2][1]["TOOL"], "/cache/tool")
        self.assertEqual(calls[2][1]["SKILL_CACHE_DIR"], "/cache")

    def test_a_failed_install_says_why(self) -> None:
        with self.assertRaises(engine_prerequisites.PrerequisiteError) as raised:
            self.run_provide(self.declared(), install_ok=False)
        self.assertIn("install exited 2", str(raised.exception))
        self.assertIn("compiler exploded", str(raised.exception))

    def test_an_install_that_did_not_take_is_a_failure(self) -> None:
        with self.assertRaises(engine_prerequisites.PrerequisiteError) as raised:
            self.run_provide(self.declared(), recheck_ok=False)
        self.assertIn("still not present after install", str(raised.exception))

    def test_an_input_this_engine_cannot_supply_is_named_before_installing(self) -> None:
        steps = []

        async def run(argv, env):
            steps.append(argv[0])
            return 1, ""

        with self.assertRaises(engine_prerequisites.PrerequisiteError) as raised:
            asyncio.run(engine_prerequisites.provide(
                self.declared(SRC="${SKILL_SOURCE_DIR}/x"),
                {"SKILL_CACHE_DIR": "/cache"}, "linux", run,
                {"SKILL_SOURCE_DIR": "no tree here"},
            ))
        self.assertIn("${SKILL_SOURCE_DIR}", str(raised.exception))
        self.assertIn("no tree here", str(raised.exception))
        self.assertEqual(steps, ["check"])  # no build was spent finding out

    def test_only_this_engines_prerequisite_error_is_excused_as_an_outage(self) -> None:
        def error(traceback):
            return types.SimpleNamespace(traceback=traceback)

        ours = "skillscope.engine.prerequisites.PrerequisiteError: install exited 1"
        inspects = "inspect_ai._util.error.PrerequisiteError: upstream 502 gateway"
        self.assertFalse(engine_behavioral._is_outage(error(ours), "upstream 502 gateway"))
        # inspect's class of the same name is not ours, so the heuristic applies.
        self.assertTrue(engine_behavioral._is_outage(error(inspects), "upstream 502 gateway"))

    def test_no_command_for_this_platform_is_named(self) -> None:
        # Reachable on a host whose platform `os` does not list, which the
        # structural check therefore did not look at.
        async def run(argv, env):
            return 1, ""

        declared = [datasets.Prerequisite("tool", {"windows": ["c"]}, {"windows": ["i"]})]
        with self.assertRaises(engine_prerequisites.PrerequisiteError) as raised:
            asyncio.run(engine_prerequisites.provide(declared, {}, "linux", run))
        self.assertIn("declares no command for linux", str(raised.exception))

    def test_a_long_failure_keeps_its_end(self) -> None:
        async def run(argv, env):
            return (1, "") if argv[0] == "check" else (1, "noise " * 2000 + "THE REAL ERROR")

        with self.assertRaises(engine_prerequisites.PrerequisiteError) as raised:
            asyncio.run(engine_prerequisites.provide(
                self.declared(), {"SKILL_CACHE_DIR": "/c"}, "linux", run))
        message = str(raised.exception)
        self.assertTrue(message.endswith("THE REAL ERROR"))
        self.assertLess(len(message), engine_prerequisites.OUTPUT_TAIL + 200)

    def test_an_argv_the_os_cannot_take_is_a_failed_step(self) -> None:
        run = engine_prerequisites._host_runner(Path(tempfile.gettempdir()))
        code, output = asyncio.run(run(["bad\0argv"], {}))
        self.assertEqual(code, 127)
        self.assertIn("could not start", output)

    def test_the_host_names_macs_the_way_declarations_do(self) -> None:
        with mock.patch.object(engine_prerequisites.platform, "system", lambda: "Darwin"):
            self.assertEqual(engine_prerequisites.host_platform(), "macos")
        with mock.patch.object(engine_prerequisites.platform, "system", lambda: "Windows"):
            self.assertEqual(engine_prerequisites.host_platform(), "windows")

    def test_a_later_prerequisite_builds_on_an_earlier_one(self) -> None:
        seen = []

        async def run(argv, env):
            seen.append((argv[0], dict(env)))
            return (1 if argv[0] == "first-check" and len(seen) == 1 else 0), ""

        declared = [
            datasets.Prerequisite("a", {"*": ["first-check"]}, {"*": ["first-install"]},
                                  {"A": "${SKILL_CACHE_DIR}/a"}),
            datasets.Prerequisite("b", {"*": ["second-check"]}, {"*": ["second-install"]}),
        ]
        asyncio.run(engine_prerequisites.provide(
            declared, {"SKILL_CACHE_DIR": "/cache"}, "linux", run
        ))
        second = next(env for step, env in seen if step == "second-check")
        self.assertEqual(second["A"], "/cache/a")

    def test_the_report_names_each_branch(self) -> None:
        # A check that passes and one that does not must be distinguishable.
        # The count of prerequisites is the same either way.
        present = datasets.Prerequisite(
            "system", {"*": ["present"]}, {"*": ["install-present"]}, {"S": "1"}
        )
        missing = datasets.Prerequisite(
            "built", {"*": ["missing"]}, {"*": ["install-missing"]},
            {"B": "${SKILL_CACHE_DIR}/b"},
        )

        async def run(argv, env):
            # The first `missing` check fails; install succeeds; the re-check
            # sees the env the install just applied.
            if argv[0] in ("present", "install-missing") or env.get("B"):
                return 0, ""
            return 1, ""

        provision = asyncio.run(engine_prerequisites.provide(
            [present, missing], {"SKILL_CACHE_DIR": "/cache"}, "linux", run
        ))
        self.assertEqual(provision.satisfied, ("system",))
        self.assertEqual(provision.installed, ("built",))
        self.assertEqual(provision.env, {"B": "/cache/b"})
        self.assertEqual(
            engine_prerequisites._provision_line("demo", provision),
            "[prerequisites] demo: system satisfied by the environment; built installed",
        )


class TestPrerequisitesOnTheDefaultEngine(unittest.TestCase):
    """The host leg end to end: real solver, real inspect `eval()`, stub `claude`.

    The stub records the PREREQ_* variables each agent was started with and
    whether the paths they name exist, so these tests observe what the agent
    saw rather than how the engine was written.
    """

    def setUp(self) -> None:
        _stub_claude_on_path(self)
        self.scratch = Path(tempfile.mkdtemp(prefix="ss-prereq-"))
        self.addCleanup(shutil.rmtree, self.scratch, True)
        self.record = self.scratch / "agents"
        self.installs = self.scratch / "installs.log"
        env = mock.patch.dict(os.environ, {
            engine_sandbox.SANDBOX_ENV: "local",
            "ANTHROPIC_API_KEY": "sk-test-not-a-key",
            "STUB_CLAUDE_RECORD": str(self.record),
            "SS_TEST_INSTALL_LOG": str(self.installs),
        })
        env.start()
        self.addCleanup(env.stop)
        os.environ.pop("PREREQ_TOOL", None)
        self.repo = Repo(self)
        self.repo.activate()

    def skill(self, name: str, machine: str | None = None) -> None:
        self.repo.skill(name, dataset=tier0_dataset(name), machine=machine)

    def run_cases(self, *skills: str, per_skill: int = 1, model=None, effort=None):
        cases = [
            datasets.Case(id=f"{skill}-{i}", skill=skill, prompt=f"work for {skill} {i}",
                          skill_should_trigger=True, logs_contain=["done"])
            for skill in skills for i in range(per_skill)
        ]
        with contextlib.redirect_stdout(io.StringIO()):
            return engine_behavioral.run(
                list(skills), cases, "mockllm/model", "high",
                # The factory the CLI uses; what the CLI hands it is tested in
                # `TestTheCliHandsTheFactoryItsFlags`.
                solver_factory=engine_no_sandbox.behavioral_solver_factory(model, effort),
                log_dir=str(self.scratch / "logs"),
            )

    def seen(self) -> list[dict]:
        """What each agent saw, in the order the cases were given."""
        if not self.record.exists():
            return []
        records = [json.loads(f.read_text()) for f in self.record.iterdir()]
        return sorted(records, key=lambda r: r["prompt"])

    def install_count(self) -> int:
        return len(self.installs.read_text().splitlines()) if self.installs.exists() else 0

    def test_a_missing_prerequisite_is_installed_once_and_every_case_can_use_it(self) -> None:
        self.skill("needs-tool", _machine(_tool()))
        outcomes = self.run_cases("needs-tool", per_skill=2)
        self.assertFalse([o.error for o in outcomes if o.error])
        self.assertEqual(self.install_count(), 1)
        seen = self.seen()
        self.assertEqual(len(seen), 2)
        for agent in seen:
            self.assertTrue(agent["env"].get("PREREQ_TOOL"), agent)
            self.assertTrue(agent["exists"]["PREREQ_TOOL"], agent)

    def test_the_log_names_the_branch_that_provided_it(self) -> None:
        self.skill("needs-tool", _machine(_tool()))
        out = io.StringIO()
        with contextlib.redirect_stdout(out), engine_prerequisites.on_host("needs-tool"):
            pass
        text = out.getvalue()
        self.assertIn("[prerequisites] needs-tool: 1 to provide", text)
        self.assertIn("[prerequisites] needs-tool: tool installed", text)

        existing = self.scratch / "preinstalled.txt"
        existing.write_text("x")
        os.environ["PREREQ_TOOL"] = str(existing)
        out = io.StringIO()
        with contextlib.redirect_stdout(out), engine_prerequisites.on_host("needs-tool"):
            pass
        text = out.getvalue()
        self.assertIn("tool satisfied by the environment", text)
        self.assertNotIn("installed", text)

    def test_a_prerequisite_already_present_is_used_as_is(self) -> None:
        existing = self.scratch / "preinstalled.txt"
        existing.write_text("x")
        os.environ["PREREQ_TOOL"] = str(existing)
        self.skill("needs-tool", _machine(_tool()))
        self.run_cases("needs-tool")
        self.assertEqual(self.install_count(), 0)
        [agent] = self.seen()
        self.assertEqual(agent["env"]["PREREQ_TOOL"], str(existing))

    def test_a_prerequisite_that_cannot_be_installed_fails_only_its_skill(self) -> None:
        # Output full of what a provider outage looks like, as build logs are.
        self.skill("broken", _machine(_tool(install=[_PY, "-c", (
            "import sys; print('no compiler here: upstream 502 gateway timeout'); "
            "sys.exit(3)"
        )])))
        self.skill("fine")
        outcomes = {o.skill: o for o in self.run_cases("broken", "fine")}
        self.assertFalse(outcomes["broken"].passed)
        self.assertTrue(outcomes["broken"].error.startswith("broken: "), outcomes["broken"].error)
        self.assertIn("install exited 3", outcomes["broken"].error)
        self.assertIn("no compiler here", outcomes["broken"].error)
        self.assertFalse(outcomes["fine"].error)
        # A build log is not a provider outage, whatever words it contains.
        self.assertFalse(outcomes["broken"].degraded)
        # Only the skill that ran reached an agent.
        self.assertEqual([a["prompt"] for a in self.seen()], ["work for fine 0"])

    def test_the_host_runs_the_command_for_its_own_platform(self) -> None:
        # The host is told it is Windows and only Windows commands exist, so
        # the run passes only if the host's platform is what selects them.
        self.skill("keyed", _machine(_tool(
            check={"windows": [_PY, "-c", _CHECK_TOOL]},
            install={"windows": [_PY, "-c", _INSTALL_TOOL]},
        )))
        with mock.patch.object(engine_prerequisites, "host_platform", lambda: "windows"):
            [outcome] = self.run_cases("keyed")
        self.assertFalse(outcome.error)
        self.assertEqual(self.install_count(), 1)

    def test_the_watchdogs_hard_exit_kills_a_running_install_and_its_children(self) -> None:
        # `os._exit` reaches neither the step's own kill nor any `finally`, so
        # the watchdog's callback is all that stops what the install started.
        self.assertIn(engine_prerequisites._on_expire, deadline._expire_callbacks)
        pids_file = self.scratch / "pids"
        script = (
            "import subprocess, sys, time; "
            "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)']); "
            f"open({str(pids_file)!r}, 'w').write(f'{{child.pid}}'); "
            "time.sleep(60)"
        )
        run = engine_prerequisites._host_runner(self.scratch)
        worker = threading.Thread(
            target=lambda: asyncio.run(run([_PY, "-c", script], {})), daemon=True)
        worker.start()
        for _ in range(100):
            if pids_file.exists() and pids_file.read_text():
                break
            time.sleep(0.1)
        [step] = list(engine_prerequisites._live_steps)
        child = int(pids_file.read_text())
        # The flag stays set: the process is about to exit. This one is not.
        self.addCleanup(setattr, engine_prerequisites, "_steps_closed", False)
        engine_prerequisites._on_expire()
        worker.join(timeout=10)
        for pid in (step, child):
            for _ in range(50):
                if not _alive(pid):
                    break
                time.sleep(0.1)
            self.assertFalse(_alive(pid), f"process {pid} outlived the hard exit")
        self.assertEqual(engine_prerequisites._live_steps, set())

    def test_a_step_that_appears_after_the_snapshot_is_killed_too(self) -> None:
        # The pid is known only once the process exists. If the watchdog has
        # already snapped the set, the spawner has to kill it: os._exit will not.
        self.addCleanup(setattr, engine_prerequisites, "_steps_closed", False)
        engine_prerequisites._steps_closed = True
        run = engine_prerequisites._host_runner(self.scratch)
        code, _ = asyncio.run(asyncio.wait_for(
            run([_PY, "-c", "import time; time.sleep(30)"], {}),
            5,
        ))
        self.assertNotEqual(code, 0)
        self.assertEqual(engine_prerequisites._live_steps, set())

    def test_steps_run_beside_machine_yml(self) -> None:
        # The documented form: a script named by its path relative to the file.
        folder = self.repo.skill("scripted", dataset=tier0_dataset("scripted"),
                                 machine=_machine(_tool(install=[_PY, "install.py"])))
        (folder / "evals" / "install.py").write_text(
            "import os, pathlib\n"
            "pathlib.Path(os.environ['SKILL_CACHE_DIR'], 'tool.txt').write_text('x')\n"
            "open(os.environ['SS_TEST_INSTALL_LOG'], 'a').write('installed\\n')\n",
            encoding="utf-8",
        )
        [outcome] = self.run_cases("scripted")
        self.assertFalse(outcome.error)
        self.assertEqual(self.install_count(), 1)

    def test_what_a_failing_step_says_on_stderr_reaches_the_report(self) -> None:
        self.skill("noisy", _machine(_tool(install=[_PY, "-c", (
            "import sys; sys.stderr.write('fatal: STDERR-MARK\\n'); sys.exit(2)"
        )])))
        [outcome] = self.run_cases("noisy")
        self.assertIn("STDERR-MARK", outcome.error)

    def test_a_cache_that_cannot_be_made_fails_only_its_skill(self) -> None:
        # A full disk fails the skill it happened to, and the run goes on.
        self.skill("first", _machine(_tool()))
        self.skill("second", _machine(_tool()))
        real = tempfile.mkdtemp

        def full_for_first(*args, **kwargs):
            if "-first-" in str(kwargs.get("prefix")):
                raise OSError(28, "No space left on device")
            return real(*args, **kwargs)

        with mock.patch.object(engine_prerequisites.tempfile, "mkdtemp", full_for_first):
            first, second = self.run_cases("first", "second")
        self.assertIn("No space left on device", first.error)
        self.assertFalse(first.degraded)
        self.assertFalse(second.error)

    def test_a_skill_without_prerequisites_resolves_and_creates_nothing(self) -> None:
        self.skill("plain")
        before = set(engine_prerequisites._created_caches)
        with mock.patch.object(engine_prerequisites.sources, "resolve") as resolve, \
                mock.patch.object(engine_prerequisites.tempfile, "mkdtemp") as mkdtemp:
            with engine_prerequisites.on_host("plain") as env:
                self.assertEqual(env, {})
        resolve.assert_not_called()
        mkdtemp.assert_not_called()
        self.assertEqual(set(engine_prerequisites._created_caches), before)

    def test_the_model_and_effort_reach_the_agent_with_the_env(self) -> None:
        self.skill("needs-tool", _machine(_tool()))
        self.run_cases("needs-tool", model="opus", effort="low")
        [agent] = self.seen()
        argv = agent["argv"]
        self.assertEqual(argv[argv.index("--model") + 1], "opus")
        self.assertEqual(argv[argv.index("--effort") + 1], "low")
        self.assertTrue(agent["env"].get("PREREQ_TOOL"))

    def test_steps_are_given_the_skill_source_tree(self) -> None:
        # Resolved as `sources.resolve` would: here, the git checkout the skill
        # sits in. Not via $SKILL_SOURCE_DIR, which a step would inherit from
        # this process anyway and so could not tell the two apart.
        os.environ.pop("SKILL_SOURCE_DIR", None)
        subprocess.run(["git", "init", "-q", str(self.repo.root)], check=True)
        tree = self.repo.root
        self.skill("needs-tool", _machine(_tool(install=[_PY, "-c", (
            "import os, pathlib; "
            "pathlib.Path(os.environ['SKILL_CACHE_DIR'], 'tool.txt').write_text('x'); "
            "open(os.environ['SS_TEST_INSTALL_LOG'], 'a')"
            ".write(os.environ['SKILL_SOURCE_DIR'] + '\\n')"
        )])))
        self.run_cases("needs-tool")
        self.assertEqual(self.installs.read_text().strip(), str(tree.resolve()))

    def test_an_env_value_can_name_the_source_tree(self) -> None:
        os.environ.pop("SKILL_SOURCE_DIR", None)
        subprocess.run(["git", "init", "-q", str(self.repo.root)], check=True)
        self.skill("needs-tool", _machine(_tool(env={
            "PREREQ_TOOL": "${SKILL_CACHE_DIR}/tool.txt",
            "PREREQ_SRC": "${SKILL_SOURCE_DIR}/sub",
        })))
        self.run_cases("needs-tool")
        [agent] = self.seen()
        # Compared as a path: on Windows the `/` written in the declaration
        # sits beside the `\\` of the expanded directory, and both are valid.
        self.assertEqual(Path(agent["env"]["PREREQ_SRC"]), self.repo.root / "sub")

    def test_a_finished_step_is_no_longer_the_watchdogs_to_kill(self) -> None:
        # A pid left behind could later be signalled after the OS reused it.
        self.skill("needs-tool", _machine(_tool()))
        self.run_cases("needs-tool")
        self.assertEqual(engine_prerequisites._live_steps, set())

    def test_a_declaration_that_does_not_parse_fails_only_its_skill(self) -> None:
        # Named so its path carries words a provider outage is recognised by.
        self.skill("upstream-gateway", json.dumps({"prerequisites": [5]}))
        self.skill("broken-yaml", "prerequisites: [unclosed\n")
        self.skill("fine")
        outcomes = {o.skill: o for o in self.run_cases("upstream-gateway", "broken-yaml", "fine")}
        self.assertIn("must be a mapping", outcomes["upstream-gateway"].error)
        self.assertFalse(outcomes["upstream-gateway"].degraded)
        self.assertIn("is not valid YAML", outcomes["broken-yaml"].error)
        self.assertFalse(outcomes["fine"].error)

    def test_a_failed_install_leaves_no_cache_behind(self) -> None:
        made = []
        real = tempfile.mkdtemp

        def recording(*a, **k):
            made.append(real(*a, **k))
            return made[-1]

        self.skill("broken", _machine(_tool(install=[_PY, "-c", "import sys; sys.exit(1)"])))
        with mock.patch.object(engine_prerequisites.tempfile, "mkdtemp", recording):
            self.run_cases("broken")
        [cache] = [m for m in made if "skillscope-prerequisites" in m]
        self.assertFalse(Path(cache).exists())

    def test_the_declared_env_wins_over_a_stale_value(self) -> None:
        # The runner's own PREREQ_TOOL names nothing, so `check` fails and the
        # install runs; the agent must then see what the install provided.
        os.environ["PREREQ_TOOL"] = str(self.scratch / "nothing-here")
        self.skill("needs-tool", _machine(_tool()))
        self.run_cases("needs-tool")
        [agent] = self.seen()
        self.assertNotEqual(agent["env"]["PREREQ_TOOL"], str(self.scratch / "nothing-here"))
        self.assertTrue(agent["exists"]["PREREQ_TOOL"])

    def test_output_that_is_not_text_is_still_reported(self) -> None:
        self.skill("binary", _machine(_tool(install=[_PY, "-c", (
            "import sys; sys.stdout.buffer.write(b'bad \\xff byte'); sys.exit(1)"
        )])))
        [outcome] = self.run_cases("binary")
        self.assertIn("bad \ufffd byte", outcome.error)

    def test_an_install_that_cannot_start_says_so(self) -> None:
        self.skill("absent", _machine(_tool(install=["no-such-installer-xyz"])))
        [outcome] = self.run_cases("absent")
        self.assertIn("install exited 127", outcome.error)
        self.assertIn("no-such-installer-xyz", outcome.error)

    def test_a_source_tree_that_cannot_be_fetched_fails_only_what_needs_it(self) -> None:
        # A vendored skill's fetch raises `RuntimeError`, not `SystemExit`. A
        # skill whose prerequisites never use the tree must run regardless.
        self.skill("needs-tool", _machine(_tool()))
        with mock.patch.object(
            engine_prerequisites.sources, "resolve",
            side_effect=RuntimeError("git fetch failed"),
        ):
            [outcome] = self.run_cases("needs-tool")
        self.assertFalse(outcome.error)
        self.assertEqual(self.install_count(), 1)

    def test_the_watchdog_takes_the_host_caches_with_it(self) -> None:
        # The `--timeout` hard exit skips the `finally` that removes the cache,
        # so the cache a real install made must be where the watchdog looks.
        self.skill("needs-tool", _machine(_tool()))
        self.assertIn(engine_prerequisites._on_expire, deadline._expire_callbacks)
        with contextlib.redirect_stdout(io.StringIO()), \
                engine_prerequisites.on_host("needs-tool") as env:
            cache = Path(env["PREREQ_TOOL"]).parent
            self.assertIn(str(cache), engine_prerequisites._created_caches)
            self.addCleanup(setattr, engine_prerequisites, "_steps_closed", False)
            engine_prerequisites._on_expire()
            self.assertFalse(cache.exists())

    def test_a_cache_made_as_the_watchdog_fires_is_not_left_behind(self) -> None:
        # The watchdog's hard exit can land between the directory being made
        # and being recorded. Whatever is on disk once its callback returns
        # stays there: `os._exit` follows, and no `finally` runs.
        self.skill("needs-tool", _machine(_tool()))
        self.addCleanup(setattr, engine_prerequisites, "_steps_closed", False)
        real_mkdtemp = tempfile.mkdtemp
        seen: dict = {}
        watchdog: list[threading.Thread] = []

        def mkdtemp_as_the_watchdog_fires(*args, **kwargs):
            path = real_mkdtemp(*args, **kwargs)
            if watchdog:
                return path
            self.addCleanup(shutil.rmtree, path, True)

            def expire() -> None:
                engine_prerequisites._on_expire()
                seen["left"] = Path(path).exists()

            watchdog.append(threading.Thread(target=expire, daemon=True))
            watchdog[0].start()
            # Gives the watchdog the window; with the directory recorded under
            # its lock, it waits for the record instead.
            watchdog[0].join(timeout=0.5)
            return path

        with mock.patch.object(engine_prerequisites.tempfile, "mkdtemp",
                               mkdtemp_as_the_watchdog_fires), \
                contextlib.redirect_stdout(io.StringIO()), \
                contextlib.suppress(engine_prerequisites.PrerequisiteError), \
                engine_prerequisites.on_host("needs-tool"):
            pass
        watchdog[0].join(timeout=10)
        self.assertFalse(watchdog[0].is_alive())
        self.assertFalse(seen["left"], "the cache outlived the watchdog's hard exit")

    def test_no_cache_is_made_once_the_watchdog_has_fired(self) -> None:
        self.skill("needs-tool", _machine(_tool()))
        self.addCleanup(setattr, engine_prerequisites, "_steps_closed", False)
        engine_prerequisites._steps_closed = True
        with mock.patch.object(engine_prerequisites.tempfile, "mkdtemp") as mkdtemp, \
                self.assertRaises(engine_prerequisites.PrerequisiteError), \
                engine_prerequisites.on_host("needs-tool"):
            pass
        mkdtemp.assert_not_called()

    def test_a_finished_skill_leaves_nothing_for_the_watchdog(self) -> None:
        self.skill("needs-tool", _machine(_tool()))
        with contextlib.redirect_stdout(io.StringIO()), \
                engine_prerequisites.on_host("needs-tool") as env:
            cache = Path(env["PREREQ_TOOL"]).parent
        self.assertFalse(cache.exists())
        self.assertNotIn(str(cache), engine_prerequisites._created_caches)

    def test_an_input_this_run_could_not_resolve_is_unset_and_explained(self) -> None:
        # The runner's own $SKILL_SOURCE_DIR names nothing, so resolution fails.
        # A step must then see the input unset, not the stale value, and a
        # failure must say why it was unset.
        os.environ["SKILL_SOURCE_DIR"] = str(self.scratch / "no-such-tree")
        self.addCleanup(os.environ.pop, "SKILL_SOURCE_DIR", None)
        self.skill("needs-source", _machine(_tool(install=[_PY, "-c", (
            "import os, sys; "
            "open(os.environ['SS_TEST_INSTALL_LOG'], 'a')"
            ".write(os.environ.get('SKILL_SOURCE_DIR', 'unset') + '\\n'); "
            "print('MISSING-TREE'); sys.exit(1)"
        )])))
        [outcome] = self.run_cases("needs-source")
        self.assertEqual(self.installs.read_text().strip(), "unset")
        # The step's own words before the explanation, so a summary that keeps
        # only the start of the error still shows what the step said.
        self.assertIn("install exited 1: MISSING-TREE", outcome.error)
        self.assertIn("SKILL_SOURCE_DIR was not available", outcome.error)

    def test_a_stop_during_an_install_fails_the_skill_and_keeps_the_report(self) -> None:
        # The deadline's graceful stage interrupts the main thread. Landing in
        # a host install -- the slowest thing a run does outside inspect -- it
        # must end the install promptly and fail that skill, not escape `run`
        # and take every earlier skill's result with it.
        self.skill("graded")
        # The install starts a child of its own, as a build script does; the
        # stop has to reach that too.
        self.skill("slow", _machine(_tool(install=[_PY, "-c", (
            "import os, subprocess, sys, time; "
            "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)']); "
            "open(os.environ['SS_TEST_INSTALL_LOG'], 'a')"
            ".write(f'{os.getpid()} {child.pid}\\n'); "
            "time.sleep(60)"
        )])))
        bound = deadline.Deadline(600.0, command="behavioral")
        previous = deadline.use(bound)
        self.addCleanup(deadline.use, previous)

        # Fired once the install has started, not on a clock: the stop has to
        # land in the install, and the skill before it takes as long as it takes.
        def stop_once_installing() -> None:
            for _ in range(600):
                if self.installs.exists() and len(self.installs.read_text().split()) == 2:
                    bound.interrupted = True
                    deadline._interrupt_main()
                    return
                time.sleep(0.1)

        threading.Thread(target=stop_once_installing, daemon=True).start()
        started = time.monotonic()
        try:
            outcomes = {o.skill: o for o in self.run_cases("graded", "slow")}
        except KeyboardInterrupt:
            self.fail("the stop escaped the run and lost the report")
        self.assertLess(time.monotonic() - started, 30, "the install was not stopped")
        self.assertFalse(outcomes["graded"].error)
        self.assertIn("exceeded --timeout", outcomes["slow"].error)
        # Stopped, not abandoned: the install and what it started are gone.
        for pid in map(int, self.installs.read_text().split()):
            for _ in range(50):
                if not _alive(pid):
                    break
                time.sleep(0.1)
            self.assertFalse(_alive(pid), f"process {pid} outlived the stop")

    def test_a_person_pressing_ctrl_c_still_stops_the_command(self) -> None:
        # Only the deadline's stop is turned into a failed skill.
        self.skill("needs-tool", _machine(_tool()))
        with mock.patch.object(
            engine_prerequisites, "provide", side_effect=KeyboardInterrupt
        ), self.assertRaises(KeyboardInterrupt):
            self.run_cases("needs-tool")

    def test_nothing_a_skill_installs_reaches_the_next_one(self) -> None:
        self.skill("needs-tool", _machine(_tool()))
        self.skill("plain")
        self.run_cases("needs-tool", "plain")
        first, second = self.seen()
        self.assertIn("needs-tool", first["prompt"])
        self.assertEqual(second["env"], {})
        self.assertNotIn("PREREQ_TOOL", os.environ)
        # Its scratch space went with it.
        self.assertFalse(Path(first["env"]["PREREQ_TOOL"]).exists())


class TestPrerequisitesInAContainer(unittest.TestCase):
    """The `claude-code` leg's solver, against a recording stand-in sandbox."""

    class _Box:
        def __init__(self, present: bool, install_fails=False, mkdir_fails=False) -> None:
            self.present = present
            self.install_fails = install_fails
            self.mkdir_fails = mkdir_fails
            self.calls: list[tuple] = []
            self.files: dict[str, bytes] = {}

        async def exec(self, argv, cwd=None, env=None):
            self.calls.append((list(argv), cwd, dict(env or {})))
            code = 0
            if argv[0] == "mkdir" and self.mkdir_fails:
                code = 1
            elif argv[0] == _PY and argv[2] == _CHECK_TOOL:
                code = 0 if self.present else 1
                if (env or {}).get("PREREQ_TOOL"):
                    code = 0  # after install
            elif argv[0] == _PY and self.install_fails:
                code = 4
            return types.SimpleNamespace(
                returncode=code, success=code == 0, stdout="", stderr="denied"
            )

        async def write_file(self, path, contents):
            self.files[path] = contents

    def setUp(self) -> None:
        self.repo = Repo(self)
        self.repo.activate()

    def run_solver(self, machine: str, present: bool = False, files=None, box=None):
        folder = self.repo.skill("boxed", dataset=tier0_dataset("boxed"), machine=machine)
        for name, text in (files or {}).items():
            (folder / "evals" / name).write_text(text, encoding="utf-8")
        box = box or self._Box(present)
        self.box = box
        built: list[dict] = []

        def make_agent(env):
            built.append(env)

            async def agent(state, generate):
                box.calls.append((["AGENT"], None, {}))
                return state

            return agent

        with mock.patch("inspect_ai.util.sandbox", lambda *a, **k: box), \
                mock.patch("inspect_ai.agent.as_solver", lambda a: a):
            solver = engine_prerequisites.claude_code_agent("boxed", make_agent)
            asyncio.run(solver(object(), None))
        return box, built

    def test_a_skill_with_none_gets_the_agent_it_always_had(self) -> None:
        self.repo.skill("bare", dataset=tier0_dataset("bare"))
        self.assertIsNone(engine_prerequisites.claude_code_agent("bare", lambda env: None))

    def test_the_log_names_the_branch_in_the_container_too(self) -> None:
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.run_solver(_machine(_tool()))
        self.assertIn("[prerequisites] boxed: tool installed", out.getvalue())

        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.run_solver(_machine(_tool()), present=True)
        text = out.getvalue()
        self.assertIn("tool satisfied by the environment", text)
        self.assertNotIn("installed", text)

    def test_the_same_declaration_prepares_the_container_before_the_agent(self) -> None:
        box, [env] = self.run_solver(_machine(_tool()))
        steps = [argv for argv, _, _ in box.calls if argv[0] == _PY]
        self.assertEqual(len(steps), 3)  # check, install, check
        self.assertEqual(env, {"PREREQ_TOOL": f"{engine_prerequisites.CONTAINER_CACHE}/tool.txt"})
        # The steps directory is gone before the agent starts, and it starts.
        self.assertEqual(box.calls[-2][0][:2], ["rm", "-rf"])
        self.assertEqual(box.calls[-1][0], ["AGENT"])

    def test_steps_run_where_their_files_were_copied(self) -> None:
        box, _ = self.run_solver(_machine(_tool()))
        for argv, cwd, _ in box.calls:
            if argv[0] == _PY:
                self.assertEqual(cwd, engine_prerequisites.CONTAINER_STEPS)

    def test_a_failed_install_still_removes_the_copied_steps(self) -> None:
        # The files copied out of evals/ must not outlive the step, and a case
        # whose install failed is exactly the one nobody looks at afterwards.
        with self.assertRaises(engine_prerequisites.PrerequisiteError):
            self.run_solver(_machine(_tool()), box=self._Box(False, install_fails=True))
        self.assertEqual(self.box.calls[-1][0][:2], ["rm", "-rf"])

    def test_what_a_failing_container_step_says_on_stderr_is_kept(self) -> None:
        with self.assertRaises(engine_prerequisites.PrerequisiteError) as raised:
            self.run_solver(_machine(_tool()), box=self._Box(False, install_fails=True))
        message = str(raised.exception)
        # The step's own words first, where a summary that keeps only the
        # start of an error will still show them; no note about an input the
        # step never mentioned.
        self.assertTrue(message.startswith("prerequisite `tool`: install exited 4: denied"), message)
        self.assertNotIn("SKILL_SOURCE_DIR", message)

    def test_what_a_failing_container_step_says_on_stdout_is_kept(self) -> None:
        class Chatty(self._Box):
            async def exec(self, argv, cwd=None, env=None):
                result = await super().exec(argv, cwd, env)
                if argv[0] == _PY and argv[2] != _CHECK_TOOL:
                    result.stdout, result.stderr = "make: *** [all] Error 2", ""
                return result

        with self.assertRaises(engine_prerequisites.PrerequisiteError) as raised:
            self.run_solver(_machine(_tool()), box=Chatty(False, install_fails=True))
        self.assertIn("make: *** [all] Error 2", str(raised.exception))

    def test_copied_steps_that_cannot_be_removed_keep_the_agent_from_starting(self) -> None:
        class Sticky(self._Box):
            async def exec(self, argv, cwd=None, env=None):
                result = await super().exec(argv, cwd, env)
                if argv[:2] == ["rm", "-rf"]:
                    result.returncode, result.success = 1, False
                return result

        with self.assertRaises(engine_prerequisites.PrerequisiteError) as raised:
            self.run_solver(_machine(_tool()), box=Sticky(False))
        self.assertIn("could not remove", str(raised.exception))
        self.assertNotIn(["AGENT"], [c[0] for c in self.box.calls])

    def test_a_cancelled_step_still_removes_the_copied_files(self) -> None:
        class Cancelled(self._Box):
            async def exec(self, argv, cwd=None, env=None):
                if argv[0] == _PY and argv[2] != _CHECK_TOOL:
                    self.calls.append((list(argv), cwd, dict(env or {})))
                    raise asyncio.CancelledError()
                return await super().exec(argv, cwd, env)

        with self.assertRaises(asyncio.CancelledError):
            self.run_solver(_machine(_tool()), box=Cancelled(False))
        self.assertEqual(self.box.calls[-1][0][:2], ["rm", "-rf"])

    def test_each_kind_of_exec_failure_names_the_prerequisite(self) -> None:
        for error in (OSError("container gone"),
                      UnicodeDecodeError("utf-8", b"\xff", 0, 1, "invalid start byte")):
            class Failing(self._Box):
                async def exec(self, argv, cwd=None, env=None, _error=error):
                    if argv[0] == _PY and argv[2] != _CHECK_TOOL:
                        raise _error
                    return await super().exec(argv, cwd, env)

            with self.subTest(error=type(error).__name__):
                with self.assertRaises(engine_prerequisites.PrerequisiteError) as raised:
                    self.run_solver(_machine(_tool()), box=Failing(False))
                self.assertIn("prerequisite `tool`", str(raised.exception))
                self.assertIn(type(error).__name__, str(raised.exception))

    def test_the_container_paths_are_the_documented_ones(self) -> None:
        # Images bake an install in at these paths, so they are a contract.
        self.assertEqual(engine_prerequisites.CONTAINER_ROOT, "/opt/skillscope")
        self.assertEqual(engine_prerequisites.CONTAINER_CACHE, "/opt/skillscope/cache")
        box, _ = self.run_solver(_machine(_tool()))
        [mkdir] = [argv for argv, _, _ in box.calls if argv[0] == "mkdir"]
        self.assertIn("/opt/skillscope/cache", mkdir)
        self.assertIn(engine_prerequisites.CONTAINER_STEPS, mkdir)

    def sandbox_errors(self):
        from inspect_ai.util import OutputLimitExceededError

        return (
            OSError("container gone"),
            UnicodeDecodeError("utf-8", b"\xff", 0, 1, "invalid start byte"),
            OutputLimitExceededError(limit_str="10 MiB", truncated_output=None),
        )

    def test_a_sandbox_error_making_the_directories_is_reported_as_such(self) -> None:
        # The same failures a step's own exec is reported under, so the case
        # fails as a prerequisite rather than as a bare sandbox error.
        for error in self.sandbox_errors():
            class Broken(self._Box):
                async def exec(self, argv, cwd=None, env=None, _error=error):
                    if argv[0] == "mkdir":
                        raise _error
                    return await super().exec(argv, cwd, env)

            with self.subTest(error=type(error).__name__):
                with self.assertRaises(engine_prerequisites.PrerequisiteError) as raised:
                    self.run_solver(_machine(_tool()), box=Broken(False))
                self.assertIn(engine_prerequisites.CONTAINER_ROOT, str(raised.exception))
                self.assertIn(type(error).__name__, str(raised.exception))
                self.assertFalse([c for c in self.box.calls if c[0][0] == _PY])

    def test_a_sandbox_error_removing_the_steps_keeps_the_agent_from_starting(self) -> None:
        for error in self.sandbox_errors():
            class Broken(self._Box):
                async def exec(self, argv, cwd=None, env=None, _error=error):
                    if argv[:2] == ["rm", "-rf"]:
                        raise _error
                    return await super().exec(argv, cwd, env)

            with self.subTest(error=type(error).__name__):
                with self.assertRaises(engine_prerequisites.PrerequisiteError) as raised:
                    self.run_solver(_machine(_tool()), box=Broken(False))
                self.assertIn("could not remove", str(raised.exception))
                self.assertIn(type(error).__name__, str(raised.exception))
                self.assertNotIn(["AGENT"], [c[0] for c in self.box.calls])

    def test_a_file_that_cannot_be_copied_in_is_reported_as_a_prerequisite(self) -> None:
        # Reported as such, so the case fails as this skill's prerequisite
        # rather than as a bare sandbox error the outage heuristic reads.
        for error in self.sandbox_errors():
            class Broken(self._Box):
                async def write_file(self, path, contents, _error=error):
                    raise _error

            with self.subTest(error=type(error).__name__):
                with self.assertRaises(engine_prerequisites.PrerequisiteError) as raised:
                    self.run_solver(_machine(_tool(install=["sh", "install.sh"])),
                                    files={"install.sh": "true\n"}, box=Broken(False))
                self.assertIn("could not copy install.sh", str(raised.exception))
                self.assertIn(type(error).__name__, str(raised.exception))
                self.assertFalse([c for c in self.box.calls if c[0][0] in (_PY, "sh")])
                self.assertEqual(self.box.calls[-1][0][:2], ["rm", "-rf"])

    def test_a_file_that_cannot_be_read_is_reported_as_a_prerequisite(self) -> None:
        with mock.patch.object(Path, "read_bytes", side_effect=PermissionError("denied")):
            with self.assertRaises(engine_prerequisites.PrerequisiteError) as raised:
                self.run_solver(_machine(_tool(install=["sh", "install.sh"])),
                                files={"install.sh": "true\n"})
        self.assertIn("could not copy install.sh", str(raised.exception))
        self.assertIn("PermissionError", str(raised.exception))

    def test_a_container_cannot_supply_the_source_tree(self) -> None:
        with self.assertRaises(engine_prerequisites.PrerequisiteError) as raised:
            self.run_solver(_machine(_tool(env={"SRC": "${SKILL_SOURCE_DIR}/x"})))
        self.assertIn("no copy of the skill's source tree", str(raised.exception))

    def test_a_container_that_cannot_hold_the_inputs_says_so(self) -> None:
        with self.assertRaises(engine_prerequisites.PrerequisiteError) as raised:
            self.run_solver(_machine(_tool()), box=self._Box(False, mkdir_fails=True))
        self.assertIn(engine_prerequisites.CONTAINER_ROOT, str(raised.exception))
        self.assertFalse([c for c in self.box.calls if c[0][0] == _PY])

    def test_present_in_the_image_means_no_install_and_no_env(self) -> None:
        box, [env] = self.run_solver(_machine(_tool()), present=True)
        self.assertEqual(env, {})
        self.assertEqual(len([c for c in box.calls if c[0][0] == _PY]), 1)

    def test_files_named_by_either_step_arrive_at_their_relative_paths(self) -> None:
        # A container counts as linux, so a linux-keyed map is what applies.
        folder = self.repo.skill(
            "boxed", dataset=tier0_dataset("boxed"),
            machine=_machine(_tool(check={"linux": ["sh", "tools/check.sh"]},
                                   install={"linux": ["sh", "install.sh"]})),
        )
        (folder / "evals" / "tools").mkdir()
        (folder / "evals" / "tools" / "check.sh").write_text("true\n", encoding="utf-8")
        (folder / "evals" / "install.sh").write_text("true\n", encoding="utf-8")
        box, _ = self.run_solver(_machine(_tool(check={"linux": ["sh", "tools/check.sh"]},
                                                install={"linux": ["sh", "install.sh"]})))
        steps = engine_prerequisites.CONTAINER_STEPS
        self.assertEqual(set(box.files), {f"{steps}/tools/check.sh", f"{steps}/install.sh"})

    def test_a_sandbox_error_in_a_step_names_the_prerequisite(self) -> None:
        from inspect_ai.util import OutputLimitExceededError

        class Flooding(self._Box):
            async def exec(self, argv, cwd=None, env=None):
                if argv[0] == _PY and argv[2] != _CHECK_TOOL:
                    raise OutputLimitExceededError(limit_str="10 MiB", truncated_output=None)
                return await super().exec(argv, cwd, env)

        with self.assertRaises(engine_prerequisites.PrerequisiteError) as raised:
            self.run_solver(_machine(_tool()), box=Flooding(False))
        self.assertIn("prerequisite `tool`", str(raised.exception))
        self.assertIn("OutputLimitExceededError", str(raised.exception))

    def test_only_the_files_a_step_names_are_copied_in(self) -> None:
        box, _ = self.run_solver(
            _machine(_tool(install=["sh", "install.sh"])),
            files={"install.sh": "echo hi\n", "notes.txt": "private\n"},
        )
        self.assertEqual(
            list(box.files), [f"{engine_prerequisites.CONTAINER_STEPS}/install.sh"]
        )

    def test_an_inline_script_is_not_mistaken_for_a_file(self) -> None:
        # The body of `sh -c` is probed as a path like any other argv item, and
        # one longer than a file name may be must not stop the run.
        box, [env] = self.run_solver(_machine(_tool(install=["sh", "-c", "x" * 400])))
        self.assertEqual(box.files, {})

    def test_the_extended_answer_key_is_refused_too(self) -> None:
        with self.assertRaises(engine_prerequisites.PrerequisiteError) as raised:
            self.run_solver(_machine(_tool(install=["cat", "extended_evals.json"])),
                            files={"extended_evals.json": "{}"})
        self.assertIn("answer key", str(raised.exception))

    def test_a_failed_install_in_a_container_is_not_a_provider_outage(self) -> None:
        # Through a real `eval()`: the failure is raised inside a case, and the
        # outcome is built from what inspect recorded about it.
        from inspect_ai import Task, eval as inspect_eval
        from inspect_ai.dataset import Sample
        from inspect_ai.solver import solver

        def task(error):
            @solver
            def failing():
                async def solve(state, generate):
                    raise error
                return solve
            return Task(dataset=[Sample(id="c1", input="p")], solver=failing())

        logs_dir = tempfile.mkdtemp(prefix="ss-prereq-log-")
        self.addCleanup(shutil.rmtree, logs_dir, True)
        case = datasets.Case(id="c1", skill="boxed", prompt="p", skill_should_trigger=True)
        results = {}
        for name, error in [
            ("prerequisite", engine_prerequisites.PrerequisiteError(
                "install exited 1.\nupstream 502 gateway timeout")),
            ("outage", RuntimeError("upstream 502 gateway timeout")),
        ]:
            with contextlib.redirect_stdout(io.StringIO()):
                [log] = inspect_eval(task(error), model="mockllm/model",
                                     fail_on_error=False, display="none",
                                     log_dir=logs_dir)
            [results[name]] = engine_behavioral._outcomes(log, "boxed", [case])
        self.assertIn("502", results["prerequisite"].error)
        # Reported as its message, not as `PrerequisiteError('...\\n...')`.
        self.assertTrue(results["prerequisite"].error.startswith("install exited 1."),
                        results["prerequisite"].error)
        self.assertFalse(results["prerequisite"].degraded)
        self.assertTrue(results["outage"].degraded)  # the heuristic still works

    def test_another_name_for_the_answer_key_is_still_refused(self) -> None:
        # `resolve()` keeps the case you typed, so path equality misses
        # `EVALS.JSON` on a case-insensitive volume. A hard link is the same
        # situation on every filesystem: two paths, one file.
        folder = self.repo.skill(
            "boxed", dataset=tier0_dataset("boxed"),
            machine=_machine(_tool(install=["cat", "evals-link.json"])),
        )
        os.link(folder / "evals" / "evals.json", folder / "evals" / "evals-link.json")
        with self.assertRaises(engine_prerequisites.PrerequisiteError) as raised:
            engine_prerequisites._named_files(
                "boxed", datasets.machine_prerequisites("boxed")
            )
        self.assertIn("answer key", str(raised.exception))

    def test_a_file_outside_evals_is_not_copied(self) -> None:
        folder = self.repo.skill(
            "boxed", dataset=tier0_dataset("boxed"),
            machine=_machine(_tool(install=["sh", "../secret.txt"])),
        )
        (folder / "secret.txt").write_text("nope\n", encoding="utf-8")
        named = engine_prerequisites._named_files(
            "boxed", datasets.machine_prerequisites("boxed")
        )
        self.assertEqual(named, {})

    def test_a_step_naming_the_answer_key_is_refused(self) -> None:
        with self.assertRaises(engine_prerequisites.PrerequisiteError) as raised:
            self.run_solver(_machine(_tool(install=["cat", "evals.json"])))
        self.assertIn("answer key", str(raised.exception))

    def test_the_sandboxed_task_runs_its_agent_through_the_prerequisites(self) -> None:
        # The call site in `verify.build_task`: the solver above is only worth
        # anything if the task it builds is the one that uses it, and the agent
        # it is handed is the real Claude Code agent built with the env.
        self.repo.skill("boxed", dataset=tier0_dataset("boxed"), machine=_machine(_tool()))
        from inspect_ai.solver import solver

        @solver
        def noop():
            async def solve(state, generate):
                return state

            return solve

        seen: dict = {}

        def fake(skill, make_agent):
            seen["skill"] = skill
            seen["agent"] = make_agent({"PREREQ_TOOL": "/x"})
            return noop()

        with mock.patch.object(engine_prerequisites, "claude_code_agent", fake), \
                _fake_inspect_swe(lambda **kw: kw):
            engine_verify.build_task(
                "boxed",
                [datasets.Case(id="b1", skill="boxed", prompt="p",
                               skill_should_trigger=True, logs_contain=["x"])],
                "mockllm/model",
                effort="high",
            )
        self.assertEqual(seen["skill"], "boxed")
        self.assertEqual(seen["agent"]["env"], {"PREREQ_TOOL": "/x"})
        self.assertEqual(seen["agent"]["effort"], "high")
        self.assertEqual(seen["agent"]["skills"], [datasets.skill_path("boxed")])
        self.assertEqual(seen["agent"]["cwd"], engine_tools.workdir_path())

    def test_a_skill_without_prerequisites_gets_the_agent_as_before(self) -> None:
        self.repo.skill("bare", dataset=tier0_dataset("bare"))
        built = []

        def claude_code(**kwargs):
            built.append(kwargs)
            return _noop_solver()

        with _fake_inspect_swe(claude_code):
            engine_verify.build_task(
                "bare",
                [datasets.Case(id="b1", skill="bare", prompt="p",
                               skill_should_trigger=True, logs_contain=["x"])],
                "mockllm/model",
            )
        [kwargs] = built
        self.assertIsNone(kwargs["env"])
        self.assertEqual(kwargs["skills"], [datasets.skill_path("bare")])
        self.assertEqual(kwargs["cwd"], engine_tools.workdir_path())

    def test_the_sandboxed_run_keeps_one_failure_to_its_case_or_skill(self) -> None:
        # A declaration the engine refuses fails its skill and the next skill
        # still runs; and inspect is told not to end a task on one case's error.
        self.repo.skill("bad", dataset=tier0_dataset("bad"))
        self.repo.skill("good", dataset=tier0_dataset("good"))
        cases = [datasets.Case(id=f"{s}-1", skill=s, prompt="p",
                               skill_should_trigger=True, logs_contain=["x"])
                 for s in ("bad", "good")]
        calls = []

        def build_task(skill, *a, **k):
            if skill == "bad":
                # Words a provider outage is recognised by, as build output has.
                raise engine_prerequisites.PrerequisiteError(
                    "names the answer key; upstream 502 gateway timeout")
            return "task"

        def run_eval(inspect_eval, task, **kwargs):
            calls.append(kwargs)
            return []

        with mock.patch.object(engine_verify, "require"), \
                mock.patch.object(engine_sandbox, "require_provider"), \
                mock.patch.object(engine_verify, "build_task", build_task), \
                mock.patch.object(engine_behavioral, "run_eval", run_eval), \
                contextlib.redirect_stdout(io.StringIO()):
            outcomes = engine_verify.run(["bad", "good"], cases, "mockllm/model", "high")
        bad = [o for o in outcomes if o.skill == "bad"]
        self.assertTrue(bad and bad[0].error.startswith("bad: "), bad)
        self.assertTrue("answer key" in bad[0].error)
        self.assertFalse(bad[0].degraded)
        [good_call] = calls
        self.assertIs(good_call["fail_on_error"], False)

    def test_a_malformed_declaration_fails_only_its_skill_in_the_sandbox(self) -> None:
        # Named so its path carries words a provider outage is recognised by.
        self.repo.skill("upstream-gateway", dataset=tier0_dataset("bad"),
                        machine=json.dumps({"prerequisites": [5]}))
        self.repo.skill("good", dataset=tier0_dataset("good"))
        cases = [datasets.Case(id=f"{s}-1", skill=s, prompt="p",
                               skill_should_trigger=True, logs_contain=["x"])
                 for s in ("upstream-gateway", "good")]
        ran = []
        with mock.patch.object(engine_verify, "require"), \
                mock.patch.object(engine_sandbox, "require_provider"), \
                mock.patch.object(engine_behavioral, "run_eval",
                                  lambda e, task, **k: (ran.append(task.name), [])[1]), \
                _fake_inspect_swe(lambda **kw: _noop_solver()), \
                contextlib.redirect_stdout(io.StringIO()):
            outcomes = engine_verify.run(
                ["upstream-gateway", "good"], cases, "mockllm/model", "high")
        [bad] = [o for o in outcomes if o.skill == "upstream-gateway"]
        self.assertIn("must be a mapping", bad.error)
        self.assertFalse(bad.degraded)
        self.assertEqual(ran, ["claude-code-good"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
