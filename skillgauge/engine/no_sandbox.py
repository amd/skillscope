# Copyright Advanced Micro Devices, Inc.
#
# SPDX-License-Identifier: MIT

"""Real Claude Code, driven as a subprocess, inside inspect's framework.

`inspect_swe` runs the CLI *inside* the sandbox and reaches the model through a
bridge whose proxy is a Linux binary -- which is why it cannot run on Windows at
all. This runs the CLI on the host instead, the way the legacy engine does, and
maps what it did into inspect's messages so the scorers, the judge and the
`.eval` transcript all work unchanged.

The point is fidelity. A skill is written for this harness, so the real harness
runs everywhere and only the isolation differs: `inspect_swe` in a container on
Linux, this on any platform -- and on Windows this is the only option, because
inspect's sandbox layer assumes a POSIX guest whichever agent drives it.

Unsandboxed by construction: the CLI runs on the host, in the sample's own
working directory. That is what the legacy engine already does, so it is not a
regression -- but the report says `sandbox_isolated: false` rather than leaving
a reader to assume otherwise.
"""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import signal
import subprocess
from pathlib import Path
from typing import Callable

from .. import agent as legacy_agent
from .. import harness as harnesses
from .. import usage
from .. import routing as routing_core

# Tool calls and results are reconstructed from the stream, so they need ids
# that are merely unique within a sample rather than meaningful.
_CALL_PREFIX = "cli"

# Where an early stop records why it happened, for a reader downstream. The
# sample carries no inspect limit when this driver stops the run itself -- the
# bound was enforced here, not by inspect -- so without this the report would
# describe a budgeted stop as a run that ended on its own.
STOP_REASON_KEY = "skillgauge_host_stop_reason"

# What `stop_when` returns when the stream reached the CLI's own ending. Named
# rather than spelled inline because the mapper reads it back.
STOP_RESULT = "result"

# The room check: which of the skills this run installed the agent actually
# reported seeing, and which it reported that nobody installed. Two sources fill
# these keys. A harness that announces its skills at session start does it
# through the CLI's `system/init` event. One that does not is asked instead, by
# `Harness.room`, before the case runs. If a harness ever did both, the init
# event is read later in the stream and overwrites the answer from `room`. Only
# this leg can answer -- `claude-code` drives the CLI through `inspect_swe`,
# which surfaces neither -- so these stay unset there and `cli.cmd_routing` says
# the check did not run rather than letting an empty list read as a clean room.
VISIBLE_SKILLS_KEY = "skillgauge_visible_skills"
EXTRA_SKILLS_KEY = "skillgauge_extra_skills"

# The skill's own test suite, which is not part of the skill as anyone installs
# it. Kept out of the staged room: see `install_skill`.
EVAL_FIXTURE_DIRNAME = "evals"


def require_local(harness: harnesses.Harness | None = None) -> None:
    """This driver runs on the host, so settle the sandbox on the host.

    Two cases, and they are not the same question.

    Nobody asked: take `local`. This engine is unsandboxed by construction, so
    there is nothing to decide, and refusing here would have meant a default
    engine that fails under a default sandbox setting -- which it did. A fresh
    install running `skillgauge routing` stopped with "needs
    SKILLGAUGE_SANDBOX=local, not 'docker'", because the two defaults
    contradicted each other and the engine was the one that changed.

    Somebody asked for a container: refuse. Overriding an explicit request
    would answer a different question than the one that was put, and the
    report would name a containment the run never had.

    Exported rather than merely returned, so `describe()` and `for_skill()`
    agree with what actually happened. A report that says `docker` about a run
    on the host filesystem is the failure this whole engine exists to avoid.
    """
    from . import sandbox as sandbox_spec

    asked = sandbox_spec.requested()
    if asked is None:
        os.environ[sandbox_spec.SANDBOX_ENV] = "local"
    elif asked not in sandbox_spec.NOT_ISOLATED:
        raise SystemExit(
            f"error: --engine claude-code-no-sandbox runs the CLI on the host, "
            f"but {sandbox_spec.SANDBOX_ENV}={asked!r} asks for a container. "
            "Unset it to run on the host, or use --engine claude-code for a "
            "sandboxed run of the real harness on Linux."
        )
    (harness or harnesses.get()).require()


async def _workspace() -> str:
    """The directory this sample's files live in."""
    from inspect_ai.util import sandbox
    from inspect_ai.util._sandbox.local import LocalSandboxEnvironment

    return sandbox().as_type(LocalSandboxEnvironment).directory.name


def run_completed(events: list[dict]) -> tuple[bool, str]:
    """Whether the CLI reached the end of the run, and what it said if so.

    Pure, and separated from message construction on purpose: it is the
    distinction the routing mapper depends on -- "the agent reached for no
    skill" against "the agent never ran" -- and the unit suite runs without the
    inspect extra, so a rule only reachable through inspect's message objects
    would have no coverage where it matters.

    A `result` event is the evidence. The CLI emits one when it finishes,
    carrying the closing answer or nothing at all; a stream without one is a
    run that did not get there.
    """
    completed = False
    final = ""
    for event in events:
        if event.get("type") != "result":
            continue
        completed = True
        if isinstance(event.get("result"), str):
            final = event["result"]
    return completed, final


def run_errored(events: list[dict]) -> str | None:
    """What the CLI said when it ended a run it considers failed, if it did.

    The `result` event carries `is_error`, and nothing read it. A run the CLI
    marked failed therefore arrived as an ordinary completion whose answer
    happened to be the failure text, and that text went to the judge as the
    agent's reply. The judge reads it honestly and reports the expectation
    unmet, so a gateway returning 504 is published as the skill having failed
    to say what it was asked to say. Two legs of `moat-cuda-to-rocm` were
    scored that way in one catalogue run, against expectations the agent was
    never given the chance to meet.

    An errored run has no answer to grade, so the caller raises rather than
    grading one. Whether the failure was the provider's or the agent's is a
    separate question, answered downstream by `is_provider_error` off this
    text: both belong in the errors column, only one is an outage.

    Pure, and beside `run_completed` for the same reason it is: the unit suite
    runs without the inspect extra, so a rule reachable only through inspect's
    objects would go untested in CI.

    The last `result` event wins, matching `run_completed`. `None` means no
    result event said so, which includes a stream that carried none at all --
    that is `run_completed`'s question, not this one.
    """
    failure: str | None = None
    for event in events:
        if event.get("type") != "result":
            continue
        if not event.get("is_error"):
            # An explicit False clears a failure an earlier result reported,
            # so a retried run is not held to the attempt it recovered from.
            failure = None
            continue
        text = event.get("result")
        failure = text.strip() if isinstance(text, str) and text.strip() else "no detail given"
    return failure


def events_to_messages(events: list[dict], prompt: str) -> tuple[list, str]:
    """Turn the CLI's stream into inspect messages, and the final answer.

    The scorers read tool calls to see what the agent did and assistant text to
    see what it told the user, so both have to survive the crossing. Reusing
    the legacy walk keeps one parser for one stream format.
    """
    from inspect_ai.model import ChatMessageAssistant, ChatMessageTool
    from inspect_ai.tool import ToolCall

    tool_uses: list[tuple[str, str]] = []
    tool_results: list[str] = []
    for event in events:
        legacy_agent._walk(event, tool_uses, tool_results)

    messages: list = []
    for index, (name, arguments) in enumerate(tool_uses):
        call_id = f"{_CALL_PREFIX}-{index}"
        try:
            parsed = json.loads(arguments)
        except json.JSONDecodeError:
            parsed = {"raw": arguments}
        messages.append(
            ChatMessageAssistant(
                content="",
                tool_calls=[
                    ToolCall(id=call_id, function=name, arguments=parsed)
                ],
            )
        )
        if index < len(tool_results):
            messages.append(
                ChatMessageTool(
                    content=tool_results[index],
                    tool_call_id=call_id,
                    function=name,
                )
            )

    completed, final = run_completed(events)

    # Recorded even when empty, which is the point. A run that finished
    # without a tool call and without a closing sentence is a routing result:
    # the agent reached for no skill. Appending nothing made it
    # indistinguishable from a CLI that never ran, and the routing mapper --
    # which has to tell those apart, and cannot do it from an empty message
    # list -- graded two such cases as infrastructure failures where the
    # legacy engine graded them `correct_trigger` and `true_negative`.
    #
    # The placeholder matches what `state.output` has always used for the same
    # case; only the message list was inconsistent with it.
    if completed or final:
        messages.append(ChatMessageAssistant(content=final or "(no final message)"))
    return messages, final


async def _terminate(proc) -> None:
    """Kill the CLI and everything it started.

    The CLI spawns helpers, and killing only the process we launched leaves
    them running against the same budget the stop was meant to protect. The
    legacy engine learned this and kills the whole group; this is that, in
    asyncio's vocabulary. Spawned into its own session/group precisely so this
    one signal can reach all of it.
    """
    if proc.returncode is not None:
        return
    try:
        if os.name == "nt":
            # No process groups to signal; the tree walk is taskkill's job.
            killer = await asyncio.create_subprocess_exec(
                "taskkill", "/F", "/T", "/PID", str(proc.pid),
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
            await killer.wait()
        else:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
    except (OSError, ProcessLookupError):
        pass
    try:
        proc.kill()
    except (OSError, ProcessLookupError):
        pass
    try:
        await asyncio.wait_for(proc.wait(), timeout=15)
    except (asyncio.TimeoutError, ProcessLookupError):
        pass


def _subprocess_concurrency():
    """inspect's own subprocess limiter, so this driver stays inside its budget.

    Reached by name: `concurrency()` is keyed, so asking for "subprocesses"
    joins the same semaphore `inspect_ai.util.subprocess` uses rather than
    opening a second, unaccounted pool beside it. The size only matters to
    whoever creates it first, and inspect normally has by the time a solver
    runs. Defended anyway -- the limit is private, and a driver that refused to
    run because an internal name moved would be worse than one that ran
    unlimited.
    """
    import contextlib

    from inspect_ai.util import concurrency

    try:
        from inspect_ai.util._subprocess import max_subprocesses_context_var

        limit = max_subprocesses_context_var.get()
    except Exception:  # pragma: no cover -- upstream internals moved
        return contextlib.nullcontext()
    return concurrency("subprocesses", limit, resizable=True)


async def _stream_until(
    cmd: list[str],
    prompt: str,
    workspace: str,
    env: dict,
    stop_when: Callable[[dict], str | None],
    normalize: Callable[[dict], list[dict]] | None = None,
) -> tuple[list[dict], str | None, int | None, str]:
    """Run the CLI, reading its stream, and stop the moment `stop_when` says to.

    `normalize` turns each event the CLI prints into the canonical events the
    rest of the engine reads (see `harness.Harness.normalize`). The stop rule
    sees the canonical events, never the raw ones, so one rule serves every
    harness. Left `None`, events pass through as they came.

    The reason this exists rather than `inspect_ai.util.subprocess`: that call
    returns once the process has exited, so nothing it gives back can arrive in
    time to end the run early. For a behavioral case that is exactly right --
    the skill has to finish for the scorers to have anything to read. For a
    routing case it means the agent answers the question on its first tool call
    and then does the entire job anyway, unwatched and paid for. Measured over
    one 67-case room, 152 of this leg's 220 tool calls happened after the
    decision it was being asked for.

    So: read the stream line by line, hand each event to the caller's rule, and
    kill the process group the first time it says stop. That is what the legacy
    engine does, and this leg replaces the legacy engine.
    """
    spawn: dict = {}
    if os.name == "nt":
        spawn["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
    else:
        spawn["start_new_session"] = True

    proc = await asyncio.create_subprocess_exec(
        *cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        cwd=workspace,
        env=env,
        **spawn,
    )

    errors: list[str] = []

    async def _drain_stderr() -> None:
        # Drained concurrently, not at the end: a full stderr pipe blocks the
        # CLI, and a CLI blocked on a pipe nobody is reading never reaches the
        # decision this function is waiting for.
        try:
            while True:
                line = await proc.stderr.readline()
                if not line:
                    return
                errors.append(line.decode("utf-8", "replace"))
        except (asyncio.CancelledError, ValueError):
            return

    stderr_task = asyncio.create_task(_drain_stderr())

    events: list[dict] = []
    stop_reason: str | None = None
    try:
        proc.stdin.write(prompt.encode("utf-8"))
        await proc.stdin.drain()
        proc.stdin.close()
    except (BrokenPipeError, ConnectionResetError, OSError):
        # The CLI rejected the prompt or died early. Whatever it managed to
        # say is read below and reported the same way as any other short run.
        pass

    try:
        while True:
            raw = await proc.stdout.readline()
            if not raw:
                break
            line = raw.decode("utf-8", "replace").strip()
            if not line:
                continue
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            for canonical in normalize(event) if normalize else [event]:
                events.append(canonical)
                stop_reason = stop_when(canonical)
                if stop_reason is not None:
                    break
            if stop_reason is not None:
                break
    finally:
        await _terminate(proc)
        stderr_task.cancel()
        try:
            await stderr_task
        except (asyncio.CancelledError, Exception):
            pass

    return events, stop_reason, proc.returncode, "".join(errors)


def install_skill(
    skill_dir: Path, workspace: str, skills_dir: str | None = None
) -> None:
    """Put the skill where the real harness looks for it.

    `<skills_dir>/<name>` inside the workspace, which for Claude Code is
    `.claude/skills/<name>` inside a directory the CLI is given with
    `--add-dir`, and what `inspect_swe` does via its own `skills=` argument.
    Another harness names its own directory. Staging is the driver's job, and
    this driver is the one that has to do it by hand: skip it and the agent
    runs with no skill at all, answering from the prompt and scoring like it --
    which looks like a bad skill rather than a missing one.

    Everything except the skill's own test suite. This used to copy the
    directory wholesale, which put `evals/evals.json` inside the room the agent
    is being asked to choose from -- a file pairing each prompt with
    `skill_should_trigger`, and with the `expected_behavior` a behavioral case
    is graded against. The answer key, in the room.

    No agent has been observed opening it: every case in a 67-case run was
    checked and none touched it. But a user installing this skill does not
    receive its tests, so the room was not the room it claimed to model, and
    the sandboxed leg never had them -- so the two legs whose agreement the
    legacy retirement rests on were choosing from different rooms.

    Nothing depends on them being here. Workspace fixtures under `evals/files`
    are read from the skill directory on disk and seeded into the *workspace*,
    which is a different path.
    """
    dest = Path(workspace) / (skills_dir or harnesses.get().skills_dir) / skill_dir.name
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(
        skill_dir,
        dest,
        dirs_exist_ok=True,
        ignore=shutil.ignore_patterns(EVAL_FIXTURE_DIRNAME),
    )


def _record_room(state, event: dict, room_names: list[str] | None) -> None:
    """Record the room check off one stream event, if it is the init one.

    The CLI announces at session init which skills it registered. Comparing
    that against what this run installed is the only direct evidence that the
    agent was asked the question in the room the report describes -- everything
    else infers the room from how the agent behaved in it.

    Written to the sample store rather than returned, because the init event
    arrives in the middle of a stream whose other events are already being
    folded into messages, and `engine/routing.py:_outcomes` reads the sample
    rather than the stream.
    """
    if not room_names:
        return
    visible = routing_core.init_skills(event, room_names)
    if visible is None:
        return
    state.store.set(VISIBLE_SKILLS_KEY, visible)
    state.store.set(EXTRA_SKILLS_KEY, routing_core.init_extra_skills(event, room_names))


def behavioral_solver_factory(
    model: str | None,
    effort: str | None,
    harness: harnesses.Harness | None = None,
    config_dir: Path | None = None,
    install: bool = True,
):
    """The `solver_factory` the behavioral leg is run with on this engine.

    `behavioral.build_task` calls it per skill with the skill's directory and
    the env its prerequisites produced; both go to the solver, the env as
    `extra_env` so it reaches this skill's agent and no other. `harness` is the
    agent the run was asked for, Claude Code when none is named. `config_dir`
    and `install` go to `harness_solver` as they are: `install` False is the
    baseline half of a staleness run, which still gets the prerequisites, so
    the skill is the only thing the two halves differ by.
    """
    chosen = harness or harnesses.get(harnesses.DEFAULT)

    def factory(skill_dir: Path, env: dict[str, str]):
        return harness_solver(
            chosen,
            model,
            effort,
            skill_dir,
            config_dir,
            install=install,
            extra_env=env,
        )

    return factory


def harness_solver(
    harness: harnesses.Harness,
    model: str | None,
    effort: str | None,
    skill_dir: Path,
    config_dir: Path | None = None,
    extra_flags: list[str] | None = None,
    stop_when_factory: Callable[[], Callable[[dict], str | None]] | None = None,
    room_names: list[str] | None = None,
    install: bool = True,
    extra_env: dict[str, str] | None = None,
):
    """Solver: install the skill, run the real CLI once, record what it did.

    `harness` is the agent that runs the case. It decides where the skill is
    staged, the command line and environment of the process, and how its output
    is translated into the canonical events everything below reads; this driver
    owns the rest, and owns it once for every harness. `claude_code_no_sandbox`
    is this with Claude Code, which is what every caller used before there was
    a choice.

    `extra_env` is set for the CLI on top of this process's environment: what
    the skill's prerequisites need the agent to see (`prerequisites.on_host`).
    Passed here rather than written into ``os.environ``, so it reaches this
    skill's agent and nothing else. What the harness itself sets still wins
    over it, so a prerequisite cannot undo the config-dir isolation.

    `extra_flags` are the CLI's own controls -- `--max-budget-usd` and
    `--no-session-persistence` -- built by `routing.host_cost_flags`, which
    probes `--help` first: an older build rejects an unknown flag and every
    case fails identically, which reads as a routing collapse rather than a
    flag problem.

    Supplied by the routing caller only. A behavioral case has no per-case
    spend cap to pass, and it is graded on what the agent *produced*, so
    nothing here should shorten it. Its sessions do land in the runner's own
    config dir, because that leg passes no `config_dir` -- see the note there.

    `config_dir` redirects the CLI away from the runner's own `~/.claude`, the
    way the legacy engine does. Optional because a behavioral case installs one
    skill and grades what the agent produced, so a stray user-level skill is at
    worst noise. A routing case grades *which* skill fired, and a stray one
    joins the room for every case -- so that caller passes it and refuses to
    run without it.

    `stop_when_factory` builds the rule that decides, per stream event, whether
    the run has answered the question being asked of it. Opt-in because the two
    callers want opposite things from the same CLI: a behavioral case is graded
    on what the skill *produced*, so it has to run to the end, and passing a
    rule here would cut the work being measured. A routing case is graded on
    which skill fired, and everything after that is paid for and unread. Left
    `None`, this runs through `inspect_ai.util.subprocess` exactly as before.

    `install` is what separates a graded run from its baseline. False stages
    nothing, so the agent meets the prompt with no skill at all -- the failure
    `install_skill` exists to prevent, asked for on purpose and labelled as
    such by the caller. `skillgauge staleness` runs both and compares them;
    nothing else should pass False.

    A factory rather than the rule itself because the solver is built once and
    run for every sample, while a budget counts *per case*. Handed a single
    rule, its tally would carry from one case into the next and the room would
    run out of budget partway through -- which has happened here before, and
    reads as a skill that stopped triggering rather than a counter that never
    reset.
    """
    from inspect_ai.model import ModelOutput
    from inspect_ai.solver import solver

    @solver
    def _harness_solver():
        async def solve(state, generate):
            from inspect_ai.util import subprocess as sandbox_subprocess

            workspace = await _workspace()
            if install:
                install_skill(skill_dir, workspace, harness.skills_dir)
            prompt = state.input_text

            spec = harnesses.RunSpec(
                workspace=workspace,
                prompt=prompt,
                model=model,
                effort=effort,
                config_dir=str(config_dir) if config_dir is not None else None,
                extra_flags=tuple(extra_flags or ()),
            )
            # Started on the host, so the executable is looked up here and the
            # runner's environment goes under what the harness sets. The
            # skill's prerequisites go between the two: over the runner's
            # environment, under the harness's own settings and isolation.
            # `host_env` already holds `env(spec)`; it is applied again last
            # so that it wins over `extra_env`, not because it was missing.
            cmd = harness.host_command(spec)
            env = {
                **harness.host_env(spec),
                **(extra_env or {}),
                **harness.env(spec),
            }
            # Closed either way: a CLI that is not given its prompt on stdin
            # can still sit waiting on it.
            stdin_text = prompt if harness.prompt_on_stdin else ""
            # One per case, not one per run: it may remember what it has read,
            # and the next case must not inherit that.
            normalize = harness.normalizer()

            if room_names:
                # A harness that does not announce its skills at session start
                # can still be asked what a session here would load, once per
                # case and without a model call. Off the event loop: it blocks.
                async with _subprocess_concurrency():
                    listed = await asyncio.to_thread(harness.room, workspace, env)
                if listed is not None:
                    seen = {name.lower() for name in listed}
                    known = {name.lower() for name in room_names}
                    state.store.set(
                        VISIBLE_SKILLS_KEY,
                        [name for name in room_names if name.lower() in seen],
                    )
                    state.store.set(
                        EXTRA_SKILLS_KEY,
                        [name for name in listed if name.lower() not in known],
                    )

            events: list[dict] = []
            if stop_when_factory is None:
                result = await sandbox_subprocess(
                    cmd, input=stdin_text, cwd=workspace, env=env,
                )
                returncode, stderr = result.returncode, result.stderr or ""
                for line in (result.stdout or "").splitlines():
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        events.extend(normalize(json.loads(line)))
                    except json.JSONDecodeError:
                        continue
            else:
                async with _subprocess_concurrency():
                    events, stop_reason, returncode, stderr = await _stream_until(
                        cmd, stdin_text, workspace, env, stop_when_factory(),
                        normalize,
                    )
                # Recorded whatever it was, including `None` for a stream that
                # ended on its own. A stop this driver performed leaves no
                # inspect limit behind, so this is the only trace of it.
                if stop_reason is not None and stop_reason != STOP_RESULT:
                    state.store.set(STOP_REASON_KEY, stop_reason)

            if not events:
                raise RuntimeError(
                    f"{harness.binary} produced no parseable stream-json output "
                    f"(exit {returncode}). stderr: {stderr[:300]}"
                )

            for event in events:
                usage.record_stream_event(event)
                _record_room(state, event, room_names)

            # After the usage walk, because a run that failed still spent the
            # tokens it spent and the budget has to see them.
            if (failure := run_errored(events)) is not None:
                raise RuntimeError(
                    f"{harness.binary} reported a failed run: {failure}"
                )

            messages, final = events_to_messages(events, prompt)
            state.messages.extend(messages)
            state.output = ModelOutput.from_content(
                model=model or harness.binary,
                content=final or "(no final message)",
            )
            return state

        return solve

    return _harness_solver()


def claude_code_no_sandbox(
    model: str | None,
    effort: str | None,
    skill_dir: Path,
    config_dir: Path | None = None,
    extra_flags: list[str] | None = None,
    stop_when_factory: Callable[[], Callable[[dict], str | None]] | None = None,
    room_names: list[str] | None = None,
    install: bool = True,
    extra_env: dict[str, str] | None = None,
):
    """`harness_solver` with Claude Code, the harness every caller has used."""
    return harness_solver(
        harnesses.get("claude-code"),
        model,
        effort,
        skill_dir,
        config_dir,
        extra_flags,
        stop_when_factory,
        room_names,
        install,
        extra_env,
    )
