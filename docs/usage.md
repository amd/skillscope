<!--
Copyright Advanced Micro Devices, Inc.

SPDX-License-Identifier: MIT
-->

# Using skillscope

Everything the [README](../README.md) leaves out: what each check asserts, every
CLI flag, and every workflow input. For writing a skill's dataset, see
[authoring-evals.md](authoring-evals.md).

## Contents

* [evals.json](#evalsjson)
* [Configuring the repo under test](#configuring-the-repo-under-test)
* [What the structural check asserts](#what-the-structural-check-asserts)
* [What a run records](#what-a-run-records)
* [References](#references)
* [Routing, and the bar it is held to](#routing-and-the-bar-it-is-held-to)
* [Hardware a skill needs](#hardware-a-skill-needs)
* [Is the skill still earning its place?](#is-the-skill-still-earning-its-place)
* [In CI: one job](#in-ci-one-job)
* [In CI: the full pipeline](#in-ci-the-full-pipeline)
* [Versions](#versions)
* [Hand tools](#hand-tools)

## evals.json

Every skill ships one dataset at `<skill>/evals/evals.json`. A prompt alone
grades routing; add expectations and it also runs end to end. How to write one
is in [authoring-evals.md](authoring-evals.md).

By default a skill needs three evaluations that expect it to fire and two that
expect it not to, and a skill with no dataset at all fails the structural
check. That is the bar a new catalogue should hold, and it is the wrong bar for
an existing one: a repo adopting skillscope over fifty skills written before it
cannot write two hundred and fifty prompts before its first green run, and the
alternative it reaches for is to not run the checks. `--min-positive` and
`--min-negative` lower the bar so the folder, frontmatter and reference checks
can start working immediately, and get raised as the datasets land. Zero for
both turns the dataset requirement off; a skill that ships a dataset anyway is
still read against whatever the bar is.

**Where that bar may be set is the point.** It is a flag, so under CI it is a
line in the workflow, which is a path a repo can put behind branch protection
and code owners. There is no file in the repo under test, none inside a skill,
and no environment variable the CLI will read. The bar a skill is measured
against is not the skill author's to set: were it a file beside the skill, the
same pull request that adds a thin dataset could lower the number it is judged
by, and a reviewer would have to notice the second change to understand the
first. The applied bar is printed at the top of every structural run, passing
or failing, so a report always says what it was holding skills to.

## Configuring the repo under test

There is no config file. Everything about your repo is a CLI flag, or the same
thing as a workflow input. A repo that runs these evals already has a workflow
saying when to run them and with which credentials; putting the other half of
that decision in a file at the repo root means two places to read and two
places to disagree.

| Flag | Workflow input | Default | What it decides |
| --- | --- | --- | --- |
| `--skills-dir` | `skill_globs` | the directory you are in | Globs naming the directories that *are* skills, relative to the repo root. A skill is a directory with a `SKILL.md`, and its directory name is its identity. A repo that keeps its skills together passes `skills/*`. |
| `--routing-room` | `routing_room` | `--skill` if given, else the only skill, if there is one | The skills a routing run installs side by side. `all` means every skill with a dataset, `none` means no routing run, and blank means `--skill` is the room, a repo with one skill runs that skill, and a repo with several and no `--skill` has to choose. |
| `--infra-paths` | `infra_paths` | none | Paths that change the harness rather than one skill, so touching one re-runs every skill instead of guessing at the blast radius. Your own workflow file belongs here. |
| `--docs` | `doc_globs` | none | Markdown outside the skills whose references should be checked too: a README, a docs tree. The skills themselves are always checked. |
| `--exclude-url` | `excluded_urls` | none | Regexes matching URLs the external reference check leaves alone. For hosts that are auth-gated or that answer a runner's IP with a 403. |
| `--skill-files` | `skill_files` | none | Files every skill must ship beside its `SKILL.md`, such as a governance card. |
| `--skill-sections` | `skill_sections` | none | `##` headings each of those markdown files must have something under, such as `Description,Owner,License`. |
| `--min-positive` | `min_positive` | `3` | Evaluations a skill needs with `skill_should_trigger: true`. |
| `--min-negative` | `min_negative` | `2` | Evaluations it needs with `skill_should_trigger: false`. Zero for both means a skill need not ship a dataset at all. |
| `--behavior-runner` | `behavior_runner` | `["ubuntu-latest"]` | `runs-on` labels for a behavioral leg. |
| `--behavior-os` | `behavior_os` | `Linux` | Platforms a skill runs on when its `machine.yml` does not narrow them. |
| `--scoped-runner` | `scoped_runner` | reuses `behavior_runner` | Base labels for a leg whose skill asks for hardware labels. |
| `--scoped-gate` | `scoped_gate` | none | Pull-request label required before those legs run. |
| `--scoped-environment` | `scoped_environment` | none | GitHub environment holding their credentials. |

Beyond those, the graded commands take `--skill` and `--only` to narrow a run to
some skills or some case ids, `--no-extended` to skip a skill's optional
`extended_evals.json`, `--model` and `--effort` to choose what grades it,
`--output` and `--summary` to place the reports, and `--timeout` to bound the
whole command. Routing adds `--jobs`, `--case-timeout`, `--max-tool-calls`,
`--max-budget-usd`, `--keep-logs`, and `--min-accuracy`. `--help` is the
authority on all of them.

### Making `--max-budget-usd` bind on `claude-code`

The two engines enforce the spend cap differently, and only one of them works
out of the box.

`claude-code-no-sandbox` hands `--max-budget-usd` to the `claude` CLI, which
knows what it bills and stops by itself. `claude-code` cannot: `inspect_swe`
builds its command line from a closed set of arguments and takes no
passthrough ([inspect_swe#178][swe178]), so that leg uses inspect's own
per-sample `cost_limit` instead — and inspect computes a cost only when its
model registry knows the rate. **It ships no rates for any model.**

So without rates that leg simply runs without a spend cap: skillscope withholds
the limit rather than passing one, because inspect validates `cost_limit` up
front and would refuse the whole run. `meta.max_budget_can_bind` reports which
happened.

`SKILLSCOPE_MODEL_PRICING` is how. Point it at a JSON file — or pass the JSON
directly — mapping each model to its rates in **dollars per million tokens**:

```json
{
  "opus": {"input": 5.0, "output": 25.0, "cache_read": 0.5, "cache_write": 6.25}
}
```

Keys may be skillscope aliases (`opus`) or inspect model strings;
`cache_read` and `cache_write` default to `0`. A malformed table fails the
command in the preflight rather than one sample into a graded run.

skillscope deliberately ships no price list of its own. Rates change without
notice and differ by contract, and a stale table would hold a run to a number
nobody agreed while the report claimed the budget was enforced — worse than no
cap at all. Whatever you configure is recorded in the report as
`meta.max_budget_pricing`, beside `max_budget_can_bind`, so a reader can tell a
cap backed by your figures from one that cannot fire.

[swe178]: https://github.com/meridianlabs-ai/inspect_swe/issues/178

### Where the skills are

Every path in the table is relative to the repository root, which is the only
base a workflow input, a line of `git diff --name-only`, and a root-relative
markdown link can all agree on. `skills/*` in a workflow means the same thing
wherever its runner happens to have started.

The one thing measured from somewhere else is `--skills-dir` when you do not
pass it: then it is every directory in the one you ran the command from.
Standing in a tree of skills and typing `skillscope structural` can only mean
these ones, and a repo that keeps them a level down works with a `cd` rather
than a flag. Under CI the two bases coincide, because the action runs from
the repo root — so a run with no `--skills-dir` grades the directories at the
root, and a repo whose skills live anywhere else names them.

Either way it looks one level down and no further. Searching a whole tree for
every `SKILL.md` finds vendored copies, fixtures, and a contributor's local
install, and each of those silently changes a routing score.

### Who a skill competes against is listed, not inferred

`routing_room` is the one input with no useful default, because the answer is
what the score *means*. Install every skill on disk and a work-in-progress
directory drops everyone's number; install only the skill under review and it
wins every prompt by walkover. A skill you leave off the list still gets its
dataset checked and its behavioral cases run — it just does not move anybody's
routing score. Listing them also makes the change visible: a skill joining or
leaving the room moves every other skill's number, and that deserves a diff.

A repo with one skill has no such choice, so leave `routing_room` blank and
its only skill is the room. The score is then the half of the question that can
be answered alone — does the skill fire on its own prompts, and does it stay
quiet on its near misses and the shared negatives — and it stops meaning that
the moment a second skill shows up, at which point the flag becomes required
again rather than quietly picking a room for you. Naming skills with `--skill`
and leaving `--routing-room` off is still a listing, not a guess: those skills
are the room. The workflow input has no `--skill`, so a repo with several still
has to choose. To turn routing off instead, say so: `routing_room: none`.

## What the structural check asserts

The Agent Skills format is small — a folder, a `SKILL.md`, and a frontmatter
block naming the skill and saying when to use it — and every part of it fails
quietly. A `name` that disagrees with the folder makes the dataset, the routing
verdict, and the report about a skill that does not exist. A missing
`description` leaves an agent nothing to match a prompt against. Frontmatter
that is not valid YAML stops the file loading at all, and what you see is an
agent that simply never uses the skill. So every `SKILL.md` is read first:

| What | Bar | Check |
| --- | --- | --- |
| the file | opens | `skill.file_readable` |
| frontmatter | opens the file, is valid YAML, and is a mapping | `skill.frontmatter_present`, `skill.frontmatter_valid`, `skill.frontmatter_mapping` |
| `name` | non-empty, at most 64 characters, lowercase-with-hyphens, free of `anthropic` and `claude`, and equal to the folder name | `skill.name_present`, `skill.name_length`, `skill.name_pattern`, `skill.name_not_reserved`, `skill.name_matches_folder` |
| `description` | non-empty, at most 1024 characters | `skill.description_present`, `skill.description_length` |
| body | at most 500 lines — past that it is reference material, and an agent reads it in full every time the skill loads | `skill.body_length` |

The third column is the name the run records the answer under. Every check has
one, and the full list is `CHECKS` in [`skillscope/checks.py`](../skillscope/checks.py)
— see [what a run records](#what-a-run-records).

A directory that holds no `SKILL.md` is simply not a skill, and is passed over
without a word. Matching *no* skill at all is the case that is reported, since
a run that graded nothing and called itself green is the one way this harness
can lie about a repo; a run given `--docs` is exempt, having been asked to
check a repo's own prose.

Whatever else your repo asks of a skill is policy rather than format, so it is
configuration:

```yaml
skill_files: skill-card.md
skill_sections: Description,Owner,License
```

No manifest is read. Which skills a repo publishes, and where it lists them, is
that repo's business — a harness with an opinion about it would be a second
place to update every time a skill ships.

## What a run records

Every structural run writes one JSON file, to
`.skillscope/runs/structural-<timestamp>.json` by default, the same place and
the same way routing and behavioral write theirs. `--output` puts it somewhere
else; `--summary` writes the markdown half, and defaults to
`$GITHUB_STEP_SUMMARY` when that is set. A passing run writes one too — a run
that found nothing is still a run that checked something, and a record only
kept when it fails cannot be compared against the run before it.

If the report cannot be written — a read-only repo root, an unwritable
`--summary` or `$GITHUB_STEP_SUMMARY` — the run says so on stderr and carries
on:

```
[evals] could not write the JSON report to /repo/.skillscope/runs/structural-….json: [Errno 13] Permission denied
```

The same holds for a stdout that stops taking writes — a reader that closed the
pipe, a device with no room, an `fd 1` closed before the process started. On a
run that found something, the findings still reach stderr and the exit code is
still 1. A run that found *nothing* has already printed its `[evals] OK:` lines
by then, and ends the way it always has, which on `origin/main` is a traceback
from the interpreter's own flush; that is unchanged here.

A gate that *passes* leaves stdout exactly as it found it, so the graded report
behind it — written strictly, because by then the run has been paid for — still
fails loudly rather than vanishing. A gate that stops the run retires stdout,
because nothing follows it.

The findings are the point, and the record is how they are kept. This is
the one place `structural` and the gate print something the same commands
printed nothing of before they wrote a report at all. The exit code is
unchanged, and so is every other line. The graded commands behave differently
on purpose: by the time they write, a run has been paid for, so a failed write
stops them rather than passing quietly.

One record per thing a check found, under `cases` — the same key routing,
behavioral and staleness put their per-item list under, so a reader finds it in
the same place whichever mode wrote the file.

The counts are not comparable across modes, and `totals` is where to read them
rather than the length of that list. A graded case is one prompt put to an
agent; one of these is one check against one skill, and a repo of eighteen
skills has four hundred of them. `totals.records`, `totals.checks_recorded` and
`totals.checks_known` each name what they counted.

```json
{
  "check": "skill.description_present",
  "skill": "serving-llms-on-epyc",
  "status": "failed",
  "message": "serving-llms-on-epyc/SKILL.md: frontmatter `description` is missing, ...",
  "file": "serving-llms-on-epyc/SKILL.md",
  "line": null
}
```

Three statuses, and the third is the one that matters:

| Status | Means |
| --- | --- |
| `passed` | the check ran and found nothing wrong |
| `failed` | the check ran and found something. The run exits 1 on any of these, and the sentence is the one stderr has always printed |
| `incomplete` | the check got no answer, which is not the same as finding nothing. See below |

`incomplete` exists because without it those cases look exactly like a pass,
which is the one way a green run can lie. A check is recorded that way
wherever this harness skipped it rather than answered it:

| What happened | What goes unanswered |
| --- | --- |
| `SKILL.md` will not open | every other check for that skill, including the files this repo requires beside it. Those are read from the folder and could be checked; this harness gives up on the skill instead, and the record says so rather than guessing ([#53](https://github.com/amd/skillscope/issues/53)) |
| frontmatter will not parse, or is not a mapping | everything the frontmatter was going to answer. The checks *before* the one that failed are recorded as passed: a block has to be found before it can be parsed |
| no `name` in the frontmatter | the four checks about that name's length, shape, reserved words and folder |
| a required file is missing | whether it can be read, and the sections in it |
| a required file will not open | the sections in it |
| a required file is not markdown | whether it can be read, and its sections. A `##` heading is a markdown thing, a `.txt` card declares none, and looking for one is the only reason this harness opens a required file |
| this repo names `skill_files` but no `skill_sections` | `skill.required_file_readable`, recorded once repo-wide. The file is looked for but never opened |
| the dataset is not valid JSON | the schema, every case's `workspace`, and the repo-wide id check. There was no document to ask |
| the dataset's top level is not an object, or `evaluations` holds something that is not an array | every case's `workspace`, and the repo-wide id check. Content is there and none of it was read. The schema is *not* withdrawn: the complaint beside this is the schema's answer |
| an evaluation did not match the schema **and was dropped** | every case's `workspace`, and the repo-wide id check. The entry was discarded before its `workspace` and its `id` were read |
| any dataset in the repo was not read in full | `dataset.case_ids_unique`. Ids are pooled repo-wide, so a corpus missing one file cannot say an id in it is used once |
| `evals/machine.yml` will not parse | the prerequisites declared in it |
| a markdown file will not open | the reference checks over it, and the external URL check: the URLs written in a file nobody opened were never fetched either |
| a heading anchor points into a markdown file that is not there | that anchor. The broken link is its own finding; whether the heading exists is a separate question with no file to ask it of. A fragment on anything but markdown — a `.png`, a directory — withdraws nothing, because no heading is ever looked for there |
| a heading anchor points into a file that will not open | that anchor. The link is not broken, but which headings the target declares is unknown |
| `--skills-dir` matched no skill, and `--docs` was given | `repo.skills_found`. A repo gating on its own prose is a real run, so this is not a failure, but nor did it find a skill |
| this repo set no `skill_files` or `skill_sections` | those checks, recorded once repo-wide rather than under every skill |
| `--min-positive` and `--min-negative` are both zero | `dataset.present` and the two `tier0` checks, recorded once repo-wide. A skill need not ship a dataset, so one without it is not a finding. The skills that do ship one are still recorded |
| a skill ships no dataset, with the bar on | that skill's two `tier0` counts. There is nothing to count |
| `--external` was not passed | every external URL |
| `--external` was passed and `--exclude-url` excluded some or all of the URLs | every external URL. "Every external URL answered" is a claim about all of them, and an excluded one was never asked. The record names the ones that went unasked |
| `--external` was passed and the offline checks failed | every external URL. The run is going to exit 1 on what is already found, so it does not pay for a network sweep first |

A dataset that offers no evaluations at all — an empty `evaluations` array, or no
such key — withdraws nothing. Nought offered and nought parsed is the whole of
the file, so the checks over a corpus can still answer for the rest of it. Nor
does a complaint that costs no evaluation, such as a stray top-level key: every
case is still read and every `workspace` still looked at.

Nothing here carries a severity: skillscope is a gate, a check passes or it
does not, and a severity scale invites arguing about the threshold instead of
fixing the finding.

Two runs are compared on `check` and `skill`, which is what the names are for.
A pair can carry more than one record where a check finds more than one thing
about a skill — two broken links, two missing required files — so compare the
set of records under a pair rather than assuming there is one.

Three checks are absent from a gate's report rather than recorded in it:
`repo.skills_found`, `dataset.case_ids_unique` and `reference.external_url`. The
first two are assertions about the whole repository, and a gate reads only the
skills the run is about to install; a duplicate id *within* that scope is still
reported. The third is absent because the gate never fetches: `--external` is a
flag on `skillscope structural`, and the gate makes the offline checks only.

### The gate writes one too

`routing`, `behavioral` and `staleness` each run the structural checks before
they spend anything, and that gate records what it checked — otherwise a run
stopped at the turnstile leaves prose on stderr and nothing else.

Its report goes to `.skillscope/runs/gate-structural-<timestamp>.json`, and the
name is the point. **The gate is scoped**: it reads only the skills that run is
about to install, not the repo. A consumer globbing `structural-*.json` for a
repo-wide trend must not pick up a two-skill report, or every skill outside the
room reads as having lost its checks. `meta` says so as well — `scoped`, `gate`,
`command`, and the `skills` the run covered.

`--output` names the routing or behavioral report on those commands, so the gate
does not take it. The markdown reaches `$GITHUB_STEP_SUMMARY` only when the gate
stopped the run, because that is when nothing else will fill it.

## References

A skill is prose an agent reads and then acts on. A link to a reference file
that was renamed, or an anchor into a section that was retitled, is not
cosmetic: the agent follows it, finds nothing, and improvises. So the structural
check reads every markdown file under every skill — plus whatever `doc_globs`
names — and resolves what it finds.

| Check | What it reads | When |
| --- | --- | --- |
| internal | relative paths, root-relative paths, and heading anchors, against the files on disk | always, and a paid run waits on it |
| external | every `http(s)` URL, fetched | only with `--external`, or the `external_references` job |

The split is by failure mode, not by effort. The internal half is deterministic
and offline, so it can gate a merge and a token spend without ever being wrong
for a reason of its own. The external half fetches other people's servers,
which fail for reasons that have nothing to do with the change under review: a
rate limit, a runner IP a host blocks, DNS having a bad minute. It runs as its
own job that the aggregate result ignores, so link rot is visible without a bad
minute somewhere else holding up a merge. Point a schedule at the workflow to
catch rot in markdown nobody is editing.

A 2xx answer is reachable, and so is a 429 — that is a host saying "you again",
which is a fact about the run rather than the link. `HEAD` is asked first and
asked again as a `GET` whenever it does not come back with one, since plenty of
hosts refuse the method or ignore it. Hosts are fetched from in parallel, one
request at a time each: a checker that opens twenty connections to the same
documentation site gets itself throttled, and a throttled request is
indistinguishable from link rot.

Links inside fenced code blocks, inline code spans, and HTML comments are left
alone — those are illustrations of links rather than promises.

## Routing, and the bar it is held to

`--min-accuracy` / `min_accuracy` defaults to `1`: every graded routing case has
to land on the right skill, the same way every behavioral expectation has to
hold. A routing miss is a defect and not a statistic — a description that fires
on its neighbour's prompt makes that neighbour worse — so it turns the run red
rather than sitting in a summary nobody reads.

Loosening it is a one-line diff. `0` reports the score without gating on it,
which is where a repo that has never measured its prompts should start; anything
in between holds a bar short of perfect. The bar is over the cases that were
*graded*: a case whose own run errored counts towards neither side of it,
because a timeout says nothing about routing. No value turns off the
infrastructure checks — a run where nothing was graded, or where no skill
activated anywhere, fails at any bar, since those numbers are an artifact
rather than a result.

Two failure modes are worth knowing before reading a report. A routing case that
ends without the agent either activating a skill or answering is reported as an
**error** rather than a missed trigger. And if the runner has its own skills
installed (usually `~/.claude/skills`), they join the room for every case and
the report says so — set one of the harness's own credential variables
(`ANTHROPIC_API_KEY` or `ANTHROPIC_AUTH_TOKEN` for Claude Code,
`COPILOT_GITHUB_TOKEN`, `GH_TOKEN` or `GITHUB_TOKEN` for Copilot CLI) so the
run can use an isolated config dir.

## Hardware a skill needs

A skill that cannot run on the everyday runners says so in
`evals/machine.yml`
([authoring-evals.md](authoring-evals.md#evalsmachineyml)). Those labels are
added to `scoped_runner`, and asking for any of them is what makes a leg
*scoped*: it lands on the pool your workflow rations with `scoped_gate` and
pays for out of `scoped_environment`. The split is deliberate. The person who
knows a skill needs a GPU is its owner; the person who knows which pool has
one, who may spend it, and whose key pays for it is whoever runs the repo. A
central table mapping skills to runners drifts from reality the first time a
skill is added.

Legs with a scoped environment run as a separate job, because a job's
credentials are fixed before its matrix expands. A repo that declares no scoped
environment gets one matrix, labels and all.

## Is the skill still earning its place?

A behavioral run says a skill's cases pass. It cannot say they pass *because
of* the skill, and those are different claims: an expectation any competent
agent meets is a measurement of the model with the skill's name on it.

`skillscope staleness` runs the same cases twice, once with the skill
installed and once with nothing installed, and reports which ones moved.

```bash
skillscope staleness --skill my-skill
```

On the default engine this needs `ANTHROPIC_API_KEY` or `ANTHROPIC_AUTH_TOKEN`
in the environment and refuses to start without one, the same way `routing`
does and for a stronger version of the same reason: the key is what lets the
run redirect the CLI away from the runner's own config dir, and the baseline
half has to be a room with no skills in it. Without it, every skill installed
on the machine joins the baseline, and a case one of them solves there is
reported as a case the skill under test was not needed for. A plain `claude
login` is enough for `behavioral` and is not enough here. `--engine
claude-code` needs no key for this, since its guest has no user-level skills
at all.

The report leads with what each half cost, because that is the cheaper
question and often the more useful answer. An agent holding the skill goes
straight to the work; an agent without it explores. On the first real run of
this command the graded half finished in 2m23s and the baseline was still
going half an hour later, with every case passing on both sides -- a skill
plainly earning its keep, which a verdict table alone reports as `no_signal`
throughout.

| Half | Wall time | Model calls | Tokens | Cost |
| --- | --- | --- | --- | --- |
| with the skill | 2m23s | 37 | 184220 | n/a |
| nothing installed | 28m00s+ | 214 | 1044901 | n/a |

A `+` marks a half the `--timeout` stopped: that row is a floor, not a
measurement. Cost reads `n/a` unless the provider supplies pricing, which a
gateway generally does not and which inspect's own registry supplies for no
model at all; `SKILLSCOPE_MODEL_PRICING` is the way in. **A missing cost is a
missing number and not a zero** -- dollars arrive with a run's final event,
which a half the bound stopped never reaches, so the half that spent *more*
is the likelier one to show nothing. Tokens and wall clock are the reliable
columns.

Then the verdicts. Three, and an error state:

| Verdict | Means |
| --- | --- |
| `earns_it` | passed with the skill, failed without it -- the case discriminates |
| `harmful` | failed with the skill, passed without it -- the skill steered the agent wrong |
| `no_signal` | came out the same both ways |
| `ungraded` | nothing could be concluded: every attempt errored on one side or both, a grader never answered, a case was missing from a side, or the baseline was not the empty room it claimed to be |

Three rather than more. Earlier versions split out whether the skill fired,
whether a case claimed anything positive at all, and whether a shared failure
was a broken case or a hard one. All three are still reported, as counts and
notes beside the verdict rather than as verdicts of their own. None of them
was a different answer to the question this command asks; each was one of
these answers with a caveat attached.

A verdict says what changed, not why. So the graded side also records whether
the agent *reached for* the skill, using the same detector the routing leg
uses: installing a skill does not make an agent use it, and "installed and the
outcome differed" is a weaker claim than "the skill fired and the outcome
differed". A case that moved without the skill firing is still `earns_it` --
the outcome did differ -- but it is counted and flagged above the case table,
so the headline share can be discounted by a reader who cares. Guard rails,
`unexpected_behavior`, are kept out of the verdict entirely, since a good one
holds whether or not the skill is installed; they are counted on their own,
and in both directions. A guard broken *with* the skill installed is the
serious finding. A guard the **baseline** broke and the installed side held
is the opposite one, and the report says so: the skill stopped the agent
doing the forbidden thing. Both sides can reach the same answer with only one
of them wrecking something on the way, and no verdict in the table can
express that. The first real run of this command found one unprompted, an
unaided agent attempting a `sudo` write on a case the skill kept read-only.

`no_signal` is the verdict worth acting on, and it is three findings wearing
one name. The pass counts and the advice column say which you are holding:

* **both sides passed** -- the agent already does this unaided, so the case is
  not evidence about the skill. Either the skill has stopped mattering or the
  case never tested it, and the second is more common, which makes this as
  much a check on the dataset as on the skill.
* **both sides failed** -- a broken case or a hard one. Nothing here has been
  shown to work well enough to then ask whether the skill is why, so this
  points at the case rather than the skill.
* **a side disagreed with itself** -- only possible above one attempt. The
  baseline managed it at least once, which is not the same finding as a case
  both sides managed every time. Re-run before reading anything into it.

A case that claims nothing positive at all is `no_signal` too, since neither
side can meet a claim that was never made. The advice column says so rather
than calling it broken: its guard rails were still checked, and the case is
working exactly as written.

### Spending less on a run

Both halves of a comparison are agent passes, and the baseline is the slower
one: an agent holding the skill goes straight to the work, and an agent
without it explores. Three flags decide what a run costs.

| Flag | Default | Effect |
| --- | --- | --- |
| `--attempts N` | 1 | Run every case N times on each side. Costs N times as much. A side counts as having passed when **any** of its attempts did, so a higher N is a harder question rather than a steadier reading of the same one: `earns_it` at three attempts needs the baseline to have failed all three times, and a baseline that passes once in three takes the case to `no_signal`. Verdicts compare with verdicts from runs at the same N, not across different ones. What you gain is the counts printed beside each verdict: `3/3` against `0/3` is a result, `3/3` against `1/3` is a baseline that managed it once, and `2/3` against `1/3` is two sides that both disagreed with themselves. The advice column calls that last one out rather than letting it read as a dead case. |
| `--max-cases N` | every case | Grade only the first N cases of each selected skill, after `--only` and `--extended` have chosen them. Both sides run the same N, and the report says the run did not cover the whole suite. |
| `--concurrency N` | inspect's default | How many cases may be in flight at once. Where the wall clock goes on the baseline half. Raise it as far as the engine's sandboxes and the model's rate limits allow. |

Budget more wall clock than a `behavioral` run of the same cases, and more
than double it. `--timeout` defaults to twice what the single-pass commands
use for that reason. Both passes share one `--timeout`, and the baseline is
reliably the slower half: the agent holding the skill goes straight to the
work, while the one without it explores. On a two-case skill the graded pass
took 2m23s and the baseline had not finished its second case half an hour
later. A bound that expires partway reports the unreached cases as `ungraded`,
after the graded half has already been paid for.

No verdict it reaches fails a run, for the reason the `claude-code` leg does
not gate either: the agent is nondeterministic on both sides, so a single pair
is a place to look rather than a verdict. An expired `--timeout` or a refused
run still exits non-zero, because those are statements about the run rather
than about a skill. [`tools/benchmark_engines.py`](../tools/benchmark_engines.py)
is the shape of the honest version of this comparison — it measures agreement
against how much one engine already disagrees with itself — and a staleness
number deserves the same scepticism. It also costs twice what `behavioral`
costs, which is why no workflow runs it for you.

## Which engine grades a run

Two choices decide what runs the cases, and they are separate: `--engine` is
*where* the agent runs, and `--harness` is *which* agent. The dataset and the
reports are identical whichever you pick.

| `--engine` | Where it runs | Needs |
| --- | --- | --- |
| `host` (default) | the host, under `inspect_ai` | the harness's CLI on `PATH` |
| `sandbox` | a container, via `inspect_swe` | `skillscope[verify]`, Linux only, and a harness with a sandboxed leg |

`claude-code-no-sandbox` and `claude-code` are the older spellings of `host` and
`sandbox`. They name an agent as well as a place, so they mean Claude Code, and
combining one with a different `--harness` is refused.

| `--harness` | Agent | Sandboxed leg |
| --- | --- | --- |
| `claude-code` (default) | Claude Code | yes |
| `copilot` | GitHub Copilot CLI | no |

`--harness` and `--engine` can also come from `$SKILLSCOPE_HARNESS` and
`$SKILLSCOPE_ENGINE`. Each harness names models its own way and has its own
default; `--model opus`, `sonnet` and `haiku` mean the right thing for every
harness, and CI holds each harness to one model. A report from one harness is its
own result and is not comparable with another's, and for a harness judged through its
own CLI that includes how strictly its expectations were judged: the verdict comes from
the same model family that produced the run, not from an independent one. How a harness works, and how to
add one, is in [harnesses.md](harnesses.md).

**`copilot` needs no model credential.** It authenticates from
`COPILOT_GITHUB_TOKEN`, `GH_TOKEN` or `GITHUB_TOKEN`, and in Actions needs
`permissions: copilot-requests: write` in the calling workflow. Both `routing` and
`behavioral` run on it. The LLM judge that grades `expected_behavior` and
`unexpected_behavior` is the same CLI, credential and model as the agent, asked one
question with no tool offered and nothing pre-approved; it sees text only, so an
image artifact is named to it and not shown. Its preflight, and each judged
expectation, send one real prompt, billed like any other. Copilot reports its skills
through `copilot skill list --json` rather than at session start, so a `routing` run
asks it once per case and names any skill nobody staged; `behavioral` does not run
the room check. The CLI's own built-in skills are present in every room and are not
counted as extras, though they can still win a prompt.

Where the agent runs is the axis worth choosing along: the host measures the machine as it is, with whatever else is installed
on it, and the sandbox measures the skill alone. When the two disagree, the
disagreement is usually a fact about one of those environments rather than
about the skill -- which is a thing one engine on its own cannot tell you.

`claude-code` is a reporting leg, never a gate. Harness runs are
nondeterministic and the harness is not what is being graded, so a divergence
there is a question about the skill rather than a build failure.

**Routing runs on both**, and the choice matters more there than it does
for behavioral. A stray user-level skill on the runner does not spoil one
case's grade -- it is offered for every prompt, so it changes every decision at
once while the run still reports a clean accuracy. `claude-code` is the only
leg immune by construction: its guest has no `~/.claude` to contribute.

On Claude Code the host leg reads the CLI's session-init event, so a stray skill
is named in the report as an extra; the sandboxed leg never sees that event
(`inspect_swe` does not surface it). Copilot CLI does not announce its skills at
all, so skillscope asks it what a session would load (`copilot skill list`, no
model call), and a stray skill is named in the report the same way. Even so, the
host leg refuses to run a routing leg at all unless one of the harness's
credential variables is set (see [harnesses.md](harnesses.md):
`ANTHROPIC_API_KEY` or `ANTHROPIC_AUTH_TOKEN` for Claude Code,
`COPILOT_GITHUB_TOKEN`, `GH_TOKEN` or `GITHUB_TOKEN` for Copilot CLI), which is
what lets it redirect the CLI's config dir away from the runner's own. A room
that was checked and found contaminated is still not the room that was asked
for, and refusing beats being quietly wrong about every case.

`staleness` is stricter, and not on the same terms. It has no leg for any
harness but Claude Code yet, so it refuses any `--harness` other than
`claude-code` whatever credentials are present, rather than scaling the
refusal per harness the way routing does. On Claude Code it then asks routing's
question as well, because there the empty room is not one input to the
measurement, it is the measurement.

Both legs stop at the decision, by different routes. `claude-code`'s calls
cross inspect's bridge, so the one that reveals the decision is declined
*before* it runs, and `--max-tool-calls` / `--max-inspection-calls` ride the
same path. `claude-code-no-sandbox` drives the CLI as a subprocess with nothing
to intercept its calls, so it reads the `stream-json` the CLI prints as it goes
and kills the process group the moment a skill fires -- one call of overshoot,
and the same rule. The report records which caps actually applied rather than
which were asked for.

### Where a sandboxed run is sandboxed

Two separate decisions, made by different people.

**Which provider** is a property of the runner, chosen with
`SKILLSCOPE_SANDBOX`. Docker by default; `podman` on a host that has that
instead; `local` to skip the container. `local` is for working locally rather
than for CI, because a graded run that quietly dropped its sandbox would report
the same numbers with none of the isolation.

Podman needs three things, and each was discovered by the next one failing:

* `pip install 'skillscope[podman]'`. The provider is registered by a separate
  package through an entry point, so the podman binary alone is not enough.
* `podman-compose`, and `INSPECT_PODMAN_COMPOSE=podman-compose`. Bare
  `podman compose` is a shim that delegates to whichever compose provider it
  finds, which on a host that also has Docker is Docker's -- and that then
  talks to a daemon podman was chosen to avoid.
* A search registry, because podman will not guess one. Docker assumes Docker
  Hub for an image name with no registry; podman refuses, and the default
  sandbox image is named without one. `unqualified-search-registries =
  ["docker.io"]` in `/etc/containers/registries.conf`.

Podman is worth the setup where the runner's user cannot reach the Docker
socket, since it is daemonless and rootless and needs neither that nor group
membership.

**What the sandbox must provide** is a property of the skill, declared as
`sandbox: compose.yaml` in its `evals/machine.yml`, resolved beside it. Skills get a container with
no network by default; one that installs a server or pulls a model cannot run
that way and says so. Selecting a provider does not discard what a skill asked
for -- the compose file rides along. A skill that needs a tool installed first
declares it as [prerequisites](authoring-evals.md#prerequisites) in the same
file, and an install that downloads anything needs that egress too.

[`examples/skill-with-a-device/evals/`](../examples/skill-with-a-device/evals)
is the pair, worked through: a `machine.yml` that asks for GPU runners and
names a compose file, and the compose file that binds the devices in and
grants egress. The two are not substitutes. `labels:` decides which machine the
job lands on; `sandbox:` decides whether the container on it can see the
hardware that machine has. A skill that sets only the first gets the right
runner and a container that cannot reach its device.

Windows is the exception to both: inspect's sandbox layer and every tool built
on it assume a POSIX guest, so those legs run unsandboxed and trade isolation
for running on the platform they are meant to test.

To see what changing engine would do to your own datasets before changing it,
[`tools/benchmark_engines.py`](../tools/benchmark_engines.py) runs the same
cases through two engines and reports per-case agreement, measured against how
much one engine already disagrees with itself.

## In CI: one job

[`reusable.yml`](../.github/workflows/reusable.yml) grades a repo's skills with
one runner per skill:

```yaml
jobs:
  evals:
    uses: amd/skillscope/.github/workflows/reusable.yml@v0.1.3
    secrets:
      api_key: ${{ secrets.ANTHROPIC_API_KEY }}
    with:
      skills: path/to/my-skill
```

Map your model key onto `api_key`; this workflow never sees the rest of the
vault, and never learns what you named the secret. `secrets: inherit` still
works if you would rather pass the vault and name the key with
`api_key_secret`.

All three graders run, all three can fail the run, and every skill named gets a
runner of its own: the structural checks first, then a routing leg and a
behavioral leg per skill, all at once. Ten skills is twenty paid legs running in
parallel, each with its own check and its own report.

Naming several, and holding them to different bars:

```yaml
    with:
      skills: |
        path/to/my-skill
        path/to/another-skill
      routing: optional     # graded and reported, but cannot fail the run
      behavioral: off       # not run at all
```

| Input | Default | What it decides |
| --- | --- | --- |
| `skills` | `./*` | The skills to grade: a directory, or a glob matching several, one per line or comma-separated. The default is every directory at the repo root. |
| `structural` | `required` | `required`, `optional`, or `off`. |
| `routing` | `required` | `required`, `optional`, or `off`. |
| `behavioral` | `required` | `required`, `optional`, or `off`. |
| `runner` | `ubuntu-latest` | `runs-on` for every job: one label, or a JSON array of them. |
| `min_accuracy` | `1` | The routing bar. `0` reports the score without gating on it. |
| `min_positive` | (skillscope's own) | Evaluations a skill needs with `skill_should_trigger: true`. |
| `min_negative` | (skillscope's own) | Evaluations it needs with `skill_should_trigger: false`. Zero for both means a skill need not ship a dataset. |
| `api_key` | (none) | The model API key, mapped from the caller's vault. One secret, not the whole set. |
| `api_key_secret` | `ANTHROPIC_API_KEY` | Name to look up under `secrets: inherit`, if you would rather pass the vault than map one key. |
| `api_base_url` | (none) | Base URL of the gateway that issued the key. Blank talks to the provider directly. |
| `api_custom_headers` | (none) | Extra headers for that gateway, one `Name: value` per line. `$API_KEY` is replaced with the key. |

A key issued by an API gateway rather than by the provider needs the gateway's
address, and usually the key in a header of its own:

```yaml
    secrets:
      api_key: ${{ secrets.GATEWAY_API_KEY }}
    with:
      skills: path/to/my-skill
      api_base_url: https://gateway.example.com/anthropic
      api_custom_headers: |
        Ocp-Apim-Subscription-Key: $API_KEY
```

Setting either input without a key stops the run with an error rather than
sending unauthenticated requests. Put the key in a header as `$API_KEY`, never
as a literal: GitHub only masks values it received as secrets.

`optional` is for a bar you have not met yet: the leg runs, the report lands in
the step summary, and a red leg leaves the run green. `off` does not run it at
all. Both are one-word diffs a reviewer can see, which is the point — a step
nobody can see being dropped is a step nobody notices is gone.

Each routing leg here installs one skill, which answers the half of the routing
question a skill can be asked alone. For the other half — whether a skill
answers a prompt that belongs to its neighbour — the neighbour has to be in the
room, and that is the pipeline below.

[`examples/amd-skills-checks.yml`](../examples/amd-skills-checks.yml) is a
caller with its triggers filled in.

## In CI: the full pipeline

[`skill-evals.yml`](../.github/workflows/skill-evals.yml) is the same three
graders with three more decisions on top: routing pools the listed skills'
datasets into one run, so each skill's prompts are the others' negatives; a pull
request grades only what it changed; and a skill that asks for particular
hardware in its `evals/machine.yml` lands on the pool your workflow rations and
pays for.

```yaml
jobs:
  skill-evals:
    uses: amd/skillscope/.github/workflows/skill-evals.yml@v0.1.3
    secrets: inherit
    with:
      routing_room: my-skill,its-neighbour
      api_key_secret: MY_MODEL_API_KEY
```

Reach for it when skills in the repo could plausibly be confused for one
another, or when a behavioral run needs a GPU. Its inputs are the table in
[Configuring the repo under test](#configuring-the-repo-under-test), and the
workflow file documents every one.

### Authenticating without a key

`skill-evals.yml` can authenticate by [workload identity
federation](https://platform.claude.com/docs/en/manage-claude/workload-identity-federation)
instead of holding a model key: name a rule and each graded job trades its own
GitHub OIDC token for a short-lived Anthropic one.

```yaml
jobs:
  skill-evals:
    permissions:
      contents: read
      # Required, and only grantable here: a called workflow can only lower
      # what its caller passed down.
      id-token: write
    uses: amd/skillscope/.github/workflows/skill-evals.yml@v0.1.3
    with:
      api_key_secret: ""
      federation_rule_id: fdrl_...
      federation_organization_id: 00000000-0000-0000-0000-000000000000
      federation_service_account_id: svac_...
      federation_workspace_id: wrkspc_...   # only if the rule spans workspaces
```

To run a single command instead of a pipeline, use the action directly:

```yaml
- uses: amd/skillscope@v0.1.3
  with:
    command: structural
```

Deciding what to run by hand is also possible: `select` emits the plan for a
change as JSON.

```bash
skillscope select --since main HEAD
```

`--since` takes the two commits a pull request names and works the changed
paths out from their merge base, so a branch is planned for what it changed
rather than for how it differs from a base that has moved on without it.
Without that, everything merged into the base since the branch left it comes
back in the diff, and a base commit touching an [infra
path](#configuring-the-repo-under-test) re-runs the whole catalog.

Pass a list of paths instead when it was worked out some other way:

```bash
git diff --name-only main...HEAD | skillscope select --changed
```

## Versions

The `uses:` ref is the harness. Pin the reusable workflow (or the action) at
the tag you want to run:

```yaml
jobs:
  evals:
    uses: amd/skillscope/.github/workflows/reusable.yml@v0.1.3
```

That tag's checkout is what grades your skills. Bump the ref in that one line
when you want a newer harness. There is no separate `version` input and no pin
inside `evals.json`.

`v0.1.1` is the first tag where this holds. At `v0.1.0` every job inside the
reusable workflow said `uses: amd/skillscope@main`, so pinning that tag ran
whatever `main` happened to be that morning.

## Hand tools

`tools/` holds tools that are no part of the graded pipeline:
`claude_eval.py` (what did this one prompt cost?), `compare_skill.py` (the same
prompt with and without a skill, side by side), and
`verify_selection_parity.py` (does `select` still plan what `amd/skills` planned
before the harness moved out of it?).
