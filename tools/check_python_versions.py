#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc.
#
# SPDX-License-Identifier: MIT

"""Keep the Python versions we claim, test and ship in agreement.

Offline (default): `requires-python`, the trove classifiers, the selftest CI
matrix and the README badge must all describe the same set of versions.

`--eol`: also ask endoflife.date, and fail when the floor is past its end of
life or a version that is supported upstream is not covered. Run weekly by
`python-versions.yml`, so a version going EOL opens a red run instead of
sitting unnoticed.
"""

import datetime
import json
import re
import sys
import tomllib
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


# Supported upstream, but a dependency cannot be installed on it yet, so it is
# deliberately not declared. Remove an entry when it is added to the
# classifiers and the CI matrix.
PENDING = {
    # `agent-client-protocol<1` (see pyproject.toml) has no distribution for it.
    "3.15": "agent-client-protocol<1",
}


def _minor(v):
    return tuple(int(x) for x in v.split("."))


def _read(path, pattern, what):
    m = re.search(pattern, (ROOT / path).read_text())
    if not m:
        raise SystemExit(f"error: could not find {what} in {path}")
    return m


def declared():
    meta = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    floor = re.fullmatch(r">=\s*(3\.\d+)", meta["requires-python"])
    if not floor:
        raise SystemExit(
            f"error: requires-python must be a plain '>=3.N', got {meta['requires-python']!r}"
        )
    classified = {
        m.group(1)
        for c in meta["classifiers"]
        if (m := re.fullmatch(r"Programming Language :: Python :: (3\.\d+)", c))
    }
    ci = _read(".github/workflows/selftest.yml", r"python:\s*\[([^\]]+)\]", "the `python: [...]` matrix")
    matrix = set(re.findall(r"\d+\.\d+", ci.group(1)))
    badge = _read("README.md", r"Python-(3\.\d+)(?:\+|%2B)", "the Python-3.N+ badge").group(1)
    return floor.group(1), classified, matrix, badge


def supported_upstream(cycles, today):
    """Minor versions released on `today` and not yet end-of-life.

    endoflife.date's `eol` is a date, or a boolean: `false` means no end date
    yet, `true` means already ended without one.
    """
    alive = set()
    for c in cycles:
        if not c["cycle"].startswith("3."):
            continue
        released = c.get("releaseDate")
        if not released or released > today:
            continue
        eol = c.get("eol")
        if eol is False or (isinstance(eol, str) and eol > today):
            alive.add(c["cycle"])
    return alive


def problems(floor, classified, matrix, badge, alive=None, pending=PENDING):
    errors = []
    if min(classified, key=_minor, default=None) != floor:
        errors.append(f"lowest classifier is not the floor {floor}: {sorted(classified, key=_minor)}")
    if classified != matrix:
        errors.append(f"classifiers {sorted(classified)} != CI matrix {sorted(matrix)}")
    if badge != floor:
        errors.append(f"README badge says {badge}+, floor is {floor}")
    if alive is not None:
        if floor not in alive:
            errors.append(f"floor {floor} is end-of-life; supported upstream: {sorted(alive, key=_minor)}")
        undeclared = alive - classified - set(pending)
        if undeclared:
            errors.append(f"supported upstream but not declared: {sorted(undeclared, key=_minor)}")
        if set(pending) & classified:
            errors.append(f"declared although listed as pending: {sorted(set(pending) & classified, key=_minor)}")
        if classified - alive:
            errors.append(f"declared but end-of-life or unreleased: {sorted(classified - alive, key=_minor)}")
    return errors


def main():
    floor, classified, matrix, badge = declared()
    alive = None
    if "--eol" in sys.argv:
        with urllib.request.urlopen("https://endoflife.date/api/python.json", timeout=30) as r:
            cycles = json.load(r)
        alive = supported_upstream(cycles, datetime.date.today().isoformat())
    errors = problems(floor, classified, matrix, badge, alive)
    for e in errors:
        print("error:", e, file=sys.stderr)
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
