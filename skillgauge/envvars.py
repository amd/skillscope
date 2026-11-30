# Copyright Advanced Micro Devices, Inc.
#
# SPDX-License-Identifier: MIT

"""Read a ``SKILLGAUGE_*`` variable, or the ``SKILLSCOPE_*`` one before it.

skillgauge was called skillscope until 0.2.0, and every variable it reads was
spelled with that prefix. A runner that still exports the old spelling keeps
its setting rather than silently falling back to a default -- a sandbox or a
pricing table quietly ignored would change what a run measures, and nothing in
the report would say so.

The new spelling wins whenever it is set, even to the empty string: the
composite action passes each of its inputs through as a variable, empty when
the caller gave none, so an empty one is a caller choosing the default, not a
gap for the old name to fill. That also means a runner-level SKILLSCOPE_REPO
or SKILLSCOPE_SKILLS does not reach a run started through the action, exactly
as the same variables under their old names did not before the rename.
"""

from __future__ import annotations

import os
import sys

PREFIX = "SKILLGAUGE_"
OLD_PREFIX = "SKILLSCOPE_"

_warned: set[str] = set()


def old_name(name: str) -> str:
    """The pre-0.2.0 spelling of ``name``, a ``SKILLGAUGE_*`` variable."""
    if not name.startswith(PREFIX):
        raise ValueError(f"{name!r} is not a {PREFIX}* variable")
    return OLD_PREFIX + name[len(PREFIX):]


def get(name: str, default: str | None = None) -> str | None:
    """``os.environ[name]``, else its old spelling, else ``default``.

    Reading the old spelling says so on stderr, once per variable per process,
    so a log shows what to rename without repeating it on every lookup.
    """
    old = old_name(name)
    value = os.environ.get(name)
    if value is not None:
        return value
    value = os.environ.get(old)
    if value is None:
        return default
    if old not in _warned:
        _warned.add(old)
        print(
            f"skillgauge: {old} is deprecated; set {name} instead.",
            file=sys.stderr,
        )
    return value
