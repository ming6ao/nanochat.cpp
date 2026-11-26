"""Checks the emulation engine's coverage ledger against the two sides it binds.

The ledger is ``tools/cuda_sim/coverage.json``. It states one row for every entry
point of the frozen seam ``include/nanochat/kernels.h``, and one row for every
emulated entry point the engine exports from
``tools/cuda_sim/emu/emu_kernels.h``. A row's status is one of:

``compared``
    The emulated device code is compared with the CPU reference in full.
``partial``
    Part of the entry point is compared. The row states what is not, and the
    gate that covers the rest.
``delegated``
    The entry point is not arithmetic in this engine: the library policy hands
    it to the CPU backend, or the host runtime serves it. The row states why.
``absent``
    No off-GPU comparison exists. The row states why, and the gate that carries
    the claim.

The check fails when:

* the seam declares an entry point the ledger does not state;
*the ledger states an entry point the seam does not declare;
*the engine exports an emulated entry point no row names,
    which is how an exported but uncompared symbol such as a backward pass is
        caught;
*a row names an emulated symbol the engine does not export;
* a row that is not a full comparison states no reason, or the row's status
  needs a gate and states none.

The ledger is data and the gate reads it, like ``check_symbols.py`` beside it. A
family that lands without its row fails here instead of passing quietly, so
coverage is a property of the tree and not an intention.

Usage: ``python3 tools/cuda_sim/check_coverage.py [--root DIR]``.
"""

from __future__ import annotations

import argparse
import json
import re
import sys

# : The frozen seam : one row per entry point it declares.
SEAM_HEADER = "include/nanochat/kernels.h"

# : The engine's own entry points: one row for each symbol it exports.
EMULATED_HEADER = "tools/cuda_sim/emu/emu_kernels.h"

# : The ledger.
LEDGER = "tools/cuda_sim/coverage.json"

# : The statuses, and whether each one needs a reason and a gate.
STATUSES = {
    "compared": (False, False),
    "partial": (True, True),
    "delegated": (True, False),
    "absent": (True, True),
}

# : A seam declaration : an entry point at column zero. `void * Alloc` and
# : `Caps GetCaps` are the two forms a `void`- only pattern would miss.
DECLARATION = re.compile(
    r"^(?:void\*?|bool|float|int|Caps|ComputeType|std::[A-Za-z_:]+)\s+"
    r"([A-Z][A-Za-z0-9]*)\s*\(",
    re.MULTILINE,
)

# : An emulated entry point : `Emu` and a capitalised name, in a declaration.
EMULATED = re.compile(r"\b(Emu[A-Z][A-Za-z0-9]*)\s*\(")


def read(root: str, relative: str) -> str:
    with open(f"{root}/{relative}", encoding="utf-8") as handle:
        return handle.read()


def seam_entries(root: str) -> list[str]:
    """The entry point names the frozen seam declares, in file order."""
    names: list[str] = []
    for name in DECLARATION.findall(read(root, SEAM_HEADER)):
        if name not in names:
            names.append(name)
    return names


def emulated_entries(root: str) -> list[str]:
    """The entry point names the engine exports, in file order."""
    names: list[str] = []
    for name in EMULATED.findall(read(root, EMULATED_HEADER)):
        if name not in names:
            names.append(name)
    return names


def check(root: str) -> list[str]:
    """The ledger's defects, one line each."""
    problems: list[str] = []
    seam = seam_entries(root)
    emulated = emulated_entries(root)
    if not seam:
        problems.append(f"{SEAM_HEADER}: no entry point was read")

    ledger = json.loads(read(root, LEDGER))
    rows = ledger.get("entries", {})
    auxiliary = ledger.get("auxiliary_emulated", {})

    for name in seam:
        if name not in rows:
            problems.append(f"{name}: the seam declares it and the ledger has no row")
    for name in rows:
        if name not in seam:
            problems.append(f"{name}: the ledger has a row and the seam declares nothing")

    named: dict[str, str] = {}
    for name, row in list(rows.items()) + list(auxiliary.items()):
        status = row.get("status")
        if status not in STATUSES:
            problems.append(f"{name}: unknown status {status!r}")
            continue
        needs_reason, needs_gate = STATUSES[status]
        if needs_reason and not row.get("reason"):
            problems.append(f"{name}: a {status} row states no reason")
        if needs_gate and not row.get("gate"):
            problems.append(f"{name}: a {status} row names no gate")
        symbol = row.get("emulated")
        if status in ("compared", "partial"):
            if not symbol:
                problems.append(f"{name}: a {status} row names no emulated symbol")
                continue
            if symbol not in emulated:
                problems.append(
                    f"{name}: {symbol} is not an entry point of {EMULATED_HEADER}"
                )
            if symbol in named:
                problems.append(
                    f"{name}: {symbol} is already the emulated symbol of {named[symbol]}"
                )
            named[symbol] = name
        elif symbol:
            problems.append(f"{name}: a {status} row names an emulated symbol")

    for symbol in emulated:
        if symbol not in named:
            problems.append(
                f"{symbol}: the engine exports it and no row states a comparison"
            )
    return problems


def summary(root: str) -> str:
    """One line per status, so a run states its own coverage."""
    ledger = json.loads(read(root, LEDGER))
    rows = list(ledger.get("entries", {}).values()) + list(
        ledger.get("auxiliary_emulated", {}).values()
    )
    counts: dict[str, int] = {}
    for row in rows:
        status = row.get("status", "?")
        counts[status] = counts.get(status, 0) + 1
    parts = [f"{counts[status]} {status}" for status in STATUSES if status in counts]
    return f"coverage: {len(rows)} entry points, " + ", ".join(parts)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        default=".",
        help="the repository root, which the paths in the ledger are relative to",
    )
    arguments = parser.parse_args()
    problems = check(arguments.root)
    for problem in problems:
        print(f"coverage: {problem}", file=sys.stderr)
    if problems:
        print(f"coverage: {len(problems)} defect(s)", file=sys.stderr)
        return 1
    print(summary(arguments.root))
    return 0


if __name__ == "__main__":
    sys.exit(main())
