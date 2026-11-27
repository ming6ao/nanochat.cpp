#!/usr/bin/env python3
"""Generate and check the model/device conformance matrix.

``docs/model-bringup.md`` makes the matrix the one place
where the two axes meet.  It is *generated, not maintained*: every row is
derived from ``models/<name>/spec.json`` and ``backends/<name>/caps.json``, so a
hand-added row is detectable.

The matrix has three axes:

* **Model** -- every directory that carries a ``spec.json`` under ``models/``;
* **Tier** -- ``T0 CPU``, ``Emulation``, ``T1 GPU correctness``, or
  ``T2 GPU parity`` (``docs/testing.md``);
* **Graph** -- ``train step``, ``prefill``, ``decode``, ``eval``, ``generate``
  (``docs/model.md``).

The tier-per-device rule of ``docs/model-bringup.md`` keeps the table small:
every model gets a ``T0 CPU`` row; a device with no physical sample gets an
``Emulation`` row; real silicon gets a ``T1 GPU correctness`` row; and only the
flagship model gets a ``T2 GPU parity`` row, at a wave boundary.

Usage::

    # Markdown on stdout.
    python3 tools/gen_matrix.py

    # JSON on stdout.
    python3 tools/gen_matrix.py --json

    # Validate the matrix region of its document.  Exits non-zero for a model
    # with no row, a row with no graph coverage, a passing row that skips train
    # step or decode, a row the generator cannot derive, and a region that is
    # not what the derivation renders.
    python3 tools/gen_matrix.py --check

The matrix region lives in ``docs/model-bringup.md``, between
``<!-- BEGIN: conformance-matrix -->`` and ``<!-- END: conformance-matrix -->``.
Generation replaces the bytes between those markers and nothing else.

The script is standard-library only and hermetic: it reads JSON from the
repository and writes only to stdout, ``--out``, or a path the caller names.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

TIERS = (
    "T0 CPU",
    "Emulation",
    "T1 GPU correctness",
    "T2 GPU parity",
)
GRAPHS = (
    "train step",
    "prefill",
    "decode",
    "eval",
    "generate",
)
#: The minimum a passing row must cover: the train step and decode, which
#: ``docs/model-bringup.md`` § The conformance matrix states.
MINIMUM_GRAPHS = ("train step", "decode")

DEFAULT_FLAGSHIP = "nanochat-default"

#: Devices with a physical sample.  No leg runs on silicon today, so every
#: declared device is reached through the emulation tier.  The list
#: is data for the generator, not a property of the model or the package.
PHYSICAL_SAMPLES = ()

#: The document that holds the generated region, relative to the root.
DEFAULT_MATRIX = REPO_ROOT / "docs" / "model-bringup.md"

#: The marker pair that fences the generated region in that document.
BEGIN_MARKER = "<!-- BEGIN: conformance-matrix -->"
END_MARKER = "<!-- END: conformance-matrix -->"

#: A status that claims a passing gate.  Only these rows are held to the
#: train-step-and-decode minimum.
PASSING_STATUS = frozenset({"pass", "passing", "passed", "green", "ok"})


@dataclass(frozen=True)
class Row:
    """One generated matrix cell."""

    model: str
    tier: str
    device: str
    graphs: tuple[str, ...]
    status: str

    def key(self) -> tuple[str, str, str]:
        return (self.model, self.tier, self.device)


def _read_json(path: Path) -> dict:
    print(f"read  {path}", file=sys.stderr)
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except OSError as error:
        raise SystemExit(f"{path}: cannot read: {error}") from error
    except json.JSONDecodeError as error:
        raise SystemExit(f"{path}: invalid JSON: {error.msg}") from error


def load_models(root: Path) -> list[str]:
    """Every model package under ``root/models``, sorted by directory name."""
    models_dir = root / "models"
    if not models_dir.is_dir():
        raise SystemExit(f"{models_dir}: no models/ directory")
    names = []
    for path in sorted(models_dir.glob("*/spec.json")):
        spec = _read_json(path)
        name = spec.get("name", path.parent.name)
        if name != path.parent.name:
            raise SystemExit(
                f"{path}: spec name {name!r} does not match directory "
                f"{path.parent.name!r}")
        if spec.get("spec_version") != 1:
            raise SystemExit(
                f"{path}: unsupported spec_version "
                f"{spec.get('spec_version')!r}")
        names.append(name)
    if not names:
        raise SystemExit(f"{models_dir}: no */spec.json files")
    return names


def load_devices(root: Path) -> dict[str, dict]:
    """The declared physical device entries, by name, from backends/*/caps.json."""
    devices: dict[str, dict] = {}
    backends_dir = root / "backends"
    if not backends_dir.is_dir():
        return devices
    for path in sorted(backends_dir.glob("*/caps.json")):
        caps = _read_json(path)
        for entry in caps.get("devices", []):
            if entry.get("is_device") and entry.get("name"):
                devices[entry["name"]] = dict(entry, backend=caps.get("backend"))
    return devices


def derive_rows(models: list[str], devices: dict[str, dict],
                physical: tuple[str, ...], flagship: str) -> list[Row]:
    """Build the canonical rows, applying the tier-per-device rule."""
    physical_present = tuple(sorted(name for name in physical if name in devices))
    physical_absent = tuple(sorted(name for name in devices if name not in physical))
    rows: list[Row] = []
    for model in models:
        # T0 CPU is the definition, so every model has this row.  It covers
        # all five graphs: the CPU reference is the graph definition.
        rows.append(Row(model, "T0 CPU", "cpu", GRAPHS, "pass"))
        # A device without a physical sample is exercised through the
        # emulation tier, which is CPU-only and needs no GPU queue.
        for device in physical_absent:
            rows.append(Row(model, "Emulation", device, GRAPHS, "pass"))
        # Real silicon gets tiny-shape correctness.
        for device in physical_present:
            rows.append(Row(model, "T1 GPU correctness", device, GRAPHS,
                            "pending"))
        # T2 is the flagship's parity row at a wave boundary.  Do not give
        # every model a T2 row: that is how the matrix explodes.  If this tree
        # has no device with a physical sample, keep the T2 row with a generic
        # device cell so the tier is still enumerated and visibly pending.
        if model == flagship:
            t2_devices = physical_present or ("gpu",)
            for device in t2_devices:
                rows.append(Row(model, "T2 GPU parity", device, GRAPHS,
                                "pending"))
    return rows


def _normalise_graph(value: str) -> str | None:
    text = re.sub(r"[_-]+", " ", value.strip().lower())
    text = re.sub(r"\s+", " ", text)
    return text if text in GRAPHS else None


def parse_graphs(cell: str) -> tuple[tuple[str, ...], str | None]:
    """The named graph coverage in a cell, or an error string."""
    text = cell.strip()
    if not text or text in ("-", "--", "—", "n/a", "N/A"):
        return (), "does not name its graph coverage"
    if text.strip().lower() in ("all", "all five", "5/5", "complete"):
        return GRAPHS, None
    graphs: list[str] = []
    for part in re.split(r"[,;/]+", text):
        if not part.strip():
            continue
        graph = _normalise_graph(part)
        if graph is None:
            return (), f"names an unknown graph {part.strip()!r}"
        if graph not in graphs:
            graphs.append(graph)
    if not graphs:
        return (), "does not name its graph coverage"
    return tuple(graphs), None


def _normalise_tier(value: str) -> str | None:
    text = re.sub(r"\s+", " ", value.strip().lower())
    for tier in TIERS:
        if text == tier.lower():
            return tier
    return None


def _row_cells(line: str) -> list[str]:
    text = line.strip()
    if text.startswith("|"):
        text = text[1:]
    if text.endswith("|"):
        text = text[:-1]
    return [cell.strip() for cell in text.split("|")]


def parse_markdown(text: str) -> list[dict]:
    """Parse the markdown matrix into row mappings.

    The table is found by its header row; the column order is read from the
    header so a caller may add a notes column with no parser change.  A line
    without a pipe is prose and is ignored.
    """
    header: list[str] | None = None
    rows: list[dict] = []
    for line in text.splitlines():
        if "|" not in line:
            continue
        cells = _row_cells(line)
        if all(re.fullmatch(r":?-{3,}:?", cell) for cell in cells if cell):
            continue
        lowered = [cell.lower() for cell in cells]
        if header is None and "model" in lowered and "tier" in lowered:
            header = lowered
            continue
        if header is None:
            continue
        mapping = {name: cells[index] if index < len(cells) else ""
                   for index, name in enumerate(header)}
        rows.append(mapping)
    return rows


def check_matrix(rows: list[dict], derived: list[Row],
                 models: list[str]) -> list[str]:
    """Return the rule violations in a parsed matrix."""
    problems: list[str] = []
    derived_keys = {row.key() for row in derived}
    derived_pairs = {(row.model, row.tier) for row in derived}
    declared_models = set(models)
    seen_models: set[str] = set()
    seen_keys: set[tuple[str, str, str]] = set()

    for index, cells in enumerate(rows, start=1):
        model = cells.get("model", "").strip()
        tier = _normalise_tier(cells.get("tier", ""))
        device = cells.get("device", "").strip()
        status = cells.get("status", "").strip().lower()
        where = (f"row {index} ({model or '?'} / "
                 f"{cells.get('tier', '').strip() or '?'} / {device or '?'})")

        if not model:
            problems.append(f"{where}: no model name")
            continue
        if model not in declared_models:
            problems.append(
                f"{where}: model {model!r} has no models/<name>/spec.json; "
                "the generator cannot derive this row")
        else:
            seen_models.add(model)

        if tier is None:
            problems.append(
                f"{where}: tier {cells.get('tier', '').strip()!r} is not one "
                f"of {', '.join(TIERS)}")
            continue

        graphs, graph_error = parse_graphs(cells.get("graphs", ""))
        if graph_error is not None:
            problems.append(f"{where}: {graph_error}")

        key = (model, tier, device)
        if key in seen_keys:
            problems.append(f"{where}: duplicate row")
        seen_keys.add(key)
        # A table may omit the device column: the tier-per-device rule
        # already selects the device.  In that form a (model, tier) pair
        # is the derivable key; with a device present, all three must match.
        if device:
            derivable = key in derived_keys
        else:
            derivable = (model, tier) in derived_pairs
        if not derivable:
            problems.append(
                f"{where}: row is not derivable from models/*/spec.json and "
                "backends/*/caps.json; the matrix is generated, not maintained.")

        if status in PASSING_STATUS:
            missing = [graph for graph in MINIMUM_GRAPHS if graph not in graphs]
            if missing:
                problems.append(
                    f"{where}: passing row does not cover "
                    f"{', '.join(missing)}")

    for model in models:
        if model not in seen_models:
            problems.append(f"model {model!r} has no row in the matrix")
    return problems


def region_bounds(text: str, source: str) -> tuple[int, int] | None:
    """The byte range between the marker pair, or None when the pair is absent.

    The pair has to be unique.  A second copy of the table below the region
    would survive every check and every write, so a duplicate marker is
    refused with the file named rather than silently ignored.
    """
    begins = text.count(BEGIN_MARKER)
    ends = text.count(END_MARKER)
    if begins == 0 and ends == 0:
        return None
    if begins > 1:
        raise SystemExit(
            f"{source}: {begins} {BEGIN_MARKER} markers; a document has one")
    if ends > 1:
        raise SystemExit(
            f"{source}: {ends} {END_MARKER} markers; a document has one")
    if begins == 0:
        raise SystemExit(
            f"{source}: {END_MARKER} has no opening {BEGIN_MARKER}")
    if ends == 0:
        raise SystemExit(
            f"{source}: {BEGIN_MARKER} has no closing {END_MARKER}")
    start = text.index(BEGIN_MARKER) + len(BEGIN_MARKER)
    end = text.index(END_MARKER)
    if end < start:
        raise SystemExit(f"{source}: {END_MARKER} precedes {BEGIN_MARKER}")
    return start, end


def extract_region(text: str, source: str) -> str | None:
    """The bytes between the marker pair, or None when the pair is absent."""
    bounds = region_bounds(text, source)
    if bounds is None:
        return None
    return text[bounds[0]:bounds[1]]


def render_markdown(rows: list[Row], models: list[str],
                    devices: dict[str, dict], flagship: str) -> str:
    """The body of the generated region, and nothing around it."""
    lines = [
        f"Models: {', '.join(models)}.  Flagship (T2): {flagship}.",
        "",
        "| Model | Tier | Device | Graphs | Status |",
        "|---|---|---|---|---|",
    ]
    for row in rows:
        lines.append("| {model} | {tier} | {device} | {graphs} | {status} |"
                     .format(model=row.model, tier=row.tier, device=row.device,
                             graphs=", ".join(row.graphs), status=row.status))
    lines += [
        "",
        "Tier rule: T0 CPU for every model; Emulation for a "
        "device with no physical sample; T1 GPU correctness on real silicon; "
        "T2 GPU parity only for the flagship, at a wave boundary.",
        "",
        "A passing row covers at least `train step` and `decode`; a row that "
        "skips a graph must say so in the Graphs column.",
    ]
    return "\n".join(lines) + "\n"


def render_json(rows: list[Row], models: list[str],
                devices: dict[str, dict], flagship: str) -> str:
    payload = {
        "schema_version": 1,
        "generated_by": "tools/gen_matrix.py",
        "flagship": flagship,
        "tiers": list(TIERS),
        "graphs": list(GRAPHS),
        "minimum_graphs_for_pass": list(MINIMUM_GRAPHS),
        "models": [
            {"name": name,
             "spec": f"models/{name}/spec.json"}
            for name in models
        ],
        "devices": [
            {"name": name,
             "backend": entry.get("backend"),
             "physical_sample": name in PHYSICAL_SAMPLES}
            for name, entry in sorted(devices.items())
        ],
        "rows": [
            {"model": row.model, "tier": row.tier, "device": row.device,
             "graphs": list(row.graphs), "status": row.status}
            for row in rows
        ],
    }
    return json.dumps(payload, indent=2, sort_keys=False) + "\n"


#: The program a reader runs to regenerate the region, relative to the root.
MATRIX_TOOL = "tools/gen_matrix.py"


def _read_document(path: Path) -> str:
    """The text of PATH, or a diagnostic that names the path and the reason."""
    try:
        return path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as error:
        raise SystemExit(f"{path}: cannot read: {error}") from error


def _write_atomically(path: Path, text: str) -> None:
    """Replace PATH with TEXT through a temporary file in its own directory.

    A reader never sees a half-written document: the temporary file is
    complete before the rename, and it lives beside the target so the rename
    stays on one filesystem.  A symbolic link is refused, dangling or not: the
    matrix belongs to the document itself, so the caller names the file rather
    than a pointer to one.
    """
    if path.is_symlink():
        raise SystemExit(
            f"{path}: is a symbolic link; name the document itself, so the "
            "matrix is written to a file and not through a link")
    try:
        mode = path.stat().st_mode & 0o7777 if path.exists() else None
        path.parent.mkdir(parents=True, exist_ok=True)
        handle, temporary = tempfile.mkstemp(dir=str(path.parent),
                                             prefix=f".{path.name}.",
                                             suffix=".tmp")
        try:
            with os.fdopen(handle, "w", encoding="utf-8", newline="") as out:
                out.write(text)
            if mode is not None:
                os.chmod(temporary, mode)
            os.replace(temporary, path)
        except BaseException:
            try:
                os.unlink(temporary)
            except OSError:
                pass
            raise
    except (OSError, UnicodeDecodeError) as error:
        raise SystemExit(f"{path}: cannot write: {error}") from error


def _read_matrix(args, root: Path) -> tuple[str | None, Path | None]:
    """The document to check, and the path it came from.

    The path is None for stdin, which a diagnostic names ``<stdin>``: there is
    no file whose regeneration a reader could be told to run.
    """
    if args.matrix:
        if args.matrix == "-":
            print("read  <stdin>", file=sys.stderr)
            return sys.stdin.read(), None
        path = Path(args.matrix)
        if not path.is_absolute():
            path = root / path
        print(f"read  {path}", file=sys.stderr)
        try:
            return path.read_text(encoding="utf-8"), path
        except (OSError, UnicodeDecodeError) as error:
            raise SystemExit(f"{path}: cannot read matrix: {error}") from error
    if args.out:
        path = Path(args.out)
        if not path.is_absolute():
            path = root / path
        if path.is_file():
            print(f"read  {path}", file=sys.stderr)
            return _read_document(path), path
    if DEFAULT_MATRIX.is_file():
        print(f"read  {DEFAULT_MATRIX}", file=sys.stderr)
        return _read_document(DEFAULT_MATRIX), DEFAULT_MATRIX
    root_matrix = root / "docs" / "model-bringup.md"
    if root_matrix != DEFAULT_MATRIX and root_matrix.is_file():
        print(f"read  {root_matrix}", file=sys.stderr)
        return _read_document(root_matrix), root_matrix
    if not sys.stdin.isatty():
        data = sys.stdin.read()
        if data.strip():
            print("read  <stdin>", file=sys.stderr)
            return data, None
    return None, None


def _repair_hint(document: Path | None) -> str:
    """The command that regenerates the region, naming the resolved path."""
    if document is None:
        return f"run python3 {MATRIX_TOOL} --out <document>"
    return f"run python3 {MATRIX_TOOL} --out {document}"


def write_document(path: Path, body: str) -> None:
    """Write the matrix into PATH, replacing only the marked region.

    A document that already holds the marker pair keeps every other byte. A
    path with no file yet gets a document that is the pair and the region, so
    a caller may render one into a scratch directory. A document without the
    pair is an error: the region has no home there. The write is a whole-file
    atomic replacement, so a reader never sees a partial region, and it is
    refused through a symbolic link (see ``_write_atomically``).
    """
    if path.is_file():
        text = _read_document(path)
        bounds = region_bounds(text, str(path))
        if bounds is None:
            raise SystemExit(
                f"{path}: no {BEGIN_MARKER} and no {END_MARKER} pair, so the "
                "matrix region has no home in this document")
        start, end = bounds
        _write_atomically(path, text[:start] + "\n" + body + text[end:])
        return
    _write_atomically(path, f"{BEGIN_MARKER}\n{body}{END_MARKER}\n")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--json", action="store_true",
                        help="emit JSON instead of markdown")
    parser.add_argument("--out", metavar="PATH",
                        help=("write the matrix to PATH instead of stdout; "
                              "the bytes between the marker pair are "
                              "replaced, and a new file gets the pair"))
    parser.add_argument("--check", action="store_true",
                        help="validate a matrix document instead of emitting one")
    parser.add_argument("--matrix", metavar="PATH",
                        help=("matrix document to validate in --check mode "
                              "(default: docs/model-bringup.md, then "
                              "--out, then stdin; '-' reads stdin)"))
    parser.add_argument("--root", default=str(REPO_ROOT),
                        help="tree that holds models/ and backends/ "
                             "(default: the repository root)")
    parser.add_argument("--flagship", default=DEFAULT_FLAGSHIP, metavar="NAME",
                        help=f"model that gets the T2 row (default: "
                             f"{DEFAULT_FLAGSHIP})")
    parser.add_argument("--physical", action="append", metavar="DEVICE",
                        help=("a device with a physical sample; repeatable. "
                              "Default: " + ", ".join(PHYSICAL_SAMPLES)))
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    root = Path(args.root)
    models = load_models(root)
    devices = load_devices(root)
    physical = tuple(args.physical) if args.physical else PHYSICAL_SAMPLES
    if args.flagship not in models:
        raise SystemExit(
            f"--flagship {args.flagship!r} is not one of {', '.join(models)}")
    rows = derive_rows(models, devices, physical, args.flagship)

    if args.check:
        text, document = _read_matrix(args, root)
        if text is None:
            # No document supplied.  Validate the derivation itself: every
            # generated row names its graphs and every passing row covers the
            # minimum.  This is the useful no-input default, and it says so.
            problems = check_matrix(
                [{"model": row.model, "tier": row.tier, "device": row.device,
                  "graphs": ", ".join(row.graphs), "status": row.status}
                 for row in rows], rows, models)
            if problems:
                for problem in problems:
                    print(f"check: {problem}", file=sys.stderr)
                return 1
            print(f"check: validated {len(rows)} derived row(s); no matrix "
                  "document was supplied, so no hand-added row could exist",
                  file=sys.stderr)
            return 0
        source = str(document) if document is not None else "<stdin>"
        region = extract_region(text, source)
        if region is not None:
            body = region
        elif args.matrix not in (None, "-"):
            # A caller-named document may be a bare table, so it is parsed
            # whole.  The default document holds the generated region and
            # nothing else derived, so a missing pair is an error there.
            body = text
        else:
            raise SystemExit(
                f"{source}: no {BEGIN_MARKER} and no {END_MARKER} pair; a "
                "document that --check reads needs its matrix fenced")
        problems = check_matrix(parse_markdown(body), rows, models)
        if region is not None:
            want = render_markdown(rows, models, devices, args.flagship)
            # The labelled rows come first: a reader who has to fix the table
            # needs the model, the tier, and the row, not a report that the
            # bytes differ from what the derivation renders.
            if region.strip("\n") != want.strip("\n") and not problems:
                problems.append(
                    "the conformance-matrix region is not what the derivation "
                    f"renders; {_repair_hint(document)}")
        if problems:
            for problem in problems:
                print(f"check: {problem}", file=sys.stderr)
            return 1
        print(f"check: validated {len(rows)} derived row(s); they agree with "
              "the matrix document", file=sys.stderr)
        return 0

    if args.json:
        output = render_json(rows, models, devices, args.flagship)
    else:
        output = render_markdown(rows, models, devices, args.flagship)
    if args.out:
        path = Path(args.out)
        if not path.is_absolute():
            path = root / path
        if args.json:
            # A payload is not a region: splicing JSON between the markers
            # would replace the table with bytes the document cannot carry.
            existing = (_read_document(path) if path.is_file() else "")
            if region_bounds(existing, str(path)) is not None:
                raise SystemExit(
                    f"{path}: --json cannot write the marked "
                    "conformance-matrix region; drop --json, or name a path "
                    f"that does not carry the {BEGIN_MARKER} pair")
            _write_atomically(path, output)
        else:
            write_document(path, output)
        print(f"write {path}", file=sys.stderr)
    else:
        sys.stdout.write(output)
        print("write <stdout>", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
