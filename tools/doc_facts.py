#!/usr/bin/env python3
"""Check the fact tables and the prose rules of the document set.

The script holds three kinds of check.

The first kind compares a generated table with the tree it describes.
``docs/command-line.md`` holds two such tables: the subcommand table of the
stage binary, and the command table of the entry point. ``docs/build.md`` holds
the table of named build configurations, ``docs/sandbox.md`` holds the profiles,
and ``docs/environment.md`` holds the environment surface. Each sits between a
``BEGIN GENERATED`` and an ``END GENERATED`` marker pair, so this script can
compare them without touching the prose around them.

The second kind holds the rules of ``docs/README.md`` over every document. A
document states design, so it holds no file position, no calendar date outside
its ``Logs`` section, and no label that a reader must resolve in another
document. A heading names its subject, so it carries no number. A reference to
another place is a link with a named fragment, so it names no section number and
no numeric anchor. Every link with a fragment reaches a heading of its target.

Labels are document-local. ``docs/parity.md`` names its differences ``D1`` to
``D9``, and ``docs/data.md`` names its own decisions ``D1`` to ``D7``. So the
rule is not a global owner: a label is allowed in a document that defines it, in
a heading or in the first cell of a table row. Any other use must be a link.

Every rule is enforced. A rule with no clean document is named in
:data:`PENDING` and left unenforced, with its live count printed by ``--check``
so the number cannot drift unseen; that tuple is empty now, and a rule returns
to it only with a reason.

The third kind reads the documents that cite the entry point instead of the
reference set: ``README.md``, ``AGENTS.md``, and ``CONTRIBUTING.md``. Each one
names a command, a suite, a configuration, a backend, or a device, and the
reader runs what it names. So every command it cites is one the entry point's
table holds, and every flag value it cites is one the tree declares. The value
comes from the authority in each case rather than from a list here: the entry
point's table holds the command names and the suite names its `test` row lists,
the tracked configuration holds a configuration and a backend, and the device
declarations and the profile file hold a profile.

    tools/doc_facts.py --check           # the enforced rules, and the counts
    tools/doc_facts.py --check-all       # every violation, enforced or pending
    tools/doc_facts.py --write           # rewrite the marked regions
    tools/doc_facts.py --check --root <a copy of the tree>

Exit status: 0 when the tree agrees, 1 with one line per disagreement, 2 for a
usage error. Standard library only.
See ``docs/build.md`` and ``docs/README.md``.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

__all__ = ["main"]

REPO_ROOT = Path(__file__).resolve().parents[1]

#: The sandbox profiles: the authority for the profile table.
PROFILES = "tools/sandbox/profiles.json"

#: The document that holds the generated build tables, relative to the root.
DOC = "docs/build.md"

#: The tracked Bazel configuration: the authority for the configuration table.
BAZELRC = ".bazelrc"

#: The subcommand table of the stage binary: the authority for section one.
COMMANDS = "src/harness/commands.cc"

#: The command table of the entry point: the authority for its own region, and
#: for the suite names, because the row of `test` states them. The module states
#: the table as data, so the reader parses the literal and never imports the
#: tool it describes.
ENTRY = "python/nanochat_cpp/_entry.py"

#: The device declarations: with the profile file, the authority for a
#: ``--profile`` name. ``test`` names a declared device and a queue submission
#: names a sandbox profile, so the rule accepts either.
CAPS = "backends/*/caps.json"

#: The environment surface: the authority for the variable table. The module is
#: data with no reader, so this reads the literal for the same reason it reads
#: the entry point's command table that way.
ENVIRONMENT = "tools/env_vars.py"

#: The document that owns each generated region. A region moves on its own, so
#: a document that gains one keeps the other where it was.
REGIONS = {
    "subcommands": "docs/command-line.md",
    "entry-point-subcommands": "docs/command-line.md",
    "build-configurations": "docs/build.md",
    "sandbox-profiles": "docs/sandbox.md",
    "environment-vars": "docs/environment.md",
}

#: The directory whose documents hold prose as well as structure.
PROSE_DIR = "docs"

#: The directories whose documents hold headings and links. The contract
#: vocabulary lives in ``docs/`` beside the reference that cites it, so one
#: directory holds every document and one label carries them all.
STRUCTURE_DIRS = ("docs",)

#: The documents outside those directories that hold links into them, and the
#: commands they cite. A reader copies a command out of these three files, so
#: the command and its flag values are checked against the tree.
LINK_ONLY = ("README.md", "AGENTS.md", "CONTRIBUTING.md")

#: The rules that no document satisfies yet. A rule here is reported by
#: ``--check-all`` and counted by ``--check``, and it fails nothing. It leaves
#: this tuple when its count reaches zero, in the change that clears the last
#: one: a rule that is enforced cannot regress unseen, and a rule that is
#: pending cannot be mistaken for a clean document.
#:
#: Empty, and it stays empty. Every rule below is enforced again, so the gate
#: fails on the first document that carries a number, a stale position, or a
#: label it does not define.
PENDING: tuple[str, ...] = ()

#: The build values the configuration table states, in column order, beside the
#: simulator. A configuration states only what it sets, so a cell of
#: :data:`UNSET` means that the default build's value stands.
BUILD_VALUES = ("arch", "precision", "backend", "simulator")

#: The column headings of the configuration table, in the same order.
COLUMN = {
    "arch": "Architecture",
    "precision": "Precision",
    "backend": "Backend",
    "simulator": "Simulator",
}

#: The cell of a value that a configuration does not set.
UNSET = "\u2014"

#: The columns of the environment table, in the order the document states them.
ENV_COLUMNS = ("Variable", "Axis", "Kind", "Default", "Note")

#: The simulator engine a define selects, in the order each one wins.
SIMULATOR = (
    ("simulator_gate", "gate"),
    ("simulator", "reference"),
)

#: A generated region, keyed by name.
REGION = re.compile(
    r"<!-- BEGIN GENERATED: (?P<name>[a-z-]+) -->\n"
    r"(?P<body>.*?)\n"
    r"<!-- END GENERATED: (?P=name) -->",
    re.S,
)

#: One row of the subcommand table in the C++ source.
COMMAND_ROW = re.compile(
    r'\{\s*"(?P<name>[a-z_0-9]+)",\s*"[A-Za-z_0-9]+",\s*'
    r'"(?P<summary>(?:[^"\\]|\\.)*)"'
)

#: One ``--define`` line of the tracked Bazel configuration.
DEFINE_LINE = re.compile(
    r"^build(?::(?P<config>[A-Za-z0-9_-]+))?\s+--define=(?P<key>[A-Za-z0-9_]+)="
    r"(?P<value>.*)$"
)

#: One architecture line of the tracked Bazel configuration.
ARCH_LINE = re.compile(
    r"^build(?::(?P<config>[A-Za-z0-9_-]+))?\s+"
    r"--@rules_cuda//cuda:archs=(?P<value>.*)$"
)

#: A define name that carries a build value, mapped to its column key.
DEFINE_KEY = {
    "precision": "precision",
    "backend": "backend",
    "simulator": "simulator",
    "simulator_gate": "simulator_gate",
}

#: The short labels a reader would otherwise have to resolve elsewhere. A label
#: is allowed in the document that defines it, and banned everywhere else.
#: ``T0`` to ``T3`` are absent on purpose: ``docs/testing.md`` defines the four
#: live tiers, and every workstream writes the term.
LABELS = (
    (re.compile(r"\bZ[0-3]\b"), "a retired zone label"),
    (re.compile(r"\bD\d{1,2}\b"), "a decision or difference label"),
    (re.compile(r"\bP[4-7]\b"), "a parity row label"),
    (re.compile(r"\bR\d{1,2}\b"), "a review row or run label"),
    (re.compile(r"\bE[1-4]\b"), "an entry label"),
    (re.compile(r"\bG[1-5]\b"), "a gate label"),
    (re.compile(r"\bS\d\b"), "a stage label"),
)

#: A prose position in a file, which goes stale.
LINE_REFERENCE = re.compile(r"\bline[s]?\s+\d+\b", re.I)

#: A file position, which goes stale.
FILE_POSITION = re.compile(
    r"[\w./-]+\.(?:py|cc|h|cu|cuh|md|json|toml|bzl|bazelrc|txt|sh):\d+"
)

#: A calendar date, which belongs in the log and nowhere else.
DATE = re.compile(r"\b20\d\d-\d\d-\d\d\b")

#: A heading that carries a number instead of naming its subject.
NUMBERED_HEADING = re.compile(
    r"^(?P<hashes>#{2,6})\s+(?:Part\s+)?\d+(?:\.\d+)*\.?\s+\S"
)

#: A prose reference to a numbered section of a document. The plural and the
#: capital are the forms a writer reaches for, so both are caught: ``Section
#: 12.2``, ``sections 5 and 6``, ``Part 1``, and ``§ 12``.
SECTION_REFERENCE = re.compile(
    r"(?:\u00a7\s*\d+(?:\.\d+)*)"
    r"|\b(?:parts?|sections?)\s+\d+(?:\.\d+)*",
    re.I,
)

#: A link whose fragment carries a number instead of a heading name.
ANCHOR = re.compile(r"\]\((?:[A-Za-z0-9_./-]+\.md)?#\d[^)]*\)")

#: A Markdown link, with its target.
LINK = re.compile(r"\[(?P<text>[^\]]*)\]\((?P<target>[^)\s]+)\)")

#: A Markdown heading, and its level.
HEADING = re.compile(r"^(?P<hashes>#{1,6})\s+(?P<text>.*?)\s*$", re.M)

#: The heading that starts the log, where a date is allowed.
LOG_HEADING = "Logs"

#: One dated entry of the log.
LOG_ENTRY = re.compile(r"^### (?P<date>\d{4}-\d\d-\d\d)\b", re.M)

#: A citation of the entry point: the word a reader copies and runs.
CITATION = re.compile(r"\btools/nanochat\s+(?P<name>[a-z][a-z0-9_]*)")

#: A flag whose value names something the tree declares, in either spelling,
#: with the vocabulary its value is read from.
CITED_FLAG = re.compile(
    r"--(?P<flag>suite|config|backend|profile)[= ](?P<value>[^\s`'\",]+)")

#: The vocabulary each cited flag reads.
FLAG_VOCABULARY = {
    "suite": "suites",
    "config": "configs",
    "backend": "backends",
    "profile": "profiles",
}

#: An inline span, which holds a command as a table cell does.
SPAN = re.compile(r"`(?P<body>[^`\n]+)`")

#: A placeholder instead of a value: a bare uppercase word is not a name.
PLACEHOLDER = re.compile(r"^[A-Z][A-Z0-9_]*$")

#: The suite list of the `test` row of the entry point's help text.
SUITE_LIST = re.compile(r"Suites:\s*(?P<names>[^()]*)")


def _slug(text: str) -> str:
    """The fragment a Markdown renderer gives a heading."""
    lowered = text.strip().lower()
    without_marks = re.sub(r"[^\w\s-]", "", lowered)
    return re.sub(r"\s+", "-", without_marks)


def _headings(text: str) -> list[tuple[int, str, str]]:
    """Every heading of a document as ``(level, text, fragment)``."""
    found = []
    for match in HEADING.finditer(text):
        found.append((len(match.group("hashes")), match.group("text"),
                      _slug(match.group("text"))))
    return found


def _prose_scope(text: str) -> tuple[str, int]:
    """The text before the log heading, and the line the log starts on."""
    lines = text.splitlines()
    for index, line in enumerate(lines):
        if line.strip() == f"## {LOG_HEADING}":
            return "\n".join(lines[:index]), index + 1
    return text, len(lines) + 1


def _enclosing(text: str) -> list[str]:
    """The fragment of the heading that owns each line, in line order."""
    owners: list[str] = []
    current = ""
    for line in text.splitlines():
        match = HEADING.match(line)
        if match:
            current = _slug(match.group("text"))
        owners.append(current)
    return owners


def _defined_labels(text: str) -> set[str]:
    """The labels this document defines in a heading or a table row."""
    defined: set[str] = set()
    for _, heading, _ in _headings(text):
        defined.update(match.group(0)
                       for pattern, _ in LABELS
                       for match in pattern.finditer(heading))
    for line in text.splitlines():
        if not line.lstrip().startswith("|"):
            continue
        cell = line.strip().strip("|").split("|")[0].strip().strip("`").strip()
        defined.update(match.group(0)
                       for pattern, _ in LABELS
                       for match in pattern.finditer(cell))
    return defined


def _documents(root: Path) -> list[tuple[str, str]]:
    """Every document the rules read, as ``(relative path, kind)`` pairs."""
    found: list[tuple[str, str]] = []
    for directory in sorted(STRUCTURE_DIRS):
        kind = "prose" if directory == PROSE_DIR else "structure"
        for path in sorted((root / directory).glob("*.md")):
            found.append((path.relative_to(root).as_posix(), kind))
    for name in LINK_ONLY:
        if (root / name).is_file():
            found.append((name, "link"))
    return found


class Violation:
    """One rule failure, with the rule that it breaks."""

    __slots__ = ("doc", "rule", "subject", "message")

    def __init__(self, doc: str, rule: str, subject: str, message: str) -> None:
        self.doc = doc
        self.rule = rule
        self.subject = subject
        self.message = message


def _prose_lines(text: str) -> list[tuple[int, str]]:
    """The numbered lines of the prose, with a fenced block left out.

    A fence holds literal content: a command, a report, a schema. A position or
    a date inside one is the content, not a claim about the tree.
    """
    found: list[tuple[int, str]] = []
    fenced = False
    for number, line in enumerate(text.splitlines(), start=1):
        if line.lstrip().startswith("```"):
            fenced = not fenced
            continue
        if not fenced:
            found.append((number, line))
    return found


def _label_rules(doc: str, text: str) -> list[Violation]:
    """A label is allowed only in the document that defines it."""
    failures: list[Violation] = []
    scope, _ = _prose_scope(text)
    owners = _enclosing(text)
    defined = _defined_labels(scope)

    for number, line in _prose_lines(scope):
        subject = owners[number - 1] if number - 1 < len(owners) else ""
        for pattern, hint in LABELS:
            for match in pattern.finditer(line):
                if match.group(0) in defined:
                    continue
                failures.append(Violation(
                    doc, "label", subject,
                    f"{doc}:{number}: `{match.group(0)}` is {hint}; "
                    f"name the subject instead"))
    return failures


def _position_rules(doc: str, text: str) -> list[Violation]:
    """The design text holds no stale position and no date before the log."""
    failures: list[Violation] = []
    scope, _ = _prose_scope(text)
    owners = _enclosing(text)

    for number, line in _prose_lines(scope):
        subject = owners[number - 1] if number - 1 < len(owners) else ""
        for pattern, rule, hint in (
                (LINE_REFERENCE, "line-number", "a line number"),
                (FILE_POSITION, "file-position", "a file position"),
                (DATE, "date", "a calendar date before the log")):
            for match in pattern.finditer(line):
                failures.append(Violation(
                    doc, rule, subject,
                    f"{doc}:{number}: {hint} (`{match.group(0)}`); the "
                    f"document states design, and the log holds a dated run"))
    return failures


def _flattened(text: str) -> tuple[str, list[int]]:
    """The prose with its line breaks closed up, and the line of each offset.

    A reference a writer wraps at the end of a line is one reference, so it is
    read as one: every prose line joins the next with one space. A fenced line
    becomes a blank run instead, because a literal block states content and not
    a claim about the tree.
    """
    flat = ""
    line_of: list[int] = []
    fenced = False
    for number, line in enumerate(text.splitlines(), start=1):
        if line.lstrip().startswith("```"):
            fenced = not fenced
            continue
        body = " " if fenced else line
        if flat:
            flat += " "
            line_of.append(number)
        flat += body
        line_of.extend([number] * len(body))
    return flat, line_of


def _structure_rules(doc: str, text: str) -> list[Violation]:
    """A heading names its subject, and a reference is a link."""
    failures: list[Violation] = []
    owners = _enclosing(text)

    for number, line in enumerate(text.splitlines(), start=1):
        subject = owners[number - 1] if number - 1 < len(owners) else ""
        match = NUMBERED_HEADING.match(line)
        if match:
            failures.append(Violation(
                doc, "numbered-heading", subject,
                f"{doc}:{number}: the heading `{line.strip()}` carries a "
                f"number; name the subject instead"))
            continue
        for found in ANCHOR.finditer(line):
            failures.append(Violation(
                doc, "anchor", subject,
                f"{doc}:{number}: the link `{found.group(0)}` uses a numeric "
                f"anchor; link the heading by name instead"))

    # A reference reads across the line break a writer wrapped it at, so the
    # scan closes the breaks up rather than reading one line at a time.
    flat, line_of = _flattened(text)
    for found in SECTION_REFERENCE.finditer(flat):
        number = line_of[found.start()]
        subject = owners[number - 1] if number - 1 < len(owners) else ""
        failures.append(Violation(
            doc, "section-reference", subject,
            f"{doc}:{number}: `{' '.join(found.group(0).split())}` names a "
            f"section by number; link the heading instead"))
    return failures


def _link_rules(doc: str, text: str, root: Path) -> list[Violation]:
    """Every link with a fragment reaches a heading of its target."""
    failures: list[Violation] = []
    source = root / doc
    owners = _enclosing(text)

    for match in LINK.finditer(text):
        target = match.group("target")
        if "#" not in target:
            continue
        path, fragment = target.split("#", 1)
        if not fragment:
            continue
        number = text.count("\n", 0, match.start()) + 1
        subject = owners[number - 1] if number - 1 < len(owners) else ""
        if path:
            destination = (source.parent / path).resolve()
            if not destination.is_file():
                failures.append(Violation(
                    doc, "link", subject,
                    f"{doc}: link target {target} has no file"))
                continue
            body = destination.read_text(encoding="utf-8")
            where = path
        else:
            body = text
            where = doc
        known = {fragment_of for _, _, fragment_of in _headings(body)}
        if fragment not in known:
            failures.append(Violation(
                doc, "link", subject,
                f"{doc}:{number}: {where} has no heading for #{fragment}"))
    return failures


def _cited(text: str) -> list[tuple[int, str]]:
    """Every line, or inline span, that a document cites the entry point on.

    A command reaches a reader in both forms: inside a fenced block, where it
    is run as written, and inside an inline span, where a table row holds it.
    The one a table copies is as far from the tree as the one a block copies,
    so both are read.
    """
    found: list[tuple[int, str]] = []
    fenced = False
    for number, line in enumerate(text.splitlines(), start=1):
        if line.lstrip().startswith("```"):
            fenced = not fenced
            continue
        if fenced:
            found.append((number, line))
            continue
        found.extend((number, match.group("body"))
                     for match in SPAN.finditer(line))
    return found


def _suites(table: list[tuple[str, str, bool]]) -> set[str]:
    """The suite names the `test` row of the entry point's help text states.

    The entry point turns a suite name into a target, so the row that lists the
    names is the authority a citation is read against. A row that stopped
    listing them yields no name, and then every citation fails at once; the
    case in the suite that cites a real one is what keeps that visible.
    """
    for name, summary, _ in table:
        if name != "test":
            continue
        match = SUITE_LIST.search(summary)
        return set(match.group("names").split()) if match else set()
    return set()


def _citation_vocabulary(root: Path) -> dict[str, set[str]]:
    """The names a citation may use, from the authority of each one.

    The command names and the suite names come from the entry point's table, a
    configuration and a backend from the tracked Bazel file, and a profile from
    the sandbox profiles and the declared devices, because a test run names a
    device and a queue submission names a profile.
    """
    import json

    vocabulary: dict[str, set[str]] = {name: set() for name in
                                       ("commands", "configs", "backends",
                                        "suites", "profiles")}
    entry = root / ENTRY
    if entry.is_file():
        table = _entry_commands(entry)
        vocabulary["commands"] = {name for name, _, _ in table}
        vocabulary["suites"] = _suites(table)

    bazelrc = root / BAZELRC
    if bazelrc.is_file():
        text = bazelrc.read_text(encoding="utf-8")
        vocabulary["configs"] = set(re.findall(
            r"^build:(?P<name>[A-Za-z0-9_-]+)\s", text, re.M))
        vocabulary["backends"] = set(re.findall(
            r"^build(?::[A-Za-z0-9_-]+)?\s+--define=backend=(?P<name>\S+)",
            text, re.M))

    profiles = root / PROFILES
    if profiles.is_file():
        body = json.loads(profiles.read_text(encoding="utf-8"))
        vocabulary["profiles"] |= set(body.get("profiles", {}))
    # A profile name is a sandbox profile or a declared device: `test` runs a
    # device and a queue submission runs a profile. A declaration whose
    # `is_device` is false names no run, so it is not a name either.
    for path in sorted(root.glob(CAPS)):
        body = json.loads(path.read_text(encoding="utf-8"))
        vocabulary["profiles"].update(
            device["name"] for device in body.get("devices", [])
            if device.get("is_device") and device.get("name"))
    return vocabulary


def _command_rules(doc: str, text: str,
                   vocabulary: dict[str, set[str]]) -> list[Violation]:
    """Every cited command exists, and every cited flag value is declared."""
    failures: list[Violation] = []
    owners = _enclosing(text)

    for number, line in _cited(text):
        subject = owners[number - 1] if number - 1 < len(owners) else ""
        for match in CITATION.finditer(line):
            name = match.group("name")
            if name in vocabulary["commands"]:
                continue
            failures.append(Violation(
                doc, "command", subject,
                f"{doc}:{number}: `tools/nanochat {name}` is not a command "
                f"of the entry point"))
        for match in CITED_FLAG.finditer(line):
            flag = match.group("flag")
            value = match.group("value").rstrip(".,;:)")
            declared = vocabulary[FLAG_VOCABULARY[flag]]
            if value in declared or PLACEHOLDER.match(value):
                continue
            failures.append(Violation(
                doc, "flag", subject,
                f"{doc}:{number}: `--{flag}={value}` names nothing the tree "
                f"declares"))
    return failures


def _check_log_order(doc: str, text: str) -> list[Violation]:
    """The log holds its entries newest first, so a reader meets the last.

    Two entries may share a day; a reader still meets the newer day first.
    """
    failures: list[Violation] = []
    log = text.partition(f"## {LOG_HEADING}")[2]
    dates = [match.group("date") for match in LOG_ENTRY.finditer(log)]
    for newer, older in zip(dates, dates[1:]):
        if older > newer:
            failures.append(Violation(
                doc, "log-order", f"log-{older}",
                f"{doc}: the entry of {older} follows the entry of {newer}; "
                f"the log holds its entries newest first"))
    return failures


def _violations(root: Path) -> list[Violation]:
    """Every rule failure in the set, in document and line order."""
    failures: list[Violation] = []
    vocabulary = _citation_vocabulary(root)
    for doc, kind in _documents(root):
        path = root / doc
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8")
        if kind == "prose":
            failures += _label_rules(doc, text)
            failures += _position_rules(doc, text)
        if kind in ("prose", "structure"):
            failures += _structure_rules(doc, text)
        if kind == "link":
            failures += _command_rules(doc, text, vocabulary)
        failures += _link_rules(doc, text, root)
        if kind == "prose":
            failures += _check_log_order(doc, text)

    failures.sort(key=lambda failure: (failure.doc, failure.rule,
                                       failure.subject, failure.message))
    return failures


def _configurations(
        lines: list[str]) -> tuple[dict[str, str], dict[str, dict], list[str]]:
    """The default build values, the values each configuration sets, and order.

    The values come from the tracked Bazel configuration alone. A named
    configuration is additive, so this reads what the configuration itself
    states and never what the default build supplies.
    """
    default: dict[str, str] = {}
    overlay: dict[str, dict[str, str]] = {}
    order: list[str] = []

    for raw in lines:
        line = raw.split("#", 1)[0].strip()
        if not line.startswith("build"):
            continue
        match = DEFINE_LINE.match(line)
        if match:
            config = match.group("config") or ""
            if config:
                _remember(order, config)
            key = DEFINE_KEY.get(match.group("key"))
            if key is None:
                continue
            value = match.group("value").strip().strip('"')
            if config:
                overlay.setdefault(config, {})[key] = value
            else:
                default[key] = value
            continue
        arch = ARCH_LINE.match(line)
        if arch:
            config = arch.group("config") or ""
            value = arch.group("value").strip().strip('"')
            if config:
                _remember(order, config)
                overlay.setdefault(config, {})["arch"] = value
            else:
                default["arch"] = value

    return default, overlay, order


def _remember(order: list[str], name: str) -> None:
    if name not in order:
        order.append(name)


def _cells(values: dict[str, str]) -> list[str]:
    """The four cells a configuration states, in column order."""
    cells = []
    for key in ("arch", "precision", "backend"):
        value = values.get(key)
        cells.append(f"`{value}`" if value else UNSET)
    engine = "off"
    for define, name in SIMULATOR:
        if values.get(define):
            engine = name
            break
    cells.append(engine)
    return cells


def _commands(path: Path) -> list[tuple[str, str]]:
    """The subcommand table of the stage binary, in help order."""
    return [(match.group("name"), match.group("summary"))
            for match in COMMAND_ROW.finditer(path.read_text(encoding="utf-8"))]


def _summary_column(table: list[tuple[str, list[str], bool]]) -> int:
    """The column the help text aligns every summary on, from its continuations."""
    return min((len(line) - len(line.lstrip())
                for _, help_lines, _ in table for line in help_lines[1:]),
               default=0)


def _summary(help_lines: list[str], column: int) -> str:
    """The summary a row of the entry point's help text states.

    One summary column aligns the help text: a continuation line is indented to
    it, and the first line states its summary from there. A command word that
    overflows the column carries its summary on the continuation lines alone,
    and one that stops short of the column leaves its summary a few spaces
    before it.
    """
    first = help_lines[0]
    parts = []
    if len(first) > column and first[column - 1] == " ":
        parts.append(first[column:].strip())
    parts += [line.strip() for line in help_lines[1:]]
    return " ".join(part for part in parts if part)


def _entry_commands(path: Path) -> list[tuple[str, str, bool]]:
    """The command table of the entry point, in help order.

    The module holds the table as a tuple of ``Command`` calls, so this reads
    the three literal arguments of each one: the name, the help lines, and
    whether the row is an alias.
    """
    import ast

    table: list[tuple[str, list[str], bool]] = []
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        if not isinstance(node, ast.Assign):
            continue
        if not any(isinstance(target, ast.Name) and target.id == "COMMANDS"
                   for target in node.targets):
            continue
        for call in node.value.elts:
            alias = any(keyword.arg == "alias"
                        and ast.literal_eval(keyword.value) is True
                        for keyword in call.keywords)
            table.append((ast.literal_eval(call.args[0]),
                          ast.literal_eval(call.args[1]), alias))

    column = _summary_column(table)
    return [(name, _summary(help_lines, column), alias)
            for name, help_lines, alias in table]


def _entry_cell(summary: str, alias: bool) -> str:
    """The summary cell of an entry point row, which marks an alias."""
    return f"{summary} (an alias)" if alias else summary


def _environment(path: Path) -> list[dict[str, str]]:
    """The environment surface, in the order the module stores the table.

    The module holds the table as a tuple of ``EnvVar`` calls, so this reads
    the five literal arguments of each one: the name, the axis, the kind, the
    default, and the note.
    """
    import ast

    table: list[dict[str, str]] = []
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        if not isinstance(node, ast.Assign):
            continue
        if not any(isinstance(target, ast.Name) and target.id == "ENV_VARS"
                   for target in node.targets):
            continue
        for call in node.value.elts:
            name, axis, kind, default, note = (
                ast.literal_eval(argument) for argument in call.args)
            table.append({"name": name, "axis": axis, "kind": kind,
                          "default": default, "note": note})
    return table


def _env_cells(entry: dict[str, str]) -> list[str]:
    """One row of the environment table, in column order.

    An empty default is the absence of one, so the cell says so with a dash
    rather than an empty pair of quotes.
    """
    default = entry["default"]
    return [f"`{entry['name']}`", f"`{entry['axis']}`", f"`{entry['kind']}`",
            f"`{default}`" if default else UNSET,
            _table_cell(entry["note"])]


def _table_cell(text: str) -> str:
    """A cell whose pipe is escaped, so that its row stays one row."""
    return text.replace("|", "\\|")


def _rows(body: str) -> list[list[str]]:
    """The data rows of a Markdown table, without its header and separator."""
    cells: list[list[str]] = []
    for line in body.splitlines():
        if not line.lstrip().startswith("|"):
            continue
        row = [cell.strip()
               for cell in re.split(r"(?<!\\)\|", line.strip().strip("|"))]
        if all(set(cell) <= set("-: ") for cell in row):
            continue
        cells.append(row)
    return cells[1:]


def _header(body: str) -> list[str]:
    """The cells of the header row of the first table in a region."""
    for line in body.splitlines():
        if not line.lstrip().startswith("|"):
            continue
        return [cell.strip()
                for cell in re.split(r"(?<!\\)\|", line.strip().strip("|"))]
    return []


def _config_name(cell: str) -> str:
    """The configuration name of the first cell of a table row."""
    name = cell.strip().strip("`").strip()
    if name.startswith("--config="):
        name = name[len("--config="):]
    if name.strip("_ ") in ("the default build", ""):
        return ""
    return name.strip().strip("_")


def _value(cell: str) -> str:
    return cell.strip().strip("`").strip().lower()


def _label(name: str) -> str:
    """The row label of a configuration, as the document writes it."""
    return f"`--config={name}`" if name else "_the default build_"


def _check_configurations(doc: str, text: str, default: dict[str, str],
                          overlay: dict[str, dict],
                          order: list[str]) -> list[str]:
    """Every row states exactly what its configuration sets.

    The row of the default build states the values of the unqualified lines,
    because those are what a build with no named configuration applies.
    """
    failures: list[str] = []
    region = _region(text, "build-configurations")
    if region is None:
        return [f"{doc}: no build-configurations region"]

    seen: set[str] = set()
    for row in _rows(region):
        if not row:
            continue
        name = _config_name(row[0])
        if name in seen:
            failures.append(f"{doc}: two rows for {_label(name)}")
        seen.add(name)
        if name and name not in order:
            failures.append(
                f"{doc}: row {_label(name)} names a configuration that "
                f"{BAZELRC} does not declare")
            continue
        if len(row) < 1 + len(BUILD_VALUES):
            failures.append(
                f"{doc}: row {_label(name)} holds {len(row)} cells, the table "
                f"needs {1 + len(BUILD_VALUES)}")
            continue
        values = default if not name else overlay.get(name, {})
        for offset, want in enumerate(_cells(values), start=1):
            got = row[offset]
            if _value(got) == _value(want):
                continue
            column = COLUMN[BUILD_VALUES[offset - 1]]
            if want == UNSET:
                failures.append(
                    f"{doc}: row {_label(name)} states {got} for {column}; "
                    f"the configuration sets none")
            else:
                failures.append(
                    f"{doc}: row {_label(name)} states {got}, the "
                    f"configuration sets {want}")

    if "" not in seen:
        failures.append(f"{doc}: no row for {_label('')}")
    for name in order:
        if name not in seen:
            failures.append(
                f"{doc}: no row for `--config={name}`, "
                f"which {BAZELRC} declares")
    return failures


def _check_table(doc: str, text: str, region: str, noun: str, source: str,
                 expected: list[tuple[str, str]]) -> list[str]:
    """A two-column table matches its source, in order and in text."""
    failures: list[str] = []
    body = _region(text, region)
    if body is None:
        return [f"{doc}: no {region} region"]

    rows = [(row[0].strip().strip("`"),
             (row[1] if len(row) > 1 else "").replace("\\|", "|"))
            for row in _rows(body) if len(row) > 1]
    names = [name for name, _ in rows]
    wanted = [name for name, _ in expected]
    if names != wanted:
        for index, (got, want) in enumerate(zip(names, wanted)):
            if got != want:
                failures.append(
                    f"{doc}: {noun} row {index + 1} is `{got}`, "
                    f"{source} has `{want}`")
                break
        else:
            extra = names[len(wanted):] or wanted[len(names):]
            failures.append(
                f"{doc}: {len(names)} {noun} rows, {source} has "
                f"{len(wanted)}; the difference starts at `{extra[0]}`")
        return failures

    for (name, cell), (_, want) in zip(rows, expected):
        if cell != want:
            failures.append(
                f"{doc}: {noun} `{name}` reads \"{cell}\", "
                f"{source} says \"{want}\"")
    return failures


def _check_commands(doc: str, text: str,
                    commands: list[tuple[str, str]]) -> list[str]:
    """The subcommand table matches the source, in order and in summary."""
    return _check_table(doc, text, "subcommands", "subcommand", COMMANDS,
                        commands)


def _check_entry_commands(doc: str, text: str,
                          commands: list[tuple[str, str, bool]]) -> list[str]:
    """The entry point's table matches its command table, row by row."""
    return _check_table(doc, text, "entry-point-subcommands", "command", ENTRY,
                        [(name, _entry_cell(summary, alias))
                         for name, summary, alias in commands])


def _profiles(root: Path) -> list[tuple[str, dict]]:
    """The declared profiles, in the order the file states them."""
    import json
    body = json.loads((root / PROFILES).read_text(encoding="utf-8"))
    return list(body["profiles"].items())


def _profile_cells(values: dict) -> list[str]:
    return [values.get("quota", UNSET), values.get("mem_high", UNSET),
            values.get("mem_max", UNSET), values.get("pids", UNSET),
            values.get("cpus", UNSET), values.get("runtime", UNSET)]


def _check_profiles(doc: str, text: str,
                    profiles: list[tuple[str, dict]]) -> list[str]:
    """The profile table states exactly what the profile file declares."""
    failures: list[str] = []
    region = _region(text, "sandbox-profiles")
    if region is None:
        return [f"{doc}: no sandbox-profiles region"]
    rows = _rows(region)
    names = [row[0].strip().strip("`") for row in rows if row]
    want = [name for name, _ in profiles]
    if names != want:
        for index, (got, expected) in enumerate(zip(names, want)):
            if got != expected:
                failures.append(
                    f"{doc}: profile row {index + 1} is `{got}`, "
                    f"{PROFILES} declares `{expected}`")
                break
        else:
            extra = names[len(want):] or want[len(names):]
            failures.append(
                f"{doc}: {len(names)} profile rows, {PROFILES} declares "
                f"{len(want)}; the difference starts at `{extra[0]}`")
        return failures
    for row, (name, values) in zip(rows, profiles):
        cells = _profile_cells(values)
        if [cell.strip() for cell in row[1:]] != cells:
            failures.append(
                f"{doc}: `{name}` states {row[1:7]}, {PROFILES} declares "
                f"{cells}")
    return failures


def _write_profiles(profiles: list[tuple[str, dict]]) -> str:
    lines = ["| Profile | CPUQuota | Mem high | Mem max | pids | affinity "
             "| wall clock |",
             "|---|---|---|---|---|---|---|"]
    lines += ["| `" + name + "` | " + " | ".join(_profile_cells(values)) + " |"
              for name, values in profiles]
    return "\n".join(lines)


def _check_env_vars(doc: str, text: str,
                    table: list[dict[str, str]]) -> list[str]:
    """The environment table states exactly what the module declares."""
    failures: list[str] = []
    region = _region(text, "environment-vars")
    if region is None:
        return [f"{doc}: no environment-vars region"]
    rows = [row for row in _rows(region) if row]
    names = [row[0].strip().strip("`") for row in rows]
    want = [entry["name"] for entry in table]
    if names != want:
        for index, (got, expected) in enumerate(zip(names, want)):
            if got != expected:
                failures.append(
                    f"{doc}: variable row {index + 1} is `{got}`, "
                    f"{ENVIRONMENT} has `{expected}`")
                break
        else:
            extra = names[len(want):] or want[len(names):]
            failures.append(
                f"{doc}: {len(names)} variable rows, {ENVIRONMENT} has "
                f"{len(want)}; the difference starts at `{extra[0]}`")
        return failures

    header = _header(region)
    if header != list(ENV_COLUMNS):
        failures.append(
            f"{doc}: the environment table is headed {header}, "
            f"not {list(ENV_COLUMNS)}")
    for row, entry in zip(rows, table):
        cells = _env_cells(entry)
        got = [cell.strip() for cell in row]
        if got != cells:
            failures.append(
                f"{doc}: `{entry['name']}` states {got}, "
                f"{ENVIRONMENT} supplies {cells}")
    return failures


def _write_env_vars(table: list[dict[str, str]]) -> str:
    lines = ["| " + " | ".join(ENV_COLUMNS) + " |",
             "|" + "---|" * len(ENV_COLUMNS)]
    lines += ["| " + " | ".join(_env_cells(entry)) + " |" for entry in table]
    return "\n".join(lines)


def _region(text: str, name: str) -> str | None:
    for match in REGION.finditer(text):
        if match.group("name") == name:
            return match.group("body")
    return None


def _write_subcommands(commands: list[tuple[str, str]]) -> str:
    lines = ["| Subcommand | Purpose |", "|---|---|"]
    lines += [f"| `{name}` | {summary} |" for name, summary in commands]
    return "\n".join(lines)


def _write_entry_subcommands(commands: list[tuple[str, str, bool]]) -> str:
    lines = ["| Command | Summary |", "|---|---|"]
    lines += [f"| `{name}` | {_table_cell(_entry_cell(summary, alias))} |"
              for name, summary, alias in commands]
    return "\n".join(lines)


def _write_configurations(default: dict[str, str], overlay: dict[str, dict],
                          order: list[str]) -> str:
    """The configuration table, generated from the tracked configuration."""
    lines = ["| Configuration | "
             + " | ".join(COLUMN[key] for key in BUILD_VALUES) + " |",
             "|" + "---|" * (len(BUILD_VALUES) + 1)]
    rows = [(_label(""), _cells(default))]
    rows += [(f"`--config={name}`", _cells(overlay.get(name, {})))
             for name in order]
    for label, cells in rows:
        lines.append("| " + " | ".join([label, *cells]) + " |")
    return "\n".join(lines)


def _replace_region(text: str, name: str, body: str) -> str:
    def swap(match: re.Match) -> str:
        if match.group("name") != name:
            return match.group(0)
        return (f"<!-- BEGIN GENERATED: {name} -->\n{body}\n"
                f"<!-- END GENERATED: {name} -->")

    return REGION.sub(swap, text)


def _check_regions(root: Path) -> list[str]:
    """The generated tables agree with the tree, document by document."""
    failures: list[str] = []
    commands = _commands(root / COMMANDS)
    entry_commands = _entry_commands(root / ENTRY)
    variables = _environment(root / ENVIRONMENT)
    default, overlay, order = _configurations(
        (root / BAZELRC).read_text(encoding="utf-8").splitlines())

    for name, doc in sorted(REGIONS.items()):
        path = root / doc
        if not path.is_file():
            failures.append(f"{doc}: missing")
            continue
        text = path.read_text(encoding="utf-8")
        if name == "subcommands":
            failures += _check_commands(doc, text, commands)
        elif name == "entry-point-subcommands":
            failures += _check_entry_commands(doc, text, entry_commands)
        elif name == "build-configurations":
            failures += _check_configurations(doc, text, default, overlay, order)
        elif name == "sandbox-profiles":
            failures += _check_profiles(doc, text, _profiles(root))
        elif name == "environment-vars":
            failures += _check_env_vars(doc, text, variables)
    return failures


def _write_regions(root: Path) -> list[str]:
    """Rewrite every generated region, and name the documents it changed."""
    commands = _commands(root / COMMANDS)
    default, overlay, order = _configurations(
        (root / BAZELRC).read_text(encoding="utf-8").splitlines())
    bodies = {
        "subcommands": _write_subcommands(commands),
        "entry-point-subcommands": _write_entry_subcommands(
            _entry_commands(root / ENTRY)),
        "build-configurations": _write_configurations(default, overlay, order),
        "sandbox-profiles": _write_profiles(_profiles(root)),
        "environment-vars": _write_env_vars(_environment(root / ENVIRONMENT)),
    }

    changed: list[str] = []
    for name, doc in sorted(REGIONS.items()):
        path = root / doc
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8")
        updated = _replace_region(text, name, bodies[name])
        if updated != text:
            path.write_text(updated, encoding="utf-8")
            if doc not in changed:
                changed.append(doc)
    return changed


def _report(failures: list[str]) -> int:
    for failure in failures:
        print(failure)
    return 1 if failures else 0


def main(argv: list[str]) -> int:
    root = REPO_ROOT
    mode = "check"
    argument = iter(argv)
    for flag in argument:
        if flag in ("--check", "--check-all", "--write"):
            mode = flag[2:]
        elif flag in ("-h", "--help"):
            print(__doc__)
            return 0
        elif flag == "--root":
            root = Path(next(argument, "")).resolve()
        elif flag.startswith("--root="):
            root = Path(flag[len("--root="):]).resolve()
        else:
            print(f"doc_facts: unknown argument {flag}", file=sys.stderr)
            return 2

    if not (root / DOC).is_file():
        print(f"{DOC}: missing", file=sys.stderr)
        return 1

    if mode == "write":
        changed = _write_regions(root)
        for doc in changed:
            print(f"{doc}: rewrote the marked regions")
        if not changed:
            print(f"{DOC}: the marked regions already agree with the tree")
        return 0

    failures = _check_regions(root)
    violations = _violations(root)

    if mode == "check-all":
        failures += [violation.message for violation in violations]
        if not failures:
            print("the documents agree with the tree")
        return _report(failures)

    pending = [violation for violation in violations
               if violation.rule in PENDING]
    for violation in violations:
        if violation.rule not in PENDING:
            failures.append(violation.message)

    if not failures:
        if PENDING:
            print(f"the documents agree with the tree; {len(pending)} "
                  f"violations sit in {len(PENDING)} pending rules")
        else:
            print("the documents agree with the tree; every rule is enforced")
    return _report(failures)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
