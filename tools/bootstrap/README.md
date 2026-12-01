# tools/bootstrap/ — the host toolchain, and the pins that describe it

One script and one pin file. The script installs the host tools a clean machine
needs, without root, and prints the description of each entry that the host
supplies itself. The pin file states which version each one is.

Read `docs/prerequisites.md` first. It is the document; this file is the note a
person editing the directory needs.

## The two files

| File | Subject |
|---|---|
| `toolchain.toml` | The pins: one entry per host tool, with the rule that compares a version, the gate that needs it, and the recipe that satisfies it |
| `bootstrap.py` | The installer and the checker, standard library only |

`toolchain.toml` holds four entries because the rest of the tree owns its pins:
`.bazelversion` holds the Bazel version, `MODULE.bazel.lock` holds the module
graph, and `python/pyproject.toml` holds the Python distribution. A row that
repeats one of those is a defect.

## The entry schema

| Key | Meaning |
|---|---|
| `name` | The name a report and a document use |
| `pin` | The version, as a string |
| `enforce` | `exact` compares for equality; `minimum` accepts that version or later |
| `needed_by` | The `tools/nanochat` command that needs it; the test refuses a name the command table does not hold |
| `detect` | `binary`, resolved on `PATH`; optional `args` and `pattern`, where the first match group is the version |
| `download` | A user-space install: `url`, `sha256`, `dest`, and for an archive `unpack = "zip"` with a `member`. A `dest` states `{local}` for the repository-local directory |
| `host` | A step the host supplies itself, as one description. The script prints it and runs no installer for it |
| `packages` | The Ubuntu packages that satisfy the entry. The script turns them into a command for this host, so the pin file states no manager |

Two rules hold the file honest. Every `download` carries a sha256, and every
entry states how this host satisfies it: a `download`, a `packages` list, or a
`host` description. A third rule keeps the file free of commands: no entry names
a package manager, so the script owns the one command and the pin file owns the
package names. `bootstrap_test.py` checks all three, beside the document and
the command table.

## Run it

```bash
python3 tools/bootstrap/bootstrap.py check
python3 tools/bootstrap/bootstrap.py install
python3 tools/bootstrap/bootstrap.py install --from /media/usb
python3 tools/bootstrap/bootstrap.py install --dry-run --json
```

`--warm` runs one build through `tools/nanochat` afterwards, so the sandbox and
the build lock still apply.

## Where an install writes

One directory per checkout: `.nanochat/` at the top of the tree. It holds
`toolchain/bin` and this script's log, and it is where the rest of the host
artifacts live: `bazelrc` for the tracked `.bazelrc`, `profiles/` for the
profiling loop, and `compile_commands.json` for the editor.

A host that ran an older bootstrap keeps those artifacts at the checkout root.
`check` reports each one with the path it belongs at, and `install` fails while
one remains. The script carries the `LEGACY` table and no code that moves a
file: it writes in the local directory only.

`NANOCHAT_LOCAL_DIR` names another directory, which is the repair for a
read-only checkout, a `noexec` mount, or a host that shares one directory
across checkouts. The script installs, then reads that directory before
`PATH`, so a fresh install never reports `missing`.

`tools/nanochat` prepends the same directory to `PATH`, so no caller edits a
shell file. `python/nanochat_cpp/paths.py` states the default and the variable a
second time, because this script imports nothing from the tree;
`bootstrap_test.py` compares the two and fails when they drift.

## Why this is not a `tools/nanochat` command

The entry point runs a tree that already builds. This script runs before Bazel
exists, and it installs software, which is a different trust model. `doctor`
names it in the fix line instead, so a person still finds one command.

## Refreshing a pin

1. Change `pin` and, for a download, `url` and `sha256` in `toolchain.toml`.
2. Change the number in `docs/prerequisites.md`.
3. Run `tools/nanochat lint` and `python3 tools/bootstrap/bootstrap_test.py`.

The formatter is the one pin that also appears in code, as
`REQUIRED_CLANG_FORMAT` in `python/nanochat_cpp/lint.py`. Change it there in the
same edit, or the gate fails on the version it was given.
