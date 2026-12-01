# tools/bootstrap/ — the host toolchain, and the pins that describe it

One script and one pin file. The script installs the four host tools a clean
machine needs, without root. The pin file states which version each one is.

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
| `download` | A user-space install: `url`, `sha256`, `dest`, and for an archive `unpack = "zip"` with a `member` |
| `root` | Recipe lines that the script prints and never runs |

Two rules hold the file honest. Every `download` carries a sha256, and every
entry states either a `download` or a `root` recipe. `bootstrap_test.py` checks
both, beside the document and the command table.

## Run it

```bash
python3 tools/bootstrap/bootstrap.py check
python3 tools/bootstrap/bootstrap.py install
python3 tools/bootstrap/bootstrap.py install --from /media/usb
python3 tools/bootstrap/bootstrap.py install --dry-run --json
```

`--write-profile` appends the install prefix to `~/.profile` once, and
`--warm` runs one build through `tools/nanochat` afterwards, so the sandbox and
the build lock still apply.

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
