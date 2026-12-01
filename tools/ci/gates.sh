#!/usr/bin/env bash
# The fast CPU gates of the merge gate (AGENTS.md 5.5), in order, on one host.
#
#   tools/ci/gates.sh
#
# Every gate goes through tools/nanochat, which applies the sandbox and the
# build lock. The set is the fast, reliable one: the toolchain report, the style
# gate, and the CPU test suite. Everything slower earns its own trigger and is
# not here, so the per-commit gate stays a few minutes:
#
#   tools/nanochat test --config=cudasim --suite graph   # a wave boundary
#   tools/nanochat test --profile h100                   # a kernel change
#
# A host without the CUDA toolkit prints the toolchain report and runs the CPU
# suite, which is the set it can build, instead of failing on the device one.
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/../.."

toolkit=0
if command -v nvcc >/dev/null 2>&1; then
  toolkit=1
fi

step() { printf '\n=== %s ===\n' "$1" >&2; }

# The toolchain report. With a toolkit the four pins must all be satisfied, so
# `--strict` fails the gate on an absent one. Without a toolkit the two root
# recipes are expected, so the report is printed and not enforced.
step doctor
if [ "${toolkit}" -eq 1 ]; then
  tools/nanochat doctor --strict
else
  tools/nanochat doctor
fi

step lint
tools/nanochat lint

# The CPU suite: `//:host_tests`, which is every test this host can build without
# the toolkit. It carries the unit, oracle, parity, and emulation tests, and the
# two document gates, in a few minutes.
step test
tools/nanochat test
