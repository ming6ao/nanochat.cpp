#!/usr/bin/env bash
# The fast, host-independent gates of the merge gate (AGENTS.md 5.5), in order,
# on one host.
#
#   tools/ci/gates.sh
#
# Every gate goes through tools/nanochat, which supplies the pinned tools. The
# set is deliberately the two gates that need no compiler: the toolchain report
# and the style gate. Everything that compiles or runs a test is a separate gate
# with its own trigger, because the CPU suite takes minutes and some of its
# tests read host state that a shared runner does not have:
#
#   tools/nanochat test                                  # the integrator's CPU gate
#   tools/nanochat test --config=cudasim --suite graph   # a wave boundary
#   tools/nanochat test --profile h100                   # a kernel change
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
