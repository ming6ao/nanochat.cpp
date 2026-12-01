#!/usr/bin/env bash
# The CPU gates of the merge gate (AGENTS.md 5.5), in order, on one host.
#
#   tools/ci/gates.sh
#
# Every gate goes through tools/nanochat, which applies the sandbox and the
# build lock. A host without the CUDA toolkit skips the device compile instead
# of failing on it.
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

step test
tools/nanochat test

# The graph, on the emulated backend (docs/testing.md, the emulation tier). It
# runs the real model from the device sources and compares it against the same
# committed fixture the CPU oracle reads, so it is the one leg that proves the
# backend and not only the seam. It earns a wave boundary and not every commit:
# it costs about two minutes, and the images it exercises move at a wave.
step "test --config=cudasim --suite graph"
tools/nanochat test --config=cudasim --suite graph

# The declared device. With a toolkit the device backend compiles at sm_90 and
# bf16 first; then every suite answers as h100 through the reference engine.
if [ "${toolkit}" -eq 1 ]; then
  step "test --profile h100"
  tools/nanochat test --profile h100
else
  step "test --profile h100 --no-compile"
  tools/nanochat test --profile h100 --no-compile
fi
