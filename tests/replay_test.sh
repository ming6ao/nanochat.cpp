#!/bin/sh
# The seam replay, per feature set. The clauses are `docs/testing.md`.
#
# One process states one feature set (`ops.cc` caches the capability answer), so
# this script runs the payload once per set, and once with a fault injected. The
# payload owns the schedule, verdict, fault and budget clauses; this script owns
# the feature-set clause, which reads the `recorded:` line the payload prints.

set -eu

root="${TEST_SRCDIR:-}"
if [ -n "$root" ]; then
  root="$root/${TEST_WORKSPACE:-_main}"
else
  root=$(cd "$(dirname "$0")/.." && pwd)
fi
payload="$root/tests/replay_payload"

fail=0

# `check MASK RMS QKPREP CLASSIFIER`, where a count is an exact value or `+` for
# "at least one". The feature bits are `include/nanochat/tensor.h`.
check() {
  mask="$1"
  rms="$2"
  qk="$3"
  cls="$4"
  out=$(NANOCHAT_REPLAY_FEATURES="$mask" "$payload") || fail=1
  printf '%s\n' "$out"
  recorded=$(printf '%s\n' "$out" | grep '^recorded: ' | head -1)
  if [ -z "$recorded" ]; then
    echo "replay_test: the run printed no record summary"
    fail=1
    return
  fi
  for pair in "rms_norm=$rms" "qk_prep=$qk" "classifier=$cls"; do
    name=${pair%%=*}
    want=${pair#*=}
    case "$want" in
      '+')
        if ! printf '%s\n' "$recorded" | grep -q "$name=[1-9]"; then
          echo "replay_test: $name is absent, and mask $mask must reach it"
          fail=1
        fi
        ;;
      *)
        if ! printf '%s\n' "$recorded" | grep -q "$name=$want "; then
          echo "replay_test: $name is not $want under mask $mask"
          fail=1
        fi
        ;;
    esac
  done
}

# Clause 4. `0x800`, `0x1000`, `0x4000`, and `0x8000` are the RmsNorm, QkPrep,
# Classifier, and ValueGate override bits. One run with every bit clear states
# the composition path for all of them, and one run with the three bits that
# carry a branch in `src/graph/ops.cc` set states the fused path; the value gate
# rides the same run so its family is exercised too.
check 0x0 0 0 0
check 0x7800 + + +

# Clause 3: the injected fault must fail the run, and the failure must be the
# report naming the injected call.
fault_out=$(NANOCHAT_REPLAY_FAULT=1 "$payload" 2>&1) && {
  echo "replay_test: a corrupted record passed the comparison"
  fail=1
}
printf '%s\n' "$fault_out"
if ! printf '%s\n' "$fault_out" | grep -q '^fault: step 1 call .*'; then
  echo "replay_test: the run named no injected call"
  fail=1
fi
if printf '%s\n' "$fault_out" | grep -q 'did not name the injected call'; then
  echo "replay_test: the report diverged somewhere else"
  fail=1
fi

if [ "$fail" -ne 0 ]; then
  echo "replay_test: FAILED"
  exit 1
fi
echo "replay_test: every clause holds"
