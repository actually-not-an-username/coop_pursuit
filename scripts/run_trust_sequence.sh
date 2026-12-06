#!/usr/bin/env bash
# Runs the two trust experiments one after the other (consensus first, then oracle).
# Each uses its own folder's run_rmio_seeds.sh (train -> sweep -> joint analysis); the oracle run's
# final analysis therefore includes plain RMIO, consensus, oracle and MAPPO.
# Usage (from anywhere): bash scripts/run_trust_sequence.sh [FIRST LAST JOBS]   (default 1 50 16)
# Restartable: finished runs and sweeps are skipped.
set -u
HERE="$(cd "$(dirname "$0")/.." && pwd)"
PARENT="$(dirname "$HERE")"
ARGS=("${1:-1}" "${2:-50}" "${3:-16}")
for exp in trustconsensus-experiment trustv2-experiment; do
  echo "=== $(date '+%F %T') start $exp ${ARGS[*]}"
  (cd "$PARENT/$exp" && bash scripts/run_rmio_seeds.sh "${ARGS[@]}") || { echo "$exp failed"; exit 1; }
  echo "=== $(date '+%F %T') done $exp"
done
