#!/usr/bin/env bash
# RMIO seeds for the blackout experiment (same protocol as the MAPPO experiment's run_seeds*.sh):
# trains RMIO for seeds FIRST..LAST (settings in config.env; TRUST_MODE picks plain / oracle /
# consensus), sweeps each run's best checkpoint, then runs the analysis over these runs together
# with every other experiment folder that exists (MAPPO, plain RMIO, the other trust variant).
# - keeps the number of `python main.py train|sweep` processes on the machine (any launcher) <= JOBS
# - restartable: a seed whose training_summary.json / sweep CSV exists is skipped, and runs left
#   without training_summary.json (crashed / killed) are retrained
# Usage: bash scripts/run_rmio_seeds.sh FIRST LAST [max_parallel_jobs]
#   NOCORR=1    also sweep each best checkpoint with the corrector off (method rmio_nocorr)
#   MAPPO_RUNS  MAPPO runs folder for the joint analysis
#               (default ../../Neu Proj Folder/coop_pursuit_experiment/runs)
#   OTHER_RUNS  other RMIO run folders for the joint analysis (default: ../develop/runs and the
#               trust experiment folders next to this one, whichever exist)
set -euo pipefail
cd "$(dirname "$0")/.."
FIRST=${1:?first seed}
LAST=${2:?last seed}
JOBS=${3:-16}
NOCORR=${NOCORR:-0}
MAPPO_RUNS=${MAPPO_RUNS:-"../../Neu Proj Folder/coop_pursuit_experiment/runs"}
TRUST=$(grep -E '^TRUST_MODE=' config.env | cut -d= -f2 | tr -d '
" ')
VARIANT="rmio${TRUST:+-$TRUST}"; [ "$TRUST" = none ] && VARIANT=rmio   # must match main.py variant_label()
PREFIX="${VARIANT}_n3_fleeing-p0.5"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2   # same as the MAPPO launchers
# CPU only: 10 concurrent CUDA processes crashed the PC (0x133 DPC_WATCHDOG_VIOLATION) on 2026-11-23.
export CUDA_VISIBLE_DEVICES=-1               # "-1", not empty: Windows drops empty env vars
mkdir -p runs/logs
PS=/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe

count() {  # running main.py processes matching $1 (train|sweep), machine-wide
  "$PS" -NoProfile -c "@(Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | Where-Object { \$_.CommandLine -match 'main.py ($1)' }).Count" | tr -d '\r'
}
throttle() { while [ "$(count 'train|sweep')" -ge "$JOBS" ]; do sleep 30; done; }
wait_all() { while [ "$(count "$1")" -gt 0 ]; do sleep 60; done; }
run() { echo "$(date '+%m-%d %H:%M') start: $*"; python main.py "$@" > "runs/logs/$(echo "$*" | tr ' /' '__').log" 2>&1 \
          || echo "$(date '+%m-%d %H:%M') FAILED: $*"; }
dir() { echo "runs/${PREFIX}_s${1}"; }
launch_train() { throttle; run train --seed "$1" & sleep 10; }

echo "$(date '+%m-%d %H:%M') $VARIANT seeds $FIRST-$LAST, $JOBS parallel jobs"
for seed in $(seq "$FIRST" "$LAST"); do
  [ -f "$(dir "$seed")/training_summary.json" ] && continue
  launch_train "$seed"
done
wait_all train
echo "$(date '+%m-%d %H:%M') training done (first pass)"

for seed in $(seq "$FIRST" "$LAST"); do        # crashed / killed runs
  [ -f "$(dir "$seed")/training_summary.json" ] && continue
  echo "$(date '+%m-%d %H:%M') retraining incomplete $(dir "$seed")"
  launch_train "$seed"
done
wait_all train
echo "$(date '+%m-%d %H:%M') training done"

for seed in $(seq "$FIRST" "$LAST"); do
  ckpt="$(dir "$seed")/best_actor.pt"
  [ -f "$ckpt" ] || { echo "missing $ckpt"; continue; }
  if [ ! -f "runs/sweep/${PREFIX}_s${seed}__best.csv" ]; then
    throttle; run sweep --checkpoint "$ckpt" & sleep 10
  fi
  if [ "$NOCORR" = 1 ] && [ ! -f "runs/sweep/${PREFIX}_s${seed}__best_nocorr.csv" ]; then
    throttle; run sweep --checkpoint "$ckpt" --no-correction & sleep 10
  fi
done
wait_all sweep
echo "$(date '+%m-%d %H:%M') sweep done"

here=$(basename "$PWD")
others=()
if [ -n "${OTHER_RUNS:-}" ]; then read -r -a others <<< "$OTHER_RUNS"
else for d in ../develop/runs ../trustconsensus-experiment/runs ../trustv2-experiment/runs; do
       [ "$d" = "../$here/runs" ] || { [ -d "$d/sweep" ] && others+=("$d"); }; done; fi
[ -d "$MAPPO_RUNS" ] && others+=("$MAPPO_RUNS") || echo "MAPPO runs not found at $MAPPO_RUNS"
[ -d "$MAPPO_RUNS" ] || [ -f runs/sweep/random_n3_fleeing-p0.5.csv ] || run sweep --random
echo "$(date '+%m-%d %H:%M') analysis over: runs ${others[*]}"
python scripts/analyze_sweep.py --runs runs "${others[@]}" --out runs/analysis || echo "analysis FAILED"
echo "$(date '+%m-%d %H:%M') All done."
