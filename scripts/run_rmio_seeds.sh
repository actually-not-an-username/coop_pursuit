#!/usr/bin/env bash
# RMIO seeds for the blackout experiment (same protocol as the MAPPO experiment's run_seeds*.sh):
# trains RMIO for seeds FIRST..LAST (settings in config.env; TRUST_MODE picks plain / oracle /
# consensus), sweeps each run's best checkpoint, then runs the analysis over these runs together
# with every other experiment folder that exists (MAPPO, plain RMIO, the other trust variant).
# Normally started from trust.py / TRUST.cmd (menu), which runs it in the background without a window.
# - keeps the number of `python main.py train|sweep` processes on the machine (any launcher) <= JOBS
# - PYTHON: interpreter to use (default `python`); works on Windows (Git Bash), macOS and Linux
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
PY=${PYTHON:-python}   # trust.py passes the interpreter it runs under (so venvs / non-PATH Pythons work)
PS="${SYSTEMROOT:-C:/Windows}/System32/WindowsPowerShell/v1.0/powershell.exe"

count() {  # running main.py jobs matching $1 (train|sweep), machine-wide; one per job (a venv's
           # python.exe launcher and the interpreter it starts are counted once)
  if [ -f "$PS" ]; then
    "$PS" -NoProfile -NonInteractive -c "\$p = @(Get-CimInstance Win32_Process -Filter \"Name like 'python%'\" | Where-Object { \$_.CommandLine -match 'main.py ($1)' }); \$ids = \$p.ProcessId; @(\$p | Where-Object { \$ids -notcontains \$_.ParentProcessId }).Count" | tr -d '\r'
  else
    ps -eo pid=,ppid=,args= | awk -v pat="main[.]py ($1)" '
      $0 ~ pat && $3 ~ /python/ { pid[$1] = $2 } END { n = 0; for (p in pid) if (!(pid[p] in pid)) n++; print n }'
  fi
}
throttle() { while [ "$(count 'train|sweep')" -ge "$JOBS" ]; do sleep 30; done; }
wait_all() { while [ "$(count "$1")" -gt 0 ]; do sleep 60; done; }
run() { echo "$(date '+%m-%d %H:%M') start: $*"; "$PY" main.py "$@" > "runs/logs/$(echo "$*" | tr ' /' '__').log" 2>&1 \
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
# ${others[@]+...}: an empty array is "unbound" under set -u in bash < 4.4 (macOS ships bash 3.2)
echo "$(date '+%m-%d %H:%M') analysis over: runs ${others[*]+${others[*]}}"
"$PY" scripts/analyze_sweep.py --runs runs ${others[@]+"${others[@]}"} --out runs/analysis || echo "analysis FAILED"
echo "$(date '+%m-%d %H:%M') All done."
