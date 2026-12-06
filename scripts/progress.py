"""Progress of the trust experiments (consensus, then oracle), readable at a glance.

Usage:  python scripts/progress.py            one snapshot
        python scripts/progress.py --watch    refresh every 60 s (Ctrl+C to stop)
        python scripts/progress.py --watch 300

Reads only files the runs write (training folders, learning curves, sweep logs, launcher log);
safe to run at any time, changes nothing.
"""
import csv
import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime, timedelta

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # this experiment folder
PARENT = os.path.dirname(HERE)
EXPERIMENTS = [("consensus", "trustconsensus-experiment", "rmio-consensus"),
               ("oracle", "trustv2-experiment", "rmio-oracle")]
SEEDS = range(1, 51)
CONDITIONS = 21
TARGET, CAP = 2048, 4096


def last_row(path):
    try:
        with open(path, newline="") as f:
            rows = list(csv.DictReader(f))
        return rows[-1] if rows else None
    except OSError:
        return None


def running_processes():
    cmd = ("Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | "
           "Where-Object { $_.CommandLine -match 'main.py (train|sweep)' } | "
           "ForEach-Object { $_.CommandLine }")
    try:
        out = subprocess.run(["powershell", "-NoProfile", "-Command", cmd], capture_output=True,
                             text=True, timeout=60).stdout
    except Exception:
        return None
    return [line for line in out.splitlines() if line.strip()]


def fmt_h(seconds):
    return f"{seconds / 3600:.1f} h"


def experiment_status(name, folder, prefix):
    runs = os.path.join(PARENT, folder, "runs")
    trained, training, durations = [], [], []
    for s in SEEDS:
        d = os.path.join(runs, f"{prefix}_n3_fleeing-p0.5_s{s}")
        summary = os.path.join(d, "training_summary.json")
        if os.path.isfile(summary):
            with open(summary) as f:
                info = json.load(f)
            trained.append((s, info))
            durations.append(info["wall_time_s"])
        elif os.path.isdir(d):
            row = last_row(os.path.join(d, "learning_curve.csv"))
            training.append((s, row))
    swept, sweeping = [], []
    for s in SEEDS:
        csv_path = os.path.join(runs, "sweep", f"{prefix}_n3_fleeing-p0.5_s{s}__best.csv")
        log = os.path.join(runs, "logs",
                           f"sweep_--checkpoint_runs_{prefix}_n3_fleeing-p0.5_s{s}_best_actor.pt.log")
        done_conditions = 0
        if os.path.isfile(log):
            with open(log, errors="ignore") as f:
                done_conditions = sum(1 for line in f if re.search(r"fill=\w+: capture", line))
        if done_conditions >= CONDITIONS or (os.path.isfile(csv_path) and not os.path.isfile(log)):
            swept.append(s)
        elif os.path.isfile(csv_path) or done_conditions:
            sweeping.append((s, done_conditions))
    return dict(name=name, folder=folder, runs=runs, trained=trained, training=training,
                durations=durations, swept=swept, sweeping=sweeping,
                analysis=os.path.isfile(os.path.join(runs, "analysis", "table1_main_results.md")))


def bar(done, total, width=30):
    filled = int(width * done / total) if total else 0
    return "[" + "#" * filled + "." * (width - filled) + f"] {done}/{total}"


def report():
    lines = [f"Trust experiments progress  ({datetime.now():%Y-%m-%d %H:%M})", ""]
    procs = running_processes()
    for name, folder, prefix in EXPERIMENTS:
        st = experiment_status(name, folder, prefix)
        n_tr, n_sw = len(st["trained"]), len(st["swept"])
        if not os.path.isdir(st["runs"]):
            stage = "not started"
        elif st["analysis"] and n_sw == len(SEEDS):
            stage = "DONE (analysis written)"
        elif n_tr < len(SEEDS):
            stage = "training"
        elif n_sw < len(SEEDS):
            stage = "sweeping"
        else:
            stage = "analysis"
        lines.append(f"== {name.upper()}  ({folder})  -> {stage}")
        lines.append(f"   trained  {bar(n_tr, len(SEEDS))}")
        lines.append(f"   swept    {bar(n_sw, len(SEEDS))}")
        if st["trained"]:
            reached = sum(1 for _, i in st["trained"] if i.get("reached_threshold"))
            extended = sum(1 for _, i in st["trained"] if i.get("extended"))
            mean_val = sum(i["best_noloss_validation"] for _, i in st["trained"]) / n_tr
            lines.append(f"   finished runs: reached 75% {reached}/{n_tr}, extended {extended}, "
                         f"mean best validation {mean_val:.0%}, mean time {fmt_h(sum(st['durations']) / n_tr)}")
        for s, row in st["training"]:
            if row is None:
                lines.append(f"   seed {s:>2}: starting (no validation yet)")
                continue
            ep, tgt = int(row["episode"]), int(float(row["target_episodes"]))
            lines.append(f"   seed {s:>2}: episode {ep}/{tgt} ({ep / tgt:.0%}), "
                         f"val no-loss {float(row['val_capture_noloss']):.0%}, "
                         f"blackout {float(row['val_capture_blackout']):.0%}, "
                         f"running {fmt_h(float(row['wall_time_s']))}")
        for s, k in st["sweeping"]:
            lines.append(f"   seed {s:>2}: sweep {k}/{CONDITIONS} conditions")
        if st["durations"] and n_tr < len(SEEDS):
            # rough: remaining runs x mean run time / parallel runs (16)
            remaining = len(SEEDS) - n_tr
            eta = remaining * (sum(st["durations"]) / n_tr) / 16
            lines.append(f"   rough time left for training: ~{fmt_h(eta)} (16 in parallel)")
        lines.append("")
    if procs is not None:
        n_train = sum("main.py train" in p for p in procs)
        n_sweep = sum("main.py sweep" in p for p in procs)
        lines.append(f"Processes now (machine-wide): {n_train} training, {n_sweep} sweeping")
    found = False
    for _, folder, _ in EXPERIMENTS:
        for name in ("trust_sequence.log", "trust_launcher.log"):
            log = os.path.join(PARENT, folder, name)
            if not os.path.isfile(log):
                continue
            found = True
            with open(log, errors="ignore") as f:
                tail = [l.rstrip() for l in f if l.strip() and "warn" not in l.lower()][-5:]
            stamp = datetime.fromtimestamp(os.path.getmtime(log))
            lines.append(f"Launcher log {folder}/{name} (last written {stamp:%m-%d %H:%M}):")
            lines += ["   " + l for l in tail]
            if any("FAILED" in l for l in tail):
                lines.append(f"   !! a step FAILED: see {folder}/runs/logs/")
    if not found:
        lines.append("Launcher logs: none yet (nothing started)")
    return "\n".join(lines)


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "--watch":
        interval = int(sys.argv[2]) if len(sys.argv) > 2 else 60
        while True:
            text = report()
            os.system("cls" if os.name == "nt" else "clear")
            print(text)
            print(f"\n(refreshing every {interval} s; Ctrl+C to stop)")
            time.sleep(interval)
    print(report())


if __name__ == "__main__":
    main()
