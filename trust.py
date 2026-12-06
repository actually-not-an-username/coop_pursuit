"""Control panel for the trust experiment in THIS folder (TRUST_MODE in config.env).

trustconsensus-experiment/ = consensus, trustv2-experiment/ = oracle; both folders have the same
menu. "This experiment" means the one in the folder you started it from.

Double-click TRUST.cmd (or run `python trust.py`) for a menu, or use it directly:
    python trust.py start [this|both|consensus|oracle]   start through Task Scheduler (asks to confirm;
                                                       default: this folder's experiment)
    python trust.py progress [--watch [SECONDS]]     progress snapshot / live view
    python trust.py stop                             stop the launcher and its training/sweep jobs
"""
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = os.path.join(HERE, "scripts")
sys.path.insert(0, SCRIPTS)
import progress  # noqa: E402  (scripts/progress.py)

MODES = {"both": "sequence", "consensus": "consensus", "oracle": "oracle"}
LAUNCHER_MATCH = "'run_trust_sequence|launch_trust_sequence|run_rmio_seeds|launch_rmio_seeds'"


def this_mode():
    with open(os.path.join(HERE, "config.env")) as f:
        for line in f:
            if line.startswith("TRUST_MODE="):
                return line.split("=", 1)[1].strip().strip('"')
    raise SystemExit("TRUST_MODE not set in config.env")


THIS = this_mode()          # "consensus" or "oracle"


def ps(command):
    return subprocess.run(["powershell", "-NoProfile", "-Command", command],
                          capture_output=True, text=True).stdout.strip()


def confirm(question):
    return input(f"{question} [y/N] ").strip().lower() in {"y", "yes"}


def launchers_running():
    out = ps("@(Get-CimInstance Win32_Process | Where-Object { $_.Name -match '^(bash|cmd)[.]exe$' "
             f"-and $_.CommandLine -match {LAUNCHER_MATCH} }}).Count")
    return int(out or 0)


def start(which="this"):
    which = THIS if which == "this" else which
    if which not in MODES:
        print(f"unknown experiment {which!r}; choose from {', '.join(MODES)}")
        return
    print(progress.report())
    if launchers_running():
        print("\nA launcher is already running (see progress above). Stop it first (menu: Stop).")
        return
    if not confirm(f"\nStart '{which}' now? Training uses up to 16 CPU jobs for many hours."):
        print("Not started.")
        return
    subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File",
                    os.path.join(SCRIPTS, "start_trust.ps1"), MODES[which]])


def stop():
    launchers = launchers_running()
    jobs = ps("@(Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | Where-Object "
              "{ $_.CommandLine -match 'main.py (train|sweep)' }).Count")
    print(f"Found {launchers or 0} launcher processes and {jobs or 0} training/sweep processes.")
    print("Note: training/sweep processes are matched machine-wide (incl. any other experiment's).")
    if not confirm("Stop them? Unfinished seeds restart from scratch next time."):
        print("Nothing stopped.")
        return
    ps("schtasks /End /TN ECE780_trust 2>$null; schtasks /End /TN ECE780_trust_fast 2>$null")
    # launchers first, so they cannot start new jobs, then the jobs
    ps("Get-CimInstance Win32_Process | Where-Object { $_.Name -match '^(bash|cmd)[.]exe$' -and $_.CommandLine -match "
       "'run_trust_sequence|launch_trust_sequence|run_rmio_seeds|launch_rmio_seeds' } | "
       "ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }")
    ps("Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | Where-Object "
       "{ $_.CommandLine -match 'main.py (train|sweep)' } | "
       "ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }")
    print("Stopped. Run 'start' again to resume (finished seeds and sweeps are kept).")


def show_progress(args):
    if args and args[0] == "--watch":
        sys.argv = ["progress.py"] + args
        try:
            progress.main()
        except KeyboardInterrupt:
            pass
    else:
        print(progress.report())


def menu():
    while True:
        print(f"\n=== Trust experiment: {THIS.upper()}  (this folder: {os.path.basename(HERE)}) ===")
        print(f" 1  Start {THIS} (this experiment only)")
        print(" 2  Start both in sequence (consensus, then oracle)")
        print(" 3  Progress (snapshot, both experiments)")
        print(" 4  Progress (live, refresh every 60 s; Ctrl+C to return)")
        print(" 5  Stop everything")
        print(" q  Quit (runs keep going in the background)")
        choice = input("> ").strip().lower()
        if choice == "1":
            start("this")
        elif choice == "2":
            start("both")
        elif choice == "3":
            show_progress([])
        elif choice == "4":
            show_progress(["--watch", "60"])
        elif choice == "5":
            stop()
        elif choice in {"q", "quit", "exit", ""}:
            return


def main():
    args = sys.argv[1:]
    if not args:
        menu()
    elif args[0] == "start":
        start(args[1] if len(args) > 1 else "this")
    elif args[0] == "progress":
        show_progress(args[1:])
    elif args[0] == "stop":
        stop()
    else:
        print(__doc__)


if __name__ == "__main__":
    main()
