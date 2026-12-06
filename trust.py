"""Control panel for the trust experiment in THIS folder (TRUST_MODE in config.env).

trustconsensus-experiment/ = consensus, trustv2-experiment/ = oracle; both folders have the same
menu. "This experiment" means the one in the folder you started it from.

Double-click TRUST.cmd (Windows) or run `python trust.py` (any OS) for a menu, or directly:
    python trust.py start [this|both|consensus|oracle] [--jobs N]   (asks to confirm)
    python trust.py progress [--watch [SECONDS]]
    python trust.py stop

The run starts in the background with no window and keeps going after you close the menu or the
terminal (not after logging off / shutting down: then start it again, finished seeds are skipped).
Needs bash: Git for Windows (Git Bash) on Windows; built in on macOS / Linux.
"""
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
PARENT = os.path.dirname(HERE)
SCRIPTS = os.path.join(HERE, "scripts")
sys.path.insert(0, SCRIPTS)
import procs     # noqa: E402  (scripts/procs.py)
import progress  # noqa: E402  (scripts/progress.py)

FOLDERS = {"consensus": "trustconsensus-experiment", "oracle": "trustv2-experiment"}
GB_PER_JOB = 0.85            # peak memory of one training process (measured)
DEFAULT_JOBS = 16


def this_mode():
    with open(os.path.join(HERE, "config.env")) as f:
        for line in f:
            if line.startswith("TRUST_MODE="):
                return line.split("=", 1)[1].strip().strip('"')
    raise SystemExit("TRUST_MODE not set in config.env")


THIS = this_mode()           # "consensus" or "oracle"


def confirm(question):
    return input(f"{question} [y/N] ").strip().lower() in {"y", "yes"}


def free_ram_gb():
    try:
        if procs.IS_WINDOWS:
            import ctypes

            class MemoryStatus(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                            ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
            status = MemoryStatus()
            status.dwLength = ctypes.sizeof(MemoryStatus)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
            return status.ullAvailPhys / 2 ** 30
        if hasattr(os, "sysconf") and "SC_AVPHYS_PAGES" in os.sysconf_names:
            return os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") / 2 ** 30
    except Exception:
        pass
    return None


def ask_jobs(default):
    free = free_ram_gb()
    if free is not None:
        fits = max(1, int((free - 1.5) / GB_PER_JOB))
        print(f"Free memory: {free:.1f} GB -> about {fits} training runs fit "
              f"(~{GB_PER_JOB} GB each). Also limited by CPU cores ({os.cpu_count()} logical, 2 threads per run).")
        default = min(default, fits)
    answer = input(f"How many runs in parallel? [{default}] ").strip()
    return int(answer) if answer.isdigit() and int(answer) > 0 else default


REQUIRED = {"torch": "torch", "numpy": "numpy", "gymnasium": "gymnasium", "mpe2": "mpe2",
            "dotenv": "python-dotenv", "pandas": "pandas", "scipy": "scipy",
            "matplotlib": "matplotlib"}


def missing_packages():
    """Packages the runs (training, sweep, analysis) need that this Python cannot import."""
    import importlib.util
    return [pip for module, pip in REQUIRED.items() if importlib.util.find_spec(module) is None]


def start(which="this", jobs=None):
    which = THIS if which == "this" else which
    if which not in ("both", "consensus", "oracle"):
        print(f"unknown experiment {which!r}; choose from this, both, consensus, oracle")
        return
    missing = missing_packages()
    if missing:
        print(f"This Python ({sys.executable}) is missing: {', '.join(missing)}\n"
              f"Install them first:  \"{sys.executable}\" -m pip install {' '.join(missing)}\n"
              "(or start the menu with the Python / environment that has them).")
        return
    bash = procs.find_bash()
    if bash is None:
        print("bash not found. On Windows install Git for Windows (https://git-scm.com), or set "
              "BASH_EXE to the full path of bash.exe.")
        return
    print(progress.report())
    running = procs.launchers()
    if running:
        print(f"\nAn experiment launcher is already running ({len(running)} process(es)). "
              "Stop it first (menu: Stop), or just watch progress.")
        return
    if running is None:
        print("\n(warning: cannot list processes on this machine; cannot check for a running launcher)")
    jobs = jobs or ask_jobs(DEFAULT_JOBS)
    target = "consensus, then oracle" if which == "both" else which
    if not confirm(f"\nStart {target} with {jobs} runs in parallel? This takes many hours."):
        print("Not started.")
        return

    procs.remove_old_scheduled_tasks()   # leftovers of the earlier Task Scheduler version
    if which == "both":
        cwd = os.path.join(PARENT, FOLDERS["consensus"])
        script, log = "scripts/run_trust_sequence.sh", "trust_sequence.log"
    else:
        cwd = os.path.join(PARENT, FOLDERS[which])
        script, log = "scripts/run_rmio_seeds.sh", "trust_launcher.log"
    if not os.path.isfile(os.path.join(cwd, script)):
        print(f"missing {os.path.join(cwd, script)}")
        return
    env = dict(os.environ, PYTHON=procs.python_for_bash())
    log_path = os.path.join(cwd, log)
    with open(log_path, "a") as f:
        f.write(f"\n##### started from trust.py {time.strftime('%Y-%m-%d %H:%M:%S')}: {target}, "
                f"{jobs} parallel, python {sys.executable}\n")
    proc = procs.launch_background([bash, script, "1", "50", str(jobs)], cwd, log_path, env)
    print(f"Starting {target} in the background (process {proc.pid}) ...")
    time.sleep(15)
    if proc.poll() is not None:
        print(f"!! The launcher stopped right away (exit code {proc.returncode}). Last lines of {log_path}:")
        with open(log_path, errors="ignore") as f:
            print("".join(f.readlines()[-15:]))
        return
    print(f"Running. No window is needed: you can close this menu.\nLog: {log_path}\n"
          "Progress: menu option 3 / 4, or `python trust.py progress --watch`.")


def stop():
    rows = procs.processes()
    if rows is None:
        print("Cannot list processes on this machine; stop the runs manually.")
        return
    launchers, jobs = procs.launchers(rows), procs.jobs(rows)
    print(f"Found {len(launchers)} launcher process(es) and {len(jobs)} training/sweep job(s).")
    print("Note: training/sweep jobs are matched machine-wide (including any other experiment's).")
    if not (launchers or jobs):
        procs.remove_old_scheduled_tasks()
        return
    if not confirm("Stop them? Seeds still training restart from scratch next time."):
        print("Nothing stopped.")
        return
    procs.remove_old_scheduled_tasks()
    for pid, *_ in launchers:          # launchers first, so they cannot start new jobs
        procs.kill(pid, tree=True)
    time.sleep(2)
    for pid, *_ in procs.jobs() or []:
        procs.kill(pid, tree=True)
    time.sleep(2)
    left = procs.jobs() or []
    print("Stopped." if not left else f"{len(left)} job(s) still shutting down; check again in a moment.")
    print("Start again to resume (finished seeds and sweeps are kept).")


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
        try:
            choice = input("> ").strip().lower()
        except EOFError:
            return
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
    jobs = None
    if "--jobs" in args:
        i = args.index("--jobs")
        jobs = int(args[i + 1])
        del args[i:i + 2]
    if not args:
        menu()
    elif args[0] == "start":
        start(args[1] if len(args) > 1 else "this", jobs)
    elif args[0] == "progress":
        show_progress(args[1:])
    elif args[0] == "stop":
        stop()
    else:
        print(__doc__)


if __name__ == "__main__":
    main()
