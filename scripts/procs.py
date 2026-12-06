"""Cross-platform helpers for the trust-experiment launcher (used by trust.py and progress.py).

Windows: process list via PowerShell (found by full path, not PATH), Git Bash to run the .sh
scripts. macOS / Linux: `ps` and the system bash. No Task Scheduler, no console windows.
"""
import os
import re
import shutil
import signal
import subprocess
import sys
from pathlib import Path

IS_WINDOWS = os.name == "nt"
LAUNCHER_PATTERN = re.compile(r"run_trust_sequence|run_rmio_seeds|launch_trust_sequence|launch_rmio_seeds")
JOB_PATTERN = re.compile(r"main\.py (train|sweep)")
NO_WINDOW = 0x08000000 if IS_WINDOWS else 0          # CREATE_NO_WINDOW


def powershell():
    """Full path of Windows PowerShell (or pwsh), or None."""
    root = os.environ.get("SystemRoot", r"C:\Windows")
    candidate = Path(root) / "System32" / "WindowsPowerShell" / "v1.0" / "powershell.exe"
    if candidate.is_file():
        return str(candidate)
    return shutil.which("powershell") or shutil.which("pwsh")


def processes():
    """[(pid, parent_pid, name, command_line)] of all processes, or None if they cannot be listed."""
    try:
        if IS_WINDOWS:
            ps = powershell()
            if ps is None:
                return None
            script = ("Get-CimInstance Win32_Process | ForEach-Object { "
                      "\"$($_.ProcessId)`t$($_.ParentProcessId)`t$($_.Name)`t$($_.CommandLine)\" }")
            out = subprocess.run([ps, "-NoProfile", "-NonInteractive", "-Command", script],
                                 capture_output=True, text=True, timeout=120,
                                 creationflags=NO_WINDOW).stdout
            rows = []
            for line in out.splitlines():
                parts = line.split("\t", 3)
                if len(parts) == 4 and parts[0].isdigit() and parts[1].isdigit():
                    rows.append((int(parts[0]), int(parts[1]), parts[2], parts[3]))
            return rows
        out = subprocess.run(["ps", "-eo", "pid=,ppid=,args="], capture_output=True, text=True,
                             timeout=60).stdout
        rows = []
        for line in out.splitlines():
            parts = line.split(None, 2)
            if len(parts) == 3 and parts[0].isdigit() and parts[1].isdigit():
                rows.append((int(parts[0]), int(parts[1]), os.path.basename(parts[2].split()[0]),
                             parts[2]))
        return rows
    except (OSError, subprocess.SubprocessError):
        return None


def launchers(rows=None):
    """Launcher shell processes (sequence / per-experiment scripts)."""
    rows = processes() if rows is None else rows
    if rows is None:
        return None
    me = os.getpid()
    shells = re.compile(r"^(bash|sh|cmd)(\.exe)?$", re.I)
    return [r for r in rows if r[0] != me and shells.match(r[2]) and LAUNCHER_PATTERN.search(r[3])]


def jobs(rows=None):
    """Training / sweep processes (machine-wide), one per job: a venv's python.exe launcher and
    the real interpreter it starts share the command line, so children of a job are skipped."""
    rows = processes() if rows is None else rows
    if rows is None:
        return None
    found = [r for r in rows if re.match(r"^python", r[2], re.I) and JOB_PATTERN.search(r[3])]
    ids = {r[0] for r in found}
    return [r for r in found if r[1] not in ids]


def find_bash():
    """Git Bash on Windows (never WSL's bash), system bash elsewhere."""
    if not IS_WINDOWS:
        return shutil.which("bash")
    candidates = [os.environ.get("BASH_EXE", "")]
    for base in (os.environ.get("ProgramFiles", r"C:\Program Files"),
                 os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)"),
                 os.path.join(os.environ.get("LOCALAPPDATA", ""), "Programs")):
        candidates.append(os.path.join(base, "Git", "bin", "bash.exe"))
    git = shutil.which("git")
    if git:  # ...\Git\cmd\git.exe -> ...\Git\bin\bash.exe
        candidates.append(str(Path(git).resolve().parents[1] / "bin" / "bash.exe"))
    which = shutil.which("bash")
    if which and "system32" not in which.lower():   # System32\bash.exe is WSL
        candidates.append(which)
    return next((c for c in candidates if c and os.path.isfile(c)), None)


def launch_background(argv, cwd, log_path, env):
    """Start argv detached from this window: no console window, survives closing the menu."""
    log = open(log_path, "a", buffering=1)
    kwargs = dict(cwd=cwd, env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
    if IS_WINDOWS:
        base = NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP
        try:   # leave the terminal's job object if allowed, so closing the terminal cannot kill it
            return subprocess.Popen(argv, creationflags=base | 0x01000000, **kwargs)
        except OSError:
            return subprocess.Popen(argv, creationflags=base, **kwargs)
    return subprocess.Popen(argv, start_new_session=True, **kwargs)


def kill(pid, tree=False):
    try:
        if IS_WINDOWS:
            args = ["taskkill", "/F", "/PID", str(pid)] + (["/T"] if tree else [])
            subprocess.run(args, capture_output=True, creationflags=NO_WINDOW)
        elif tree:
            os.killpg(os.getpgid(pid), signal.SIGTERM)
        else:
            os.kill(pid, signal.SIGTERM)
    except (OSError, subprocess.SubprocessError):
        pass


def remove_old_scheduled_tasks():
    """Earlier versions started runs through Task Scheduler (ECE780_trust*). End and delete them."""
    if not IS_WINDOWS:
        return
    for name in ("ECE780_trust", "ECE780_trust_fast"):
        for args in (["/End", "/TN", name], ["/Delete", "/TN", name, "/F"]):
            subprocess.run(["schtasks"] + args, capture_output=True, creationflags=NO_WINDOW)


def python_for_bash():
    """This interpreter, as a path bash can run (forward slashes)."""
    return sys.executable.replace("\\", "/")
