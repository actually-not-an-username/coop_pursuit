@echo off
rem For Windows Task Scheduler (e.g. task "ECE780_trust") so the run survives closing terminals/sessions.
rem Edit the seed range / job count below; pair with scripts\keep_fast.ps1 (Task Scheduler throttles to E-cores).
cd /d "%~dp0.."
"C:\Program Files\Git\bin\bash.exe" -lc "PATH=/c/Python314:/c/Python314/Scripts:$PATH bash scripts/run_rmio_seeds.sh 1 50 16" > trust_launcher.log 2>&1
