@echo off
rem For Windows Task Scheduler (e.g. task "ECE780_trust"): consensus experiment, then oracle experiment.
rem Pair with scripts\keep_fast.ps1 (Task Scheduler throttles to E-cores). Log: trust_sequence.log here.
cd /d "%~dp0.."
"C:\Program Files\Git\bin\bash.exe" -lc "PATH=/c/Python314:/c/Python314/Scripts:$PATH bash scripts/run_trust_sequence.sh 1 50 16" > trust_sequence.log 2>&1
