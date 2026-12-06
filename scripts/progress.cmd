@echo off
rem Live progress of the trust experiments (refreshes every 60 s). Close the window to stop; the runs keep going.
cd /d "%~dp0.."
python scripts\progress.py --watch 60
