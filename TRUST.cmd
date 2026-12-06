@echo off
rem Double-click: menu to start / watch / stop the trust experiments.
cd /d "%~dp0"
python trust.py %*
pause
