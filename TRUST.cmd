@echo off
rem Double-click: menu to start / watch / stop this folder's trust experiment (see trust.py).
cd /d "%~dp0"
set "PY="
if exist ".venv\Scripts\python.exe" set "PY=.venv\Scripts\python.exe"
if not defined PY (python --version >nul 2>nul && set "PY=python")
if not defined PY (py -3 --version >nul 2>nul && set "PY=py -3")
if not defined PY (echo Python 3 not found on PATH. Install Python, or run trust.py with your Python. & pause & exit /b 1)
%PY% trust.py %*
pause
