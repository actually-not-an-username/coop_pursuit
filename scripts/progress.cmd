@echo off
rem Live progress of both trust experiments (refreshes every 60 s). Closing it does not stop the runs.
call "%~dp0..\TRUST.cmd" progress --watch 60
