@echo off
rem XCcv launcher: thin forward to run.py (interpreter probing lives there).
setlocal EnableExtensions
cd /d "%~dp0.."
set "BOOT="
py -3 -c "print(1)" >nul 2>nul && set "BOOT=py -3"
if not defined BOOT python -c "print(1)" >nul 2>nul && set "BOOT=python"
if not defined BOOT if exist "venv\Scripts\python.exe" set "BOOT=venv\Scripts\python.exe"
if not defined BOOT if exist ".venv\Scripts\python.exe" set "BOOT=.venv\Scripts\python.exe"
if not defined BOOT goto nopy
%BOOT% run.py modeltools %*
exit /b %errorlevel%

:nopy
echo [XCcv] No bootstrap python found to start run.py.
echo        Install Python 3.11 or run install.bat in the repo root first.
pause
exit /b 1
