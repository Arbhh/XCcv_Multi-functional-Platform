@echo off
rem XCcv launcher: thin forward to the unified launcher script (interpreter
rem probing lives there). Any nonzero launcher exit pauses so double-click
rem users can read the printed guidance; the guidance is also persisted to
rem platform_data\logs\launcher_last_error.log).
setlocal EnableExtensions
cd /d "%~dp0"
set "BOOT="
py -3 -c "print(1)" >nul 2>nul && set "BOOT=py -3"
if not defined BOOT python -c "print(1)" >nul 2>nul && set "BOOT=python"
if not defined BOOT if exist "venv\Scripts\python.exe" set "BOOT=venv\Scripts\python.exe"
if not defined BOOT if exist ".venv\Scripts\python.exe" set "BOOT=.venv\Scripts\python.exe"
if not defined BOOT goto nopy
%BOOT% run.py main %*
set "RC=%errorlevel%"
if not "%RC%"=="0" (
    echo.
    echo [XCcv] Launcher exited with code %RC%. Read the guidance above;
    echo        details are also in platform_data\logs\launcher_last_error.log
    pause
)
exit /b %RC%

:nopy
echo [XCcv] No bootstrap python found to start run.py.
echo        Install Python 3.11 or run install.bat in the repo root first.
pause
exit /b 1
