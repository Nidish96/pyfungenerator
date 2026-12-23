@echo off
rem Starts the function generator in its own virtual environment (.venv next to this file),
rem creating it on first use and updating it when requirements.txt changes.
rem Options are passed on, e.g.  run.bat --sim
setlocal
cd /d "%~dp0"
set "PY=.venv\Scripts\python.exe"
set "CHECK=import sys; sys.exit(sys.version_info < (3, 10))"

"%PY%" -c "" >nul 2>&1
if not errorlevel 1 goto packages

set "BASE=py -3"
%BASE% -c "%CHECK%" >nul 2>&1
if not errorlevel 1 goto create
set "BASE=python"
%BASE% -c "%CHECK%" >nul 2>&1
if not errorlevel 1 goto create
echo Python 3.10 or newer is required. Get it from https://www.python.org/downloads/
goto failed

:create
echo Creating virtual environment in .venv ...
%BASE% -m venv --clear .venv
if errorlevel 1 goto failed

:packages
rem The copy is written only after a successful install, so an interrupted one is retried.
fc /b requirements.txt .venv\installed-requirements.txt >nul 2>&1
if not errorlevel 1 goto launch
echo Installing packages (needs internet, may take a few minutes) ...
"%PY%" -m pip install --disable-pip-version-check -r requirements.txt
if errorlevel 1 goto failed
copy /y requirements.txt .venv\installed-requirements.txt >nul

:launch
rem Check that everything loads while there is still a console to show errors in.
"%PY%" -m pyfungen --help >nul
if errorlevel 1 goto failed
rem pythonw has no console window: closing one would kill the program without zeroing outputs.
start "" ".venv\Scripts\pythonw.exe" -m pyfungen %*
exit /b 0

:failed
echo.
echo The function generator could not be started.
pause
exit /b 1
