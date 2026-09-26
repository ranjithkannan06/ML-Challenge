@echo off
setlocal
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
  echo Run SETUP.bat first.
  pause
  exit /b 1
)
echo ======================================================================
echo  A1000 overnight run. Keep the charger plugged in and the lid OPEN.
echo  The window can stay minimized. Re-running continues where it stopped.
echo ======================================================================
.venv\Scripts\python.exe src\run_overnight.py %*
echo.
echo Finished. Open results\RESULTS.md and send results\send_to_claude.zip to Claude.
pause
