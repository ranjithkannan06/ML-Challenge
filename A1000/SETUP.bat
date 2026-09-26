@echo off
setlocal
cd /d "%~dp0"
echo ================= A1000 setup (one time, ~10-20 min, needs internet) =================
set "PY="
py -3.13 -c "import sys" >nul 2>nul && set "PY=py -3.13"
if not defined PY py -3.12 -c "import sys" >nul 2>nul && set "PY=py -3.12"
if not defined PY if exist "%LocalAppData%\Programs\Python\Python313\python.exe" set "PY=%LocalAppData%\Programs\Python\Python313\python.exe"
if not defined PY (
  echo Python 3.13 not found - installing it with winget ...
  winget install -e --id Python.Python.3.13 --scope user --accept-package-agreements --accept-source-agreements
  if exist "%LocalAppData%\Programs\Python\Python313\python.exe" set "PY=%LocalAppData%\Programs\Python\Python313\python.exe"
)
if not defined PY (
  echo.
  echo Could not find or install Python. Install Python 3.13 from https://www.python.org/downloads/
  echo ^(tick "Add python.exe to PATH"^), then double-click SETUP.bat again.
  pause
  exit /b 1
)
echo Using Python: %PY%
if not exist .venv\Scripts\python.exe (
  %PY% -m venv .venv
  if errorlevel 1 ( echo Creating the virtual environment failed. & pause & exit /b 1 )
)
.venv\Scripts\python.exe setup_env.py
if errorlevel 1 (
  echo.
  echo SETUP FAILED - read the ERROR line above, fix it, then double-click SETUP.bat again.
  pause
  exit /b 1
)
echo.
echo =====================================================================================
echo  SETUP OK.  Next: copy 6ab10eb3b23ba_student_resource.zip into the "input" folder,
echo  plug in the charger, then double-click RUN.bat
echo =====================================================================================
pause
