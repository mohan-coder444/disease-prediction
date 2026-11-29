@echo off
setlocal
title Disease Prediction - Server
cd /d "%~dp0backend"

if not exist ".venv\Scripts\python.exe" (
  echo The virtual environment is missing.
  echo Run setup_windows.bat first.
  pause
  exit /b 1
)

set PORT=8000
echo ============================================
echo  Starting server on http://localhost:%PORT%
echo  Models take ~20 seconds to load.
echo  Press Ctrl+C to stop.
echo ============================================
echo.
echo Opening the browser in 8 seconds...
start "" cmd /c "timeout /t 8 >nul & start http://localhost:%PORT%"

".venv\Scripts\python.exe" -m uvicorn app.main:app --host 0.0.0.0 --port %PORT%
pause
