@echo off
setlocal
title Disease Prediction - Setup
cd /d "%~dp0backend"

echo ============================================
echo  All-in-One Disease Prediction - Windows setup
echo ============================================
echo.

echo [1/4] Checking Python 3.13...
py -3.13 -c "import sys; print('found', sys.version.split()[0])" 2>nul
if errorlevel 1 (
  echo.
  echo Python 3.13 was not found.
  echo Install it from https://www.python.org/downloads/  ^(tick "Add python.exe to PATH"^)
  echo then run this file again.
  echo.
  pause
  exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
  echo.
  echo [2/4] Creating virtual environment in backend\.venv ...
  py -3.13 -m venv .venv
  if errorlevel 1 (
    echo Failed to create the virtual environment.
    pause
    exit /b 1
  )
) else (
  echo.
  echo [2/4] Virtual environment already exists, reusing it.
)

echo.
echo [3/4] Installing dependencies (first run: 5-10 minutes, ~500 MB)...
call ".venv\Scripts\activate.bat"
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
if errorlevel 1 (
  echo.
  echo Dependency installation failed. Check your internet connection and retry.
  pause
  exit /b 1
)

echo.
echo [4/4] Verifying the install...
python -c "import tensorflow as tf, fastapi, uvicorn, PIL, sqlalchemy; print('TensorFlow', tf.__version__, '- all imports OK')"
if errorlevel 1 (
  echo.
  echo Verification failed. If the message mentions a missing DLL, install the
  echo Microsoft Visual C++ Redistributable 2015-2022 and retry.
  pause
  exit /b 1
)

echo.
echo ============================================
echo  Setup complete.
echo  Double-click start_windows.bat to run the app.
echo ============================================
pause
