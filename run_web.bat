@echo off
setlocal enabledelayedexpansion
chcp 65001 >nul

REM Run local Silero TTS web UI using Python 3.12 venv.
REM Default device: cuda (if available). You can pass cpu/cuda as first arg:
REM   run_web.bat
REM   run_web.bat cpu

cd /d "%~dp0"

set "DEVICE=%~1"
if "%DEVICE%"=="" set "DEVICE=cuda"

REM 1) Ensure Python 3.12 exists via py launcher
py -3.12 -c "import sys; print(sys.version)" >nul 2>nul
if errorlevel 1 goto :no_py312

REM 2) Ensure venv
if not exist ".venv\Scripts\python.exe" goto :make_venv
goto :install

:no_py312
echo [ERROR] Python 3.12 not found via 'py -3.12'. Install Python 3.12 first.
pause
exit /b 1

:make_venv
echo [INFO] Creating venv (.venv) with Python 3.12...
py -3.12 -m venv .venv
if errorlevel 1 goto :venv_fail
goto :install

:venv_fail
echo [ERROR] Failed to create venv.
pause
exit /b 1

:install

REM 3) Ensure CUDA-enabled torch (cu121) in venv
echo [INFO] Installing/Upgrading PyTorch (CUDA cu121) in venv...
".venv\Scripts\python.exe" -m pip install -U pip
".venv\Scripts\python.exe" -m pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cu121

REM 4) Install remaining dependencies
echo [INFO] Installing requirements...
".venv\Scripts\python.exe" -m pip install -r requirements.txt

REM 5) Auto-fallback to CPU if CUDA isn't available in this environment
for /f "usebackq delims=" %%A in (`".venv\Scripts\python.exe" -c "import torch; print('1' if torch.cuda.is_available() else '0')"` ) do set "CUDA_OK=%%A"
if "%DEVICE%"=="cuda" if not "%CUDA_OK%"=="1" goto :fallback_cpu
goto :run

:fallback_cpu
echo [WARN] torch.cuda.is_available() is False. Falling back to CPU.
set "DEVICE=cpu"
goto :run

:run

echo [INFO] Starting web UI on device=%DEVICE%
echo [INFO] Open: http://127.0.0.1:5000
echo.

".venv\Scripts\python.exe" web.py --device %DEVICE%


