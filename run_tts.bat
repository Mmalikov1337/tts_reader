@echo off
setlocal EnableExtensions
chcp 65001 >nul

REM Run CLI tts.py from the Python 3.12 venv (CUDA-capable torch).
REM Examples:
REM   run_tts.bat --text "Привет мир" --voice aidar --device cuda --out output.wav
REM   run_tts.bat --text-file input.txt --voice kseniya --device cpu --out out.wav

cd /d "%~dp0"

REM If no args were provided, show help and exit (keeps console open).
if "%~1"=="" goto :help

if exist "%~dp0.venv\Scripts\python.exe" goto :run

echo [ERROR] .venv not found. Run run_web.bat once (it will create venv and install deps).
pause
exit /b 1

:run
"%~dp0.venv\Scripts\python.exe" tts.py %*
exit /b %errorlevel%

:help
echo Usage examples:
echo   run_tts.bat --text "Привет мир" --voice aidar --device cuda --out output.wav
echo   run_tts.bat --text-file input.txt --voice kseniya --device cpu --out out.wav
echo   run_tts.bat --list-voices
echo.
if exist "%~dp0.venv\Scripts\python.exe" (
  "%~dp0.venv\Scripts\python.exe" tts.py --help
) else (
  echo [ERROR] .venv not found. Run run_web.bat once.
)
pause
exit /b 0


pause