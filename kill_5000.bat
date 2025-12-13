@echo off
setlocal enabledelayedexpansion

REM Kill all processes LISTENING on a given port (default: 5000).
REM Usage:
REM   kill_5000.bat
REM   kill_5000.bat 5000

set "PORT=%~1"
if "%PORT%"=="" set "PORT=5000"

echo Killing processes listening on port %PORT%...

set "FOUND=0"

REM netstat output format (typical):
REM   TCP    127.0.0.1:5000   0.0.0.0:0   LISTENING   12345
for /f "tokens=1,2,3,4,5" %%a in ('netstat -a -n -o ^| findstr /r /c:":%PORT% .*LISTENING"') do (
  set "PID=%%e"
  if not "!PID!"=="" (
    set "FOUND=1"
    echo - taskkill /PID !PID! /F
    taskkill /PID !PID! /F >nul 2>&1
  )
)

if "%FOUND%"=="0" (
  echo No LISTENING processes found on port %PORT%.
) else (
  echo Done.
)

echo.
echo Current netstat for :%PORT%:
netstat -a -n -o | findstr ":%PORT%"

echo.
pause
endlocal


