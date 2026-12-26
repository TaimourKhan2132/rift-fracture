@echo off
setlocal
cd /d "%~dp0" || exit /b 1
title RIFT night 1 of 2 - GPU training (leave open)
set "PYTHONUTF8=1"
set "PYTHONUNBUFFERED=1"
set "PY=..\rift-fracture\.venv\Scripts\python.exe"
if not exist "%PY%" (
    echo GPU environment not found at %PY%
    pause
    exit /b 1
)
echo RIFT night, GPU window. Runs scripts\night_train.py from this folder until 12:00.
echo Close this window at any time to stop it.
:loop
"%PY%" scripts\night_wait.py GPU 12:00
if errorlevel 7 goto done
"%PY%" scripts\night_train.py --until 11:50
timeout /t 10 /nobreak >nul
goto loop
:done
echo Finished for the night.
pause
