@echo off
setlocal
cd /d "%~dp0" || exit /b 1
title RIFT - overnight GPU queue (leave open)
set "PYTHONUTF8=1"
set "PYTHONUNBUFFERED=1"
set "PY=..\rift-fracture\.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=.venv\Scripts\python.exe"
if not exist "%PY%" (
    echo GPU environment not found. Expected ..\rift-fracture\.venv
    pause
    exit /b 1
)
echo RIFT night queue. Leave this window open, the laptop plugged in and the lid up.
echo It stops by itself at 09:30. Close the window to stop earlier.
echo.
for /l %%I in (1,1,5) do (
    "%PY%" scripts\night_train.py --until 09:30
    if not errorlevel 1 goto done
    echo Stopped with an error. Attempt %%I of 5, trying again in 20 seconds.
    timeout /t 20 /nobreak >nul
)
:done
pause
