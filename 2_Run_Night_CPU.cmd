@echo off
setlocal
cd /d "%~dp0" || exit /b 1
title RIFT night 2 of 2 - fracture-modes on the CPU (leave open)
set "PYTHONUTF8=1"
set "PYTHONUNBUFFERED=1"
set "CONDA=%USERPROFILE%\miniforge3\Scripts\conda.exe"
if not exist "%CONDA%" (
    echo Miniforge not found at %CONDA%
    pause
    exit /b 1
)
echo RIFT night, CPU window. Runs scripts\night_cpu.py from this folder until 12:00.
echo Close this window at any time to stop it.
:loop
"%CONDA%" run -n rift-teacher --no-capture-output python scripts\night_wait.py CPU 12:00
if errorlevel 7 goto done
"%CONDA%" run -n rift-teacher --no-capture-output python scripts\night_cpu.py --until 11:30
timeout /t 10 /nobreak >nul
goto loop
:done
echo Finished for the night.
pause
