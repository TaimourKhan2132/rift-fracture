@echo off
setlocal
cd /d "%~dp0" || exit /b 1
title RIFT - GPU training
set "PYTHONUTF8=1"
set "PYTHONUNBUFFERED=1"
echo RIFT v0 - GPU pilot with live metrics
echo Loading PyTorch and checking CUDA...
if not exist ".venv\Scripts\python.exe" (
    echo Missing GPU environment in "%CD%\.venv".
    echo Run this launcher from the RIFT repository with the GPU environment installed.
    set "rc=1"
    goto finish
)
set "smoke="
if /i "%~1"=="--smoke" set "smoke=--smoke"
".venv\Scripts\python.exe" scripts\train_pilot.py --device cuda --live %smoke%
set "rc=%errorlevel%"
if not "%rc%"=="0" echo Training stopped. See the message above.
:finish
if not defined RIFT_NO_PAUSE pause
exit /b %rc%
