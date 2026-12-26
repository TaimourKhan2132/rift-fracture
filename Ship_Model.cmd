@echo off
rem Drag a trained model.pt onto this file. It appears in the viewer page and, if the RIFT-K1
rem Unity project is beside this folder, in the Unity demo too (key M switches models).
setlocal
cd /d "%~dp0" || exit /b 1
set "PYTHONUTF8=1"
set "PY=.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=..\rift-fracture\.venv\Scripts\python.exe"
if not exist "%PY%" (
    echo GPU environment not found.
    pause
    exit /b 1
)
if "%~1"=="" (
    echo Drag a model.pt file onto this file.
    pause
    exit /b 1
)
set "UNITY="
if exist "..\RIFT-K1\Assets" set "UNITY=--unity ..\RIFT-K1"
:next
if "%~1"=="" goto done
"%PY%" scripts\ship_model.py "%~1" %UNITY%
if errorlevel 1 (
    pause
    exit /b 1
)
shift
goto next
:done
echo.
echo Opening the viewer page. In Unity: menu RIFT, Build demo scene, then Play.
start "" "outputs\viewer\index.html"
pause
