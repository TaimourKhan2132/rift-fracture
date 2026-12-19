@echo off
setlocal
cd /d "%~dp0.." || exit /b 1
set "PYTHONUTF8=1"
set "PY=.venv\Scripts\python.exe"
set "mode="
set "suffix="
if /i "%~1"=="--smoke" (
    set "mode=--smoke"
    set "suffix=_smoke"
) else if not "%~1"=="" (
    echo Usage: Run_RIFT_Weights.cmd [--smoke]
    exit /b 1
)
if not exist "%PY%" (
    echo GPU environment missing at %PY%.
    exit /b 1
)
for %%W in (1 2) do (
    call :run %%W
    if errorlevel 1 exit /b 1
)
echo Both runs complete. Results are in outputs\weight_1_cuda%suffix% and outputs\weight_2_cuda%suffix%.
echo The original weight-5 pilot is unchanged.
exit /b 0

:run
set "out=outputs\weight_%1_cuda%suffix%"
echo.
echo RIFT GPU pilot - positive weight %1
if exist "%out%\summary.json" (
    "%PY%" -c "import json,sys; s=json.load(open(sys.argv[1])); sys.exit(0 if s['pos_weight']==%1 and s['device']=='cuda' and bool(s.get('smoke'))==bool('%mode%') else 1)" "%out%\summary.json"
    if errorlevel 1 (
        echo Settings do not match %out%. Leaving existing files untouched.
        exit /b 1
    )
)
if exist "%out%\cutoffs.json" (
    if not exist "%out%\summary.json" exit /b 1
    echo Already complete. Reusing %out%\cutoffs.md
    type "%out%\cutoffs.md"
    exit /b 0
)
if not exist "%out%\summary.json" (
    if exist "%out%" (
        echo Incomplete run found in %out%. Stopping to protect existing files.
        exit /b 1
    )
    "%PY%" -u scripts\train_pilot.py --device cuda --live --pos-weight %1 %mode%
    if errorlevel 1 exit /b 1
)
echo Checking four cutoffs for weight %1 ...
"%PY%" -u scripts\check_cutoffs.py --device cuda --pos-weight %1 %mode%
exit /b %errorlevel%
