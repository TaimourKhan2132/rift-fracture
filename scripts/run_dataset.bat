@echo off
rem Run make_dataset.py and start it again by itself if it crashes.
rem
rem   scripts\run_dataset.bat tkr 07:30            TKR's half of IDs 0-1999, 4 at once; no new
rem                                                shape after 07:30 (leave out the time to run on)
rem   scripts\run_dataset.bat waleed 07:30         Waleed's half, the same
rem   (halves are alternate blocks of 20 IDs, one full family cycle each: TKR 0-19, 40-59, ...;
rem    Waleed 20-39, 60-79, ...; so both halves hold every family in the same mix)
rem   scripts\run_dataset.bat                      the full set on one laptop: IDs 0-1999, 4 at once
rem   scripts\run_dataset.bat --ids 0-19           any make_dataset.py options instead
rem   (dataset v2 was made with: --ids 0-999 / --ids 1000-1999 --workers 4 --until 07:30)
rem 4 at once: about 2.25-2.8 times as many shapes per hour as 1, identical samples
rem (docs/data-log.md, "1 worker against 4 workers").
rem
rem Double-click it, run it from any window, or put a shortcut to it in the Startup folder
rem so the run continues by itself after a restart (docs/run-dataset.md). It finds the repo
rem from its own location and activates rift-teacher, so no Miniforge Prompt is needed.
rem
rem make_dataset.py's exit code decides what happens next:
rem   0   every shape is done            -> end
rem   10  stopped on request (STOP file, Ctrl+C, the --until time) -> end
rem   11  five shapes failed in a row    -> end (fix the setup first, then start again)
rem   any other code (a crash)           -> wait one minute, start again (at most 20 times)
rem Finished shapes are always skipped, so a restart only redoes the shapes that were running.

setlocal
cd /d "%~dp0.."

rem Optional backup folder: type  set BACKUP=G:\My Drive\RIFT\backup_v2  in the window
rem before starting this file, or remove "rem " from the next line and put your folder there.
rem set "BACKUP=G:\My Drive\RIFT\backup_v2"

if "%CONDA_ROOT%"=="" if exist "%USERPROFILE%\miniforge3\Scripts\activate.bat" set "CONDA_ROOT=%USERPROFILE%\miniforge3"
if "%CONDA_ROOT%"=="" if exist "C:\dev\miniforge3\Scripts\activate.bat" set "CONDA_ROOT=C:\dev\miniforge3"
if "%CONDA_ROOT%"=="" (
    echo Miniforge not found. Set CONDA_ROOT to your Miniforge folder, for example:
    echo     set CONDA_ROOT=C:\Users\you\miniforge3
    pause
    exit /b 1
)
call "%CONDA_ROOT%\Scripts\activate.bat" rift-teacher
if errorlevel 1 (
    echo Could not activate the rift-teacher environment.
    pause
    exit /b 1
)

rem Print in UTF-8, so the progress marks never crash Python when the output is not a
rem normal window (redirected to a file, or an older console).
set "PYTHONIOENCODING=utf-8"
set "PYTHONUTF8=1"

set "ARGS=%*"
rem The two-laptop split (docs/overnight-run.md): alternate blocks of 20 IDs.
set "SPLIT="
if /i "%~1"=="tkr" set "SPLIT=--every 2 --offset 0 --block 20"
if /i "%~1"=="waleed" set "SPLIT=--every 2 --offset 1 --block 20"
if defined SPLIT set "ARGS=--ids 0-1999 %SPLIT% --workers 4"
if defined SPLIT if not "%~2"=="" set "ARGS=%ARGS% --until %~2"
if "%ARGS%"=="" set "ARGS=--ids 0-1999 --workers 4"
if not "%BACKUP%"=="" set ARGS=%ARGS% --backup-dir "%BACKUP%"

set /a TRIES=0
:again
set /a TRIES+=1
echo.
echo ==== run_dataset.bat: start %TRIES% at %date% %time%: make_dataset.py %ARGS%
python scripts\make_dataset.py %ARGS%
set CODE=%errorlevel%
if "%CODE%"=="0" (
    echo ==== Finished: every shape asked for is made, or failed for good: see the summary above.
    goto end
)
if "%CODE%"=="10" (
    echo ==== Stopped: STOP, Ctrl+C or the end time. Run this file again to continue where it stopped.
    goto end
)
if "%CODE%"=="11" (
    echo ==== Five shapes failed in a row. Read the errors above, fix the setup, then run this file again.
    goto end
)
if %TRIES% GEQ 20 (
    echo ==== Crashed %TRIES% times; not starting again. Read the errors above.
    goto end
)
echo ==== make_dataset.py ended with code %CODE%. Starting again in 60 s (close this window to cancel).
timeout /t 60 /nobreak >nul
goto again

:end
endlocal
pause
