@echo off
rem Runs all steps in order: 00 setup, 10 data, 20 GPU grid, 30 analysis, 40 timing benchmark.
rem Paste into cmd:  cd /d "<project folder>" && scripts\windows\run_all.bat
rem Logs go to the logs folder. Run it again after a stop or Ctrl+C: finished work is skipped.
setlocal EnableExtensions
cd /d "%~dp0..\.."
set "ROOT=%CD%"
set "SCR=%ROOT%\scripts\windows"
set "PYTHONUTF8=1"
set "PYTHONUNBUFFERED=1"
chcp 65001 >nul
if not exist "%ROOT%\logs" mkdir "%ROOT%\logs"
set "RUNLOG=%ROOT%\logs\run_all.log"

call :stamp "run_all started in the project folder."

call :run_step 00_setup 00_setup.bat
if errorlevel 1 goto :stopped
call :activate

call :run_step 10_data 10_data.bat
if errorlevel 1 goto :stopped

call :run_step 20_gpu_grid 20_gpu_grid.bat
if errorlevel 1 goto :stopped

call :run_step 30_analysis 30_analysis.bat
if errorlevel 1 goto :stopped

call :run_step 40_timing 40_timing.bat
if errorlevel 1 goto :stopped

call :stamp "All steps finished OK."
echo.
echo ALL STEPS FINISHED. Results are in results\runs_pc_*.jsonl and analysis\out
echo Send back the folders results, analysis\out and logs. See README_PC.md.
exit /b 0

:stopped
echo.
echo STOPPED. A step failed or was stopped. Read the last lines of the log for that step.
echo Fix the cause if needed, then paste the same command again. Finished work is skipped.
exit /b 1

:run_step
rem %1 = step name, %2 = script file name
set "STEPLOG=%ROOT%\logs\%~1.log"
echo.
echo ===== Step %~1 started. Output goes to logs\%~1.log =====
echo [%date% %time%] Step %~1 started.>> "%STEPLOG%"
call "%SCR%\%~2" >> "%STEPLOG%" 2>&1
set "STEP_RC=%errorlevel%"
echo [%date% %time%] Step %~1 ended with exit code %STEP_RC%.>> "%STEPLOG%"
if "%STEP_RC%"=="0" goto :step_ok
echo Step %~1 FAILED with exit code %STEP_RC%.
call :stamp "Step %~1 FAILED with exit code %STEP_RC%."
exit /b 1
:step_ok
echo Step %~1 finished OK.
call :stamp "Step %~1 finished OK."
exit /b 0

:activate
call "%ROOT%\scripts\windows\_env.bat"
if exist "%VENV%\Scripts\activate.bat" call "%VENV%\Scripts\activate.bat"
exit /b 0

:stamp
echo [%date% %time%] %~1
echo [%date% %time%] %~1>> "%RUNLOG%"
exit /b 0
