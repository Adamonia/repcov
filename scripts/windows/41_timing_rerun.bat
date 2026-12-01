@echo off
rem Step 41: full rerun of the timing benchmark in one session, to a new file.
rem The first run (timing_pc.jsonl) is kept. Safe to stop and run again: finished repetitions are skipped.
setlocal EnableExtensions
cd /d "%~dp0..\.."
set "ROOT=%CD%"
call "%~dp0_env.bat"
rem The same fixed thread counts for every model family, as in step 40.
set "OMP_NUM_THREADS=8"
set "MKL_NUM_THREADS=8"
set "OPENBLAS_NUM_THREADS=8"
set "REPCOV_THREADS=8"
set "REPCOV_SAVE_WEIGHTS=0"
set "PYTHONUNBUFFERED=1"
echo === Step 41: timing benchmark, full rerun in one session ===
echo Keep the PC idle until this window says "done" (about 5 hours).
echo Progress is written to logs\41_timing_run2.log
if not exist "%PY%" goto :no_venv
if exist "%VENV%\Scripts\activate.bat" call "%VENV%\Scripts\activate.bat"
if not exist "%ROOT%\results\timing" mkdir "%ROOT%\results\timing"
if not exist "%ROOT%\logs" mkdir "%ROOT%\logs"
"%PY%" -m repcov.bench --plan "%ROOT%\configs\bench_pc.yaml" --out "%ROOT%\results\timing\timing_pc_run2.jsonl" --device cuda >> "%ROOT%\logs\41_timing_run2.log" 2>&1
if errorlevel 1 goto :failed
echo === Step 41 done ===
pause
exit /b 0

:no_venv
echo ERROR: the Python environment %VENV% is missing. Step 00 must run first.
pause
exit /b 1

:failed
echo The benchmark stopped with an error. See logs\41_timing_run2.log. Run this file again to resume.
pause
exit /b 1
