@echo off
rem Step 40: fair timing and energy benchmark. It runs alone, after the grid (see PROTOCOL.md, "Timing benchmark").
rem Safe to stop with Ctrl+C and run again: finished repetitions are skipped.
setlocal EnableExtensions
cd /d "%~dp0..\.."
set "ROOT=%CD%"
call "%~dp0_env.bat"
rem The same fixed thread counts for every model family.
set "OMP_NUM_THREADS=8"
set "MKL_NUM_THREADS=8"
set "OPENBLAS_NUM_THREADS=8"
set "REPCOV_THREADS=8"
rem No weight saving in the benchmark (disk writes are not part of the measurement).
set "REPCOV_SAVE_WEIGHTS=0"
echo === Step 40: timing and energy benchmark ===
if not exist "%PY%" goto :no_venv
if exist "%VENV%\Scripts\activate.bat" call "%VENV%\Scripts\activate.bat"
rem NVML for the GPU energy counter (also installed by step 00).
"%PY%" -m pip install -q nvidia-ml-py
if not exist "%ROOT%\results\timing" mkdir "%ROOT%\results\timing"
"%PY%" -m repcov.bench --plan "%ROOT%\configs\bench_pc.yaml" --out "%ROOT%\results\timing\timing_pc.jsonl" --device cuda
if errorlevel 1 goto :failed
echo === Step 40 done ===
exit /b 0

:no_venv
echo ERROR: the Python environment %VENV% is missing. Step 00 must run first.
exit /b 1

:failed
echo The benchmark stopped with an error. Run this file again to resume.
exit /b 1
