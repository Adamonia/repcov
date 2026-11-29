@echo off
rem Step 20: experiment grid in 3 parallel streams: gpu_pretrained, gpu_scratch, cpu_sparse.
rem Safe to stop with Ctrl+C and start again: every stream resumes from its own results file.
setlocal EnableExtensions
cd /d "%~dp0..\.."
set "ROOT=%CD%"
call "%~dp0_env.bat"
echo === Step 20: experiment grid (3 parallel streams) ===
if not exist "%PY%" goto :no_venv
if exist "%VENV%\Scripts\activate.bat" call "%VENV%\Scripts\activate.bat"
if not exist "%ROOT%\results" mkdir "%ROOT%\results"
if not exist "%ROOT%\logs" mkdir "%ROOT%\logs"
echo Stream logs: logs\gpu_pretrained.log, logs\gpu_scratch.log, logs\cpu_sparse.log
echo Progress at any time, in a second cmd window: scripts\windows\status.bat
echo Press Ctrl+C to stop; run this file again to resume.

"%PY%" -m repcov.launch --plan "%ROOT%\configs\plan_pc.yaml"
if errorlevel 1 goto :grid_failed

echo === Step 20 done: all streams finished ===
exit /b 0

:no_venv
echo ERROR: the Python environment %VENV% is missing. Step 00 must run first.
exit /b 1

:grid_failed
echo The grid stopped with an error or Ctrl+C. Run this file again to resume.
echo Check logs\gpu_pretrained.log, logs\gpu_scratch.log and logs\cpu_sparse.log.
exit /b 1
