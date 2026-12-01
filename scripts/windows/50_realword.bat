@echo off
rem Step 50: real-word control (I3R). Scores the saved models again on test texts with real
rem out-of-domain words. Resumable: run it again after a stop, done runs are skipped.
setlocal EnableExtensions
cd /d "%~dp0..\.."
set "ROOT=%CD%"
call "%~dp0_env.bat"
echo === Step 50: real-word control ===
if not exist "%PY%" goto :no_venv
if exist "%VENV%\Scripts\activate.bat" call "%VENV%\Scripts\activate.bat"
"%PY%" -m repcov.rescore --results "%ROOT%\results" --out "%ROOT%\results\runs_realword.jsonl" --full-only --per-cell 1 %*
if errorlevel 1 goto :failed
echo === Step 50 done ===
exit /b 0

:no_venv
echo ERROR: the Python environment %VENV% is missing. Step 00 must run first.
exit /b 1

:failed
echo ERROR: step 50 failed. Read the messages above.
exit /b 1
