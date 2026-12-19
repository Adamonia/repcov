@echo off
rem Step 73: natural domain shifts (PROTOCOL item 16). Stage B by default; set STAGE=C for stage C (adds pairs).
rem 1. Build the shift datasets in data\shift (needs internet: Hugging Face and the UCI repository).
rem 2. Train on the source domain, score the source and the target test sets (configs\shift.yaml).
rem 3. Analysis and the decision in analysis\out\shift_decision.md.
rem Resumable at any time, also after a crash: built pairs and done runs are skipped, failed runs are run
rem again, and a fine-tuning run goes on after its last finished epoch (checkpoints in %LOCALAPPDATA%\repcov).
setlocal EnableExtensions
cd /d "%~dp0..\.."
set "ROOT=%CD%"
call "%~dp0_env.bat"
set "REPCOV_SAVE_WEIGHTS=0"
echo === Step 73: natural domain shifts ===
if not exist "%PY%" goto :no_venv
if exist "%VENV%\Scripts\activate.bat" call "%VENV%\Scripts\activate.bat"
echo --- shift datasets ---
if not defined STAGE set "STAGE=B"
"%PY%" data_prep\shifts.py --stage %STAGE%
if errorlevel 1 echo WARNING: a pair failed (see above). PROTOCOL item 16 b says which pair replaces it.
echo --- training and scoring ---
"%PY%" -m repcov.run --grid configs\shift.yaml --data-root "%ROOT%\data\shift" --out "%ROOT%\results\runs_shift.jsonl" --device auto --retry-errors
if errorlevel 1 goto :failed
echo --- analysis and decision ---
"%PY%" -m analysis.shift --shift "%ROOT%\results\runs_shift.jsonl" --results "%ROOT%\results" --out "%ROOT%\analysis\out"
if errorlevel 1 goto :failed
echo === Step 73 done. The decision is in analysis\out\shift_decision.md ===
exit /b 0

:no_venv
echo ERROR: the Python environment %VENV% is missing. Step 00 must run first.
exit /b 1

:failed
echo ERROR: step 73 failed. Read the messages above.
exit /b 1
