@echo off
rem Step 75: stage D natural shifts (PROTOCOL item 18).
rem 1) builds the 8 new pairs in data\shift_d (needs internet; about 15-30 min; done pairs are skipped),
rem 2) waits until step 74 has finished (checks logs\modern.log every 10 min),
rem 3) runs all setups of configs\shift.yaml and the four encoders of configs\modern_shift.yaml on the new shifts.
rem Resumable at any time, also after a crash. Close the window to stop; run this file again to go on.
setlocal EnableExtensions
cd /d "%~dp0..\.."
set "ROOT=%CD%"
call "%~dp0_env.bat"
set "REPCOV_SAVE_WEIGHTS=0"
if not exist "%PY%" goto :no_venv
if exist "%VENV%\Scripts\activate.bat" call "%VENV%\Scripts\activate.bat"
echo === Step 75: stage D ===
echo --- data: 8 pairs into data\shift_d ---
"%PY%" data_prep\shifts.py --stage D --exact --out "%ROOT%\data\shift_d"
if errorlevel 1 goto :data
:wait74
findstr /c:"Step 74 done" "%ROOT%\logs\modern.log" >nul 2>&1
if not errorlevel 1 goto :run
echo %TIME% step 74 still running; next check in 10 min
timeout /t 600 /nobreak >nul
goto :wait74
:run
echo --- all shift setups on stage D ---
"%PY%" -m repcov.run --grid configs\shift.yaml --data-root "%ROOT%\data\shift_d" --out "%ROOT%\results\runs_shift_d.jsonl" --device auto --retry-errors
if errorlevel 1 goto :failed
for %%B in (M0_random M1_modern M2_llm) do (
  echo --- %%B on stage D ---
  "%PY%" -m repcov.run --grid configs\modern_shift.yaml --blocks %%B --data-root "%ROOT%\data\shift_d" --out "%ROOT%\results\runs_shift_d_modern.jsonl" --device auto --retry-errors
  if errorlevel 1 goto :failed
)
echo === Step 75 done ===
exit /b 0

:no_venv
echo ERROR: the Python environment %VENV% is missing. Step 00 must run first.
exit /b 1

:data
echo ERROR: a stage D pair could not be built (see above). Run again to retry; tell Claude if it repeats.
exit /b 1

:failed
echo ERROR: step 75 stopped. Run it again to go on; errors in a row stop it on purpose.
exit /b 1
