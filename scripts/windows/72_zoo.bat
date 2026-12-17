@echo off
rem Step 72: weight-space kill test (PROTOCOL item 13).
rem 1. Weight statistics of the 2,925 saved scratch word models (CPU, about 10 to 20 min).
rem 2. One fresh pseudo-word draw (rho = 0.2) for the same models (GPU: about 1 to 2 hours).
rem 3. Leave-one-dataset-out test and the decision in analysis\out\zoo_decision.md.
rem Resumable: run it again after a stop, done models are skipped.
setlocal EnableExtensions
cd /d "%~dp0..\.."
set "ROOT=%CD%"
call "%~dp0_env.bat"
echo === Step 72: weight-space kill test ===
if not exist "%PY%" goto :no_venv
if exist "%VENV%\Scripts\activate.bat" call "%VENV%\Scripts\activate.bat"
echo --- weight features ---
"%PY%" -m repcov.zoo features --results "%ROOT%\results" --families scratch
if errorlevel 1 goto :failed
echo --- fresh pseudo-word draw ---
"%PY%" -m repcov.rescore --kind fresh --results "%ROOT%\results" --families scratch
if errorlevel 1 goto :failed
echo --- analysis and decision ---
"%PY%" -m repcov.zoo analyse --results "%ROOT%\results" --out "%ROOT%\analysis\out"
if errorlevel 1 goto :failed
echo === Step 72 done. The decision is in analysis\out\zoo_decision.md ===
exit /b 0

:no_venv
echo ERROR: the Python environment %VENV% is missing. Step 00 must run first.
exit /b 1

:failed
echo ERROR: step 72 failed. Read the messages above.
exit /b 1
