@echo off
rem Step 70: deletion and masking control and natural shift test (PROTOCOL item 12).
rem Reads the saved models; trains only sparse models and the regression on frozen embeddings again.
rem Time on the RTX 4090: about 1 to 1.5 hours (fine-tuned encoders first, then BPE models, then the
rem PolEmo 2.0-OUT test). Needs internet once, to download the PolEmo 2.0-OUT test set.
rem Resumable: run it again after a stop, done runs are skipped.
rem A short test first: scripts\windows\70_masking.bat --limit 2
setlocal EnableExtensions
cd /d "%~dp0..\.."
set "ROOT=%CD%"
call "%~dp0_env.bat"
echo === Step 70: masking control and natural shift ===
if not exist "%PY%" goto :no_venv
if exist "%VENV%\Scripts\activate.bat" call "%VENV%\Scripts\activate.bat"
if exist "%ROOT%\data\processed\polemo2_out\meta.json" goto :corrupt
echo --- PolEmo 2.0-OUT test set ---
"%PY%" data_prep\polemo2_out.py
if errorlevel 1 goto :failed
:corrupt
echo --- corrupt experiment: fine-tuned and BPE models, 22 datasets ---
"%PY%" -m repcov.masking --experiment corrupt --results "%ROOT%\results" --out "%ROOT%\results\masking.jsonl" %*
if errorlevel 1 goto :failed
echo --- shift experiment: PolEmo 2.0-IN models on the PolEmo 2.0-OUT test set ---
"%PY%" -m repcov.masking --experiment shift --results "%ROOT%\results" --out "%ROOT%\results\masking.jsonl"
if errorlevel 1 goto :failed
echo --- analysis and decision ---
"%PY%" -m analysis.masking --results "%ROOT%\results" --out "%ROOT%\analysis\out"
if errorlevel 1 goto :failed
echo === Step 70 done. The decision is in analysis\out\masking_decision.md ===
exit /b 0

:no_venv
echo ERROR: the Python environment %VENV% is missing. Step 00 must run first.
exit /b 1

:failed
echo ERROR: step 70 failed. Read the messages above.
exit /b 1
