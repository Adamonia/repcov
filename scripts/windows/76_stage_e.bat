@echo off
rem Step 76: confirmation of the shift result on 24 new domain pairs (PROTOCOL item 19).
rem 1) data (skipped if built), 2) primary test: small Transformer and pretrained encoder, 3 seeds each,
rem 3) cheap reference models for effective robustness, 4) learning rate pilot and the encoder with random weights,
rem 5) analysis in analysis\out_stage_e. Resumable at any time, also after a crash: run it again to go on.
setlocal EnableExtensions
cd /d "%~dp0..\.."
set "ROOT=%CD%"
call "%~dp0_env.bat"
set "REPCOV_SAVE_WEIGHTS=0"
if not exist "%PY%" goto :no_venv
if exist "%VENV%\Scripts\activate.bat" call "%VENV%\Scripts\activate.bat"
set "DATA=%ROOT%\data\shift_e"
echo === Step 76: new domain pairs ===
echo --- 1 of 5: data ---
"%PY%" -u data_prep\shifts_e.py --out "%DATA%"
if errorlevel 1 goto :data
echo --- 2 of 5: primary test ---
"%PY%" -u -m repcov.run --grid configs\stage_e.yaml --blocks E1_transformer,E2_encoder --data-root "%DATA%" --out "%ROOT%\results\runs_stage_e.jsonl" --device auto --retry-errors
if errorlevel 1 goto :failed
echo --- 3 of 5: reference models ---
"%PY%" -u -m repcov.run --grid configs\stage_e.yaml --blocks E3_reference --data-root "%DATA%" --out "%ROOT%\results\runs_stage_e.jsonl" --device auto --retry-errors
if errorlevel 1 goto :failed
echo --- 4 of 5: encoder with random weights ---
"%PY%" -u -m repcov.run --grid configs\stage_e_pilot.yaml --data-root "%ROOT%\data\shift" --out "%ROOT%\results\runs_stage_e_pilot.jsonl" --device auto --retry-errors
if errorlevel 1 goto :failed
"%PY%" -u scripts\random_recipe.py
if errorlevel 1 goto :failed
"%PY%" -u -m repcov.run --grid configs\stage_e_random.yaml --data-root "%DATA%" --out "%ROOT%\results\runs_stage_e_random.jsonl" --device auto --retry-errors
if errorlevel 1 goto :failed
echo --- 5 of 5: analysis ---
"%PY%" -u -m analysis.stage_e --results "%ROOT%\results" --data "%DATA%" --out "%ROOT%\analysis\out_stage_e"
if errorlevel 1 goto :failed
echo === Step 76 done ===
exit /b 0

:no_venv
echo ERROR: the Python environment %VENV% is missing. Step 00 must run first.
exit /b 1

:data
echo ERROR: fewer than 24 domain pairs could be built (see above).
exit /b 1

:failed
echo ERROR: step 76 failed. Read the messages above and run it again: finished runs are kept.
exit /b 1
