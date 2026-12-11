@echo off
rem Step 71 (optional, after step 70): the masking control for the frozen sentence encoders
rem (Qwen3-Embedding and bge or e5, 44 runs). The logistic regression is fitted again on the cached
rem train embeddings. Time on the RTX 4090: about 1 to 2 hours. Resumable.
setlocal EnableExtensions
cd /d "%~dp0..\.."
set "ROOT=%CD%"
call "%~dp0_env.bat"
echo === Step 71: masking control, frozen encoders ===
if not exist "%PY%" goto :no_venv
if exist "%VENV%\Scripts\activate.bat" call "%VENV%\Scripts\activate.bat"
"%PY%" -m repcov.masking --experiment corrupt --families frozen --results "%ROOT%\results" --out "%ROOT%\results\masking.jsonl" %*
if errorlevel 1 goto :failed
"%PY%" -m analysis.masking --results "%ROOT%\results" --out "%ROOT%\analysis\out"
if errorlevel 1 goto :failed
echo === Step 71 done ===
exit /b 0

:no_venv
echo ERROR: the Python environment %VENV% is missing. Step 00 must run first.
exit /b 1

:failed
echo ERROR: step 71 failed. Read the messages above.
exit /b 1
