@echo off
rem Step 60: why fine-tuned encoders lose quality (repcov.mechanism). Reads the saved
rem fine-tuned encoders. Resumable: run it again after a stop, done runs are skipped.
setlocal EnableExtensions
cd /d "%~dp0..\.."
set "ROOT=%CD%"
call "%~dp0_env.bat"
echo === Step 60: mechanism of the loss ===
if not exist "%PY%" goto :no_venv
if exist "%VENV%\Scripts\activate.bat" call "%VENV%\Scripts\activate.bat"
"%PY%" -m repcov.mechanism --results "%ROOT%\results" --out "%ROOT%\results\mechanism.jsonl" %*
if errorlevel 1 goto :failed
echo === Step 60 done ===
exit /b 0

:no_venv
echo ERROR: the Python environment %VENV% is missing. Step 00 must run first.
exit /b 1

:failed
echo ERROR: step 60 failed. Read the messages above.
exit /b 1
