@echo off
rem Step 30: analysis of the results files. Tables and figures go to analysis\out.
setlocal EnableExtensions
cd /d "%~dp0..\.."
set "ROOT=%CD%"
call "%~dp0_env.bat"
echo === Step 30: analysis ===
if not exist "%PY%" goto :no_venv
if exist "%VENV%\Scripts\activate.bat" call "%VENV%\Scripts\activate.bat"
if not exist "%ROOT%\analysis\out" mkdir "%ROOT%\analysis\out"

"%PY%" -m analysis.run_all --results "%ROOT%\results" --out "%ROOT%\analysis\out"
if errorlevel 1 goto :analysis_failed

echo === Step 30 done ===
exit /b 0

:no_venv
echo ERROR: the Python environment %VENV% is missing. Step 00 must run first.
exit /b 1

:analysis_failed
echo ERROR: the analysis failed. Read the messages above.
exit /b 1
