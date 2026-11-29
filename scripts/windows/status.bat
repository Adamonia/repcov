@echo off
rem Shows the progress of the 3 experiment streams (runs done per stream).
setlocal EnableExtensions
cd /d "%~dp0..\.."
set "ROOT=%CD%"
call "%~dp0_env.bat"
echo === Status ===
if not exist "%PY%" goto :no_venv
"%PY%" -m repcov.launch --plan "%ROOT%\configs\plan_pc.yaml" --status
echo.
for %%S in (gpu_pretrained gpu_scratch cpu_sparse) do (
  if exist "%ROOT%\logs\%%S.log" (
    echo --- last 2 lines of logs\%%S.log ---
    powershell -NoProfile -Command "Get-Content -LiteralPath '%ROOT%\logs\%%S.log' -Tail 2"
  )
)
exit /b 0

:no_venv
echo The Python environment %VENV% is missing. Run scripts\windows\run_all.bat first.
exit /b 1
