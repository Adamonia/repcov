@echo off
rem Check which saved model weights exist. Writes results\weights_inventory.csv and _summary.txt.
setlocal EnableExtensions
cd /d "%~dp0..\.."
call "%~dp0_env.bat"
"%PY%" "%~dp0check_weights.py"
echo Done. You can close this window.
pause
