@echo off
rem Shared settings, called by the other scripts after they set ROOT.
rem The Python environment and the caches live OUTSIDE the project folder, in %LOCALAPPDATA%\repcov,
rem because the project folder may be in OneDrive and a 6 GB venv must not be synced.
if not defined REPCOV_VENV set "REPCOV_VENV=%LOCALAPPDATA%\repcov\venv"
if not defined REPCOV_CACHE set "REPCOV_CACHE=%LOCALAPPDATA%\repcov\cache"
rem Weights of the trained models (local disk, outside OneDrive). See README_PC.md.
if not defined REPCOV_WEIGHTS set "REPCOV_WEIGHTS=%LOCALAPPDATA%\repcov\weights"
set "VENV=%REPCOV_VENV%"
set "PY=%VENV%\Scripts\python.exe"
set "PYTHONUTF8=1"
set "PYTHONUNBUFFERED=1"
exit /b 0
