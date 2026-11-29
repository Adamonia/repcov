@echo off
rem Step 10: Tier C (only when missing), Tier P conversion, Tier P model downloads.
setlocal EnableExtensions
cd /d "%~dp0..\.."
set "ROOT=%CD%"
call "%~dp0_env.bat"
echo === Step 10: data ===
if not exist "%PY%" goto :no_venv
if exist "%VENV%\Scripts\activate.bat" call "%VENV%\Scripts\activate.bat"

if exist "%ROOT%\data\processed\INDEX.md" goto :tier_c_present
echo Building Tier C datasets from GitHub. This is done once ...
"%PY%" "%ROOT%\data_prep\build_tier_c.py"
if errorlevel 1 goto :fail_tier_c
goto :tier_c_done
:tier_c_present
echo Tier C is already built, because data\processed\INDEX.md exists. Skipping.
:tier_c_done

echo Converting Tier P datasets from Hugging Face ...
"%PY%" "%ROOT%\data_prep\hf_convert.py"
if errorlevel 1 goto :fail_convert

echo Downloading Tier P models from Hugging Face ...
"%PY%" "%ROOT%\data_prep\hf_models.py"
if errorlevel 1 goto :fail_models

echo === Step 10 done ===
echo Failed datasets, if any, are listed in data\processed\HF_FAILED.md
echo Failed models, if any, are listed in data\processed\HF_MODELS_FAILED.md
exit /b 0

:no_venv
echo ERROR: the Python environment %VENV% is missing. Step 00 must run first.
exit /b 1

:fail_tier_c
echo ERROR: building the Tier C datasets failed. Read the messages above.
exit /b 1

:fail_convert
echo ERROR: the Tier P conversion crashed. Read the messages above.
exit /b 1

:fail_models
echo ERROR: the model download script crashed. Read the messages above.
exit /b 1
