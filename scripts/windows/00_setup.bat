@echo off
rem Step 00: create the venv in %LOCALAPPDATA%\repcov\venv (outside OneDrive), install CUDA torch and the packages, check CUDA.
rem Safe to run again: it skips the big installs when CUDA torch already works.
setlocal EnableExtensions
cd /d "%~dp0..\.."
set "ROOT=%CD%"
call "%~dp0_env.bat"
if not exist "%LOCALAPPDATA%\repcov" mkdir "%LOCALAPPDATA%\repcov"
echo === Step 00: setup ===

if exist "%PY%" goto :have_venv

set "BASE_PY="
for %%V in (3.12 3.11 3.13 3.10) do if not defined BASE_PY (
    py -%%V -c "import sys" >nul 2>&1
    if not errorlevel 1 set "BASE_PY=py -%%V"
)
if defined BASE_PY goto :check_base_version
py -3 -c "import sys" >nul 2>&1
if not errorlevel 1 set "BASE_PY=py -3"
if defined BASE_PY goto :check_base_version
python -c "import sys" >nul 2>&1
if not errorlevel 1 set "BASE_PY=python"
if defined BASE_PY goto :check_base_version
echo ERROR: Python was not found.
echo Install Python 3.12 from python.org and tick "Add python.exe to PATH". Then run this again.
exit /b 1

:check_base_version
%BASE_PY% -c "import sys; sys.exit(0 if (3, 9) <= sys.version_info[:2] <= (3, 13) else 1)"
if errorlevel 1 goto :bad_python
echo Creating the Python environment in %VENV% ...
%BASE_PY% -m venv "%VENV%"
if errorlevel 1 goto :fail_venv
goto :venv_ready

:have_venv
"%PY%" -c "import sys" >nul 2>&1
if errorlevel 1 goto :fail_venv_broken

:venv_ready
echo Upgrading pip ...
"%PY%" -m pip install --upgrade pip
if errorlevel 1 goto :fail_pip

rem Skip the 2.7 GB download when a CUDA build of torch is already installed (even if it does not import yet).
"%PY%" -c "import importlib.metadata as m, sys; sys.exit(0 if '+cu' in m.version('torch') else 1)" >nul 2>&1
if not errorlevel 1 goto :torch_ok
echo Installing CUDA torch from the PyTorch cu128 index. This is a large download and can take a long time ...
"%PY%" -m pip uninstall -y torch >nul 2>&1
"%PY%" -m pip install torch --index-url https://download.pytorch.org/whl/cu128
if errorlevel 1 goto :fail_torch
:torch_ok

if not exist "%ROOT%\requirements-gpu.txt" goto :req_extra
echo Installing the packages from requirements-gpu.txt ...
"%PY%" -m pip install -r "%ROOT%\requirements-gpu.txt"
if errorlevel 1 goto :fail_req
:req_extra
echo Installing the packages for data conversion and analysis ...
"%PY%" -m pip install transformers sentence-transformers datasets huggingface_hub tokenizers scikit-learn scipy pandas pyarrow pyyaml statsmodels scikit-posthocs wordfreq matplotlib psutil nvidia-ml-py
if errorlevel 1 goto :fail_req

echo Checking CUDA ...
"%PY%" -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)" >nul 2>&1
if not errorlevel 1 goto :cuda_ok
echo torch import or CUDA check failed. Diagnostics:
"%PY%" "%~dp0diag_torch.py"
echo Trying the Visual C++ runtime fix (PyPI package msvc-runtime, inside the venv only, no admin rights) ...
"%PY%" -m pip install --upgrade msvc-runtime
"%PY%" "%~dp0fix_msvc.py"
"%PY%" -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)" >nul 2>&1
if not errorlevel 1 goto :cuda_ok
echo Diagnostics after the fix:
"%PY%" "%~dp0diag_torch.py"
goto :fail_cuda
:cuda_ok
"%PY%" "%~dp0diag_torch.py"
echo CUDA check passed.
echo === Step 00 done ===
exit /b 0

:bad_python
echo ERROR: the Python found is not 3.9 to 3.13. The CUDA torch wheels need one of these versions.
echo Install Python 3.12 from python.org, then run this again.
exit /b 1

:fail_venv
echo ERROR: could not create the Python environment in %VENV%. Check the disk space and folder permissions.
exit /b 1

:fail_venv_broken
echo ERROR: the Python in %VENV% does not run. Delete that folder and run this again.
exit /b 1

:fail_pip
echo ERROR: could not upgrade pip. Check the internet connection and run this again.
exit /b 1

:fail_torch
echo ERROR: installing CUDA torch failed. Check the internet connection and run this again.
exit /b 1

:fail_req
echo ERROR: installing the Python packages failed. Read the messages above, fix the cause, and run this again.
exit /b 1

:fail_cuda
echo ERROR: PyTorch cannot use the NVIDIA GPU. torch.cuda.is_available() is False.
echo Check the NVIDIA driver: run nvidia-smi in cmd. Install a recent driver, restart the PC, and run this again.
echo The run stops here because the GPU grid needs CUDA.
exit /b 1
