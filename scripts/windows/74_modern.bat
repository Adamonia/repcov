@echo off
rem Step 74: review round (PROTOCOL item 17). New encoders on the natural shifts and on the 22 datasets:
rem   M0  the general encoder (RoBERTa-base, XLM-R-base) from random weights: pretraining without other changes
rem   M1  ModernBERT-base and DeBERTa-v3-base (en), mDeBERTa-v3-base (pl)
rem   M2  decoder LLM Qwen3-0.6B, fine-tuned
rem Order: M0 shift, M0 grid, M1 shift, M1 grid, M2 shift, M2 grid. One seed.
rem Resumable at any time, also after a crash: done runs are skipped, a fine-tune goes on after its last epoch.
rem Close the window to stop. Run this file again to go on.
setlocal EnableExtensions
cd /d "%~dp0..\.."
set "ROOT=%CD%"
call "%~dp0_env.bat"
set "REPCOV_SAVE_WEIGHTS=0"
if not exist "%PY%" goto :no_venv
if exist "%VENV%\Scripts\activate.bat" call "%VENV%\Scripts\activate.bat"
echo === Step 74: new encoders (review round) ===
if exist "%ROOT%\logs\modern_preflight.ok" goto :run
echo --- preflight: tokenizer libraries and model ids ---
"%PY%" -m pip install -q sentencepiece protobuf tiktoken
"%PY%" -c "import transformers as t; from transformers import AutoTokenizer, AutoConfig; print('transformers', t.__version__); [ (AutoTokenizer.from_pretrained(m), AutoConfig.from_pretrained(m), print('ok', m)) for m in ['answerdotai/ModernBERT-base','microsoft/deberta-v3-base','microsoft/mdeberta-v3-base','Qwen/Qwen3-0.6B','FacebookAI/roberta-base','FacebookAI/xlm-roberta-base'] ]"
if errorlevel 1 goto :preflight
echo ok> "%ROOT%\logs\modern_preflight.ok"
:run
for %%B in (M0_random M1_modern M2_llm) do (
  echo --- %%B: natural shifts ---
  "%PY%" -m repcov.run --grid configs\modern_shift.yaml --blocks %%B --data-root "%ROOT%\data\shift" --out "%ROOT%\results\runs_shift_modern.jsonl" --device auto --retry-errors
  if errorlevel 1 goto :failed
  echo --- %%B: 22 datasets ---
  "%PY%" -m repcov.run --grid configs\modern_grid.yaml --blocks %%B --out "%ROOT%\results\runs_modern.jsonl" --device auto --retry-errors
  if errorlevel 1 goto :failed
)
echo === Step 74 done ===
exit /b 0

:no_venv
echo ERROR: the Python environment %VENV% is missing. Step 00 must run first.
exit /b 1

:preflight
echo ERROR: a model or tokenizer did not load. Send the message above to Claude.
exit /b 1

:failed
echo ERROR: step 74 stopped. Run it again to go on; errors in a row stop it on purpose.
exit /b 1
