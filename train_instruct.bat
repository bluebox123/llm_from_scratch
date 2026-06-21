@echo off
REM ======================================================================
REM  FineWeb-Edu GPT : instruction tuning launcher (tuned for RTX 4060 8GB)
REM  Uses the Dolly-15k + honesty + chitchat mix built by build_full_dataset.py
REM ======================================================================
cd /d "%~dp0"

REM ---- 1. virtual environment -----------------------------------------
if not exist venv (
    echo Creating virtual environment...
    python -m venv venv
)
call venv\Scripts\activate

REM ---- 2. dependencies ------------------------------------------------
echo Installing dependencies...
pip install -q -r requirements.txt

REM ---- 3. CUDA sanity check -------------------------------------------
echo.
python -c "import torch; print('[gpu] torch', torch.__version__, '| cuda available:', torch.cuda.is_available(), '|', (torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU only'))"
echo If 'cuda available: False' above, install the CUDA build of torch:
echo     pip uninstall -y torch  ^&^&  pip install torch --index-url https://download.pytorch.org/whl/cu128
echo.

REM ---- 4. build the dataset (downloads Dolly-15k once, then reuses it) -
echo Building dataset - downloads Dolly-15k once, then reuses the cached file...
python code\build_full_dataset.py --val 600 --seed 1337

REM ---- 5. train -------------------------------------------------------
REM  With the next-token-alignment bug fixed, validation loss is meaningful
REM  again, so we keep the best-val checkpoint (real early stopping) and also
REM  drop a couple of snapshots as backup. Expect val_loss to settle around
REM  1-3, NOT collapse to ~0 (that was the copy bug).
REM  6GB notes: seq 384, batch 4 x accum 8 fits; expandable_segments avoids the
REM  fragmentation OOM. If you STILL OOM: set --batch_size 2 --grad_accum 16
echo.
set PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
echo Starting instruction tuning...
echo.
python code\train_instruct.py ^
  --train_jsonl data\instruct_train.jsonl ^
  --val_jsonl data\instruct_val.jsonl ^
  --out_ckpt ckpt_instruct.pt ^
  --seq_len 384 ^
  --batch_size 4 ^
  --grad_accum 8 ^
  --epochs 2 ^
  --lr 1e-4 ^
  --min_lr 1e-5 ^
  --warmup_steps 50 ^
  --eval_every 50 ^
  --save_every 200 ^
  --snapshot_every 200 ^
  --log_every 20

echo.
echo Done. Best checkpoint saved as ckpt_instruct.pt (plus ckpt_instruct_stepNNNN.pt backups)
echo Sanity-check it:   python code\eval_prompts.py
echo Run the app:       set MODEL_CKPT=ckpt_instruct.pt  ^&  python app.py
pause
