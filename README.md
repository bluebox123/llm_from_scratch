# llm_from_scratch

A decoder-only GPT language model **pretrained from scratch** on [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu), then **instruction-tuned** into a chat model, and served through a local **Flask web app** with an optional retrieval-augmented "web context" mode.

The shipped checkpoint is a **71.5M-parameter base model** — small enough to train and fine-tune on a single GPU, and honest about what a model that size can and can't do. Out of the box the base checkpoint just continues text; the instruction-tuning stage in this repo is what makes it usable with normal prompts.

## Project stages

| Stage | Where | What it does |
|---|---|---|
| 1. Data acquisition | [Attempt2_phsae1.ipynb](Attempt2_phsae1.ipynb) | Streams FineWeb-Edu (`sample-10BT`), tokenizes with the GPT-2 BPE tokenizer (`tiktoken`), writes fixed-size token shards to disk |
| 2. Model + config | [Attempt2_phase2.ipynb](Attempt2_phase2.ipynb) | Defines the GPT architecture and pretraining hyperparameters (`model_config.json`) |
| 3. Pretraining | [Attempt2_phase3.ipynb](Attempt2_phase3.ipynb), [code/train.py](code/train.py) | Distributed (DDP) pretraining loop: next-token prediction over the tokenized shards, mixed-precision (bf16), cosine LR schedule, periodic checkpointing |
| 4. Eval + export | [Attempt2_phase4.ipynb](Attempt2_phase4.ipynb) | Sanity-check generations from the trained checkpoint and package `ckpt.pt` + logs for download |
| 5. Instruction tuning | [code/train_instruct.py](code/train_instruct.py), [train_instruct.bat](train_instruct.bat) | Full-parameter SFT on top of the base checkpoint to produce a model that follows instructions |
| 6. Serving | [app.py](app.py), [index.html](index.html) | Local Flask chat UI for either checkpoint, with optional web-grounded answering |

The pretraining notebooks were run on a remote multi-GPU box, so paths like `RUN_DIR` inside them are specific to that environment — adjust them before re-running. `code/train.py` is the standalone, non-notebook version of the phase-3 training loop.

## Architecture

Decoder-only transformer, GPT-2 tokenizer, with a few modern tweaks:

- RoPE positional embeddings
- RMSNorm (pre-norm, no learnable affine)
- ReLU² MLP (`relu(x)^2` instead of GELU/SwiGLU)
- QK-norm before attention
- Tied input/output embeddings
- Logit soft-cap (`30 * tanh(logits / 30)`)
- Optimizer: [Muon](https://github.com/KellerJordan/Muon) for 2D hidden-layer matrices + AdamW for embeddings

See [model.py](model.py) (inference) and [code/model.py](code/model.py) (training, includes the `Muon` optimizer).

## Pretraining results

From [benchmarks.json](benchmarks.json) (served by the app at `/api/benchmarks`):

| | |
|---|---|
| Parameters | 71.5M |
| Layers / heads / hidden size | 8 / 10 / 640 |
| Context length | 1024 |
| Vocab size | 50,304 |
| Tokens trained on | ~0.7B (FineWeb-Edu, `sample-10BT`) |
| Hardware | 2x NVIDIA A100 80GB |
| Wall-clock time | 84.4 minutes |
| Final validation loss | 3.49 |

## Repo layout

```
Attempt2_phsae1.ipynb       Phase 1: data download + tokenization
Attempt2_phase2.ipynb       Phase 2: model + config definition
Attempt2_phase3.ipynb       Phase 3: distributed pretraining
Attempt2_phase4.ipynb       Phase 4: eval + checkpoint export
model.py                    Inference-time model definition
prompting.py                Shared chat template / reply extraction
app.py                      Flask server for local generation
index.html                  Web UI for app.py
benchmarks.json             Pretraining metrics shown in the UI
requirements.txt            Python dependencies
run.bat                     Windows launcher for the web app
train_instruct.bat          Windows launcher for instruction tuning
TRAINING_GUIDE.md           Detailed instruction-tuning walkthrough
code/
  model.py                  Training-time model definition (+ Muon optimizer)
  train.py                  Standalone pretraining script (mirrors phase 3)
  train_instruct.py         Supervised instruction-tuning script
  build_full_dataset.py     Builds the Dolly + honesty + chitchat SFT mix
  make_dataset.py           Synthetic honesty/chitchat example generators
  validate_dataset.py       Sanity-checks a built dataset against the tokenizer/context limit
  eval_prompts.py           Quick qualitative eval prompts for a checkpoint
  model_config.json         Pretraining config
  instruction_config.json   Recommended instruction-tuning defaults
data/
  instruct_train.jsonl      Built SFT training set
  instruct_val.jsonl        Built SFT validation set
  instruct_*.sample.jsonl   Tiny samples showing the expected schema
  raw/                      Auto-downloaded raw datasets (gitignored, regenerated on demand)
results/
  phase3_train.log          Raw pretraining log
```

**Checkpoints (`ckpt.pt`, `ckpt_instruct*.pt`) are not tracked in this repo** — each is ~286MB, which exceeds GitHub's per-file limit. Train your own with the pipeline above, or see [Getting the model weights](#getting-the-model-weights).

## Setup

```bash
python -m venv venv
venv\Scripts\activate        # Windows; use `source venv/bin/activate` on Linux/macOS
pip install -r requirements.txt
```

## Getting the model weights

This repo ships the training code, not the trained weights. To get a working checkpoint:

1. Run the phase 1-4 notebooks (or `code/train.py` directly) on a GPU machine to pretrain `ckpt.pt` from scratch — see the hardware/time numbers above to set expectations (~84 minutes on 2x A100 80GB for the 0.7B-token run).
2. Run instruction tuning on top of it (next section) to get `ckpt_instruct.pt`.

## Run the web app

Windows:

```bat
run.bat
```

Manual:

```bat
venv\Scripts\activate
python app.py
```

Open `http://127.0.0.1:5000`. By default the app loads `ckpt.pt` from the repo root. To use an instruction-tuned checkpoint instead:

```bat
set MODEL_CKPT=ckpt_instruct.pt
python app.py
```

If the checkpoint has `instruction_tuned=true`, the app automatically wraps plain prompts in the chat template. The UI also supports a **"use web context"** toggle / URL box: it fetches a page (via a quick DuckDuckGo search or a pasted URL) and has the model answer grounded in that text — the practical way to get a 70M-parameter model to talk about things it has no memorized knowledge of.

## Run instruction tuning

1. Build the dataset (auto-downloads [databricks-dolly-15k](https://huggingface.co/datasets/databricks/databricks-dolly-15k) on first run):
   ```bat
   python code\build_full_dataset.py
   python code\validate_dataset.py
   ```
2. Train:
   ```bat
   train_instruct.bat
   ```
   or manually:
   ```bat
   venv\Scripts\activate
   python code\train_instruct.py ^
     --train_jsonl data\instruct_train.jsonl ^
     --val_jsonl data\instruct_val.jsonl ^
     --out_ckpt ckpt_instruct.pt ^
     --seq_len 512 ^
     --batch_size 4 ^
     --grad_accum 8 ^
     --epochs 2 ^
     --lr 2e-4 ^
     --min_lr 1e-5
   ```

See [TRAINING_GUIDE.md](TRAINING_GUIDE.md) for the full reasoning behind these settings (why full fine-tuning over LoRA, why Dolly over synthetic data, how to avoid the model memorizing/collapsing, and how the web-context mode compensates for a tiny model's lack of stored facts).

## Instruction data format

The trainer accepts JSONL with either `instruction`/`input`/`output` fields or a `messages` array.

Single-turn:

```json
{"instruction":"Rewrite this sentence in simpler English.","input":"The committee reached a unanimous decision after prolonged deliberation.","output":"The group agreed after talking about it for a long time."}
```

Chat format:

```json
{"messages":[
  {"role":"system","content":"You are a careful assistant. If you do not know, say you do not know."},
  {"role":"user","content":"Give me three bullet points on why sleep matters."},
  {"role":"assistant","content":"- Sleep helps memory and learning.\n- Sleep supports mood and focus.\n- Sleep helps the body recover."}
]}
```

Training masks the loss on system/user turns and only trains on assistant tokens (see [prompting.py](prompting.py)).

## What instruction tuning can and can't fix

For a model this small, SFT reliably improves prompt following, answer formatting, refusal behavior, and saying "I don't know" instead of bluffing. It will **not** turn a 71M model into a reliable factual assistant — for real world knowledge the actual levers are more parameters, more tokens, or retrieval (which is what the web-context mode is for).

## Notes

- `code/train.py` and the phase-3 notebook are the same pretraining loop; the notebook is the original run, the script is the cleaned-up standalone version.
- The instruction-tuning script uses plain `AdamW` rather than the Muon/AdamW split used during pretraining, since full fine-tuning at this scale doesn't need it.
