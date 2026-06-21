# Instruction-tuning guide (RTX 4060)

How to turn the 71M base checkpoint into something you can prompt normally, with
less hallucination — and now with real instruction data and an optional web-context
mode. Everything runs on your own machine and GPU.

## What changed after the first run

The first attempt trained on 6,000 narrow, templated synthetic examples for 3
epochs. The model **memorized** them (val_loss ≈ 0.0002) and then fell apart on
anything new — typing "hi" produced "and and and …". That's overfitting plus a data
gap: there were no conversational examples at all.

The fix is more and more *diverse* data, plus fewer epochs:

- **databricks-dolly-15k** — 15,000 *human-written* instruction/response pairs
  (downloaded on your machine). Real, varied, fluent tasks. Human-written matters:
  AI-generated sets like Alpaca contain made-up facts, which is what you're fighting.
- **Honesty supplement** (~3,500) — the abstention / "I can't verify that" /
  "the text doesn't say" examples Dolly lacks, so the model still admits ignorance.
- **Chitchat / identity** (~136) — greetings, "who are you", "what can you do",
  and honest-limitation answers, so basic conversation no longer collapses.

Total ≈ 17k examples, trained for **2 epochs** instead of 3.

## How to train

Double-click **`train_instruct.bat`**, or from the project folder:

```bat
train_instruct.bat
```

On the first run it downloads Dolly-15k (~13MB), builds the mixed dataset, checks
CUDA, and trains. Later runs reuse the downloaded data.

**Make sure CUDA torch is installed.** If it prints `cuda available: False`, you
have the CPU build (your first run trained on CPU). Fix it once:

```bat
venv\Scripts\activate
pip uninstall -y torch
pip install torch --index-url https://download.pytorch.org/whl/cu128
```

(If `cu128` reports no matching distribution, use `cu126` or `cu124`.) Then re-run.

## Settings and why

| Setting | Value | Reason |
|---|---|---|
| method | full fine-tune | at 71M the whole model fits |
| seq_len | 512 | fits Dolly's longer examples |
| batch × accum | 8 × 4 (eff. 32) | safe on 8GB; ~1,000 steps over 2 epochs |
| epochs | 2 | enough on 17k diverse examples; avoids memorizing |
| lr | 2e-4 → 1e-5 cosine | stable full SFT |
| precision | bf16 autocast | auto-enabled on CUDA; supported by the 4060 |

Expect a few minutes on the GPU. **Watch `val_loss`** — this time it should settle
at a healthy positive number (very roughly 1–3), *not* collapse to ~0. A near-zero
val_loss again would mean it's still memorizing. If outputs look repetitive, lower
the UI temperature; if it still overfits, drop to 1 epoch or raise the Dolly share.

## Use it after training

```bat
venv\Scripts\activate
set MODEL_CKPT=ckpt_instruct.pt
python app.py
```

Open http://127.0.0.1:5000 and type normally. Use **temperature ~0.3–0.5**.

### Web-context mode (answering about things it can't know)

A 70M model has almost no stored facts, but it's trained to answer *from context*.
So the app can fetch real text and hand it to the model:

- Tick **"Use web context"** — it runs a quick web search for your question, reads
  the top page, and answers from that text (the source link is shown under the output).
- Or paste a **URL** into the box — it reads that page specifically.

This is the realistic way to get current or factual answers out of a tiny model:
retrieval does the "knowing," the model does the "reading and answering." When it
can't find context, it falls back to a plain answer and says so.

## Honest expectations

Even with Dolly, a 71M model is ~2,500× smaller than frontier chat models. It will
handle short instructions, simple Q&A, rewriting, summarizing, classification, basic
math, and short greetings — and it's far more robust than the memorized first run.
It will **not** be a fluent open-ended conversationalist or a reliable knowledge
base on its own. Web-context mode is how you compensate for the missing knowledge.

## Regenerate / tune the dataset

```bat
REM rebuild from scratch (re-uses the downloaded Dolly file)
python code\build_full_dataset.py --val 600 --seed 1337

REM more honesty emphasis, fewer/more chitchat, etc.
python code\build_full_dataset.py --honesty 5000 --chitchat 200 --val 600

REM offline (no Dolly) — honesty + chitchat only
python code\build_full_dataset.py --skip_dolly
```

Then `python code\validate_dataset.py` to confirm it still passes (0 failures,
everything under the 512 context). The synthetic generators live in
`code/make_dataset.py`; the mix logic and Dolly conversion live in
`code/build_full_dataset.py`.
