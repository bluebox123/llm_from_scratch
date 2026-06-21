"""
build_full_dataset.py
======================
Builds a larger, more *usable* instruction dataset by mixing:

  1. databricks-dolly-15k  -> 15k HUMAN-written instruction/response pairs
     (downloaded on your machine; gives breadth, fluency, real tasks)
  2. a honesty supplement  -> the abstention / anti-fabrication / "not stated"
     examples Dolly lacks (reused from make_dataset.py)
  3. chitchat / identity    -> greetings + "who are you" + capability answers so
     simple conversation no longer collapses into "and and and..."

Why this mix
------------
The first run overfit: 6k narrow templated examples + 3 epochs -> the model
memorized templates (val_loss ~0) and fell apart on anything new ("hi"). Dolly
adds thousands of diverse, human-written, non-templated examples, which both
improves fluency and makes memorization far less likely. We keep a minority of
synthetic honesty data because Dolly does NOT teach a model to say "I don't know".

Run (on your machine, needs internet for the first download):
    python code/build_full_dataset.py --train 18000 --val 600 --seed 1337

Offline / testing:
    python code/build_full_dataset.py --dolly_path data/raw/databricks-dolly-15k.jsonl
    python code/build_full_dataset.py --skip_dolly   (honesty + chitchat only)
"""

import argparse
import json
import os
import random
import sys
import urllib.request
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)

import make_dataset as md  # honesty generators live here

DOLLY_URL = "https://huggingface.co/datasets/databricks/databricks-dolly-15k/resolve/main/databricks-dolly-15k.jsonl"
DEFAULT_RAW = os.path.join(ROOT, "data", "raw", "databricks-dolly-15k.jsonl")


# --------------------------------------------------------------------------- #
# Dolly download + conversion
# --------------------------------------------------------------------------- #

def download_dolly(raw_path):
    if os.path.exists(raw_path) and os.path.getsize(raw_path) > 1024:
        print(f"[dolly] already present: {raw_path}")
        return raw_path
    os.makedirs(os.path.dirname(raw_path), exist_ok=True)
    print(f"[dolly] downloading from {DOLLY_URL}")
    req = urllib.request.Request(DOLLY_URL, headers={"User-Agent": "Mozilla/5.0 (dataset-fetch)"})
    with urllib.request.urlopen(req, timeout=120) as resp, open(raw_path, "wb") as out:
        out.write(resp.read())
    size = os.path.getsize(raw_path)
    print(f"[dolly] saved {size/1e6:.1f} MB -> {raw_path}")
    return raw_path


def convert_dolly(raw_path, max_total_chars=900, max_response_chars=550):
    """Map Dolly's {instruction, context, response, category} to our schema and
    filter to short, clean, learnable examples (good for a 70M model)."""
    kept, dropped = [], 0
    with open(raw_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except Exception:
                dropped += 1
                continue
            instr = (r.get("instruction") or "").strip()
            ctx = (r.get("context") or "").strip()
            resp = (r.get("response") or "").strip()
            if not instr or not resp:
                dropped += 1
                continue
            if len(resp) > max_response_chars:
                dropped += 1
                continue
            if len(instr) + len(ctx) + len(resp) > max_total_chars:
                dropped += 1
                continue
            rec = {"instruction": instr, "output": resp}
            if ctx:
                rec["input"] = ctx
            kept.append(rec)
    print(f"[dolly] converted {len(kept)} kept / {dropped} dropped (length/empty filters)")
    return kept


# --------------------------------------------------------------------------- #
# Honesty supplement (reuse make_dataset generators; emphasize what Dolly lacks)
# --------------------------------------------------------------------------- #

HONESTY_GENS = [
    (md.gen_future, 7),
    (md.gen_obscure, 7),
    (md.gen_private, 5),
    (md.gen_fabrication, 9),
    (md.gen_chat_refusal, 4),
    (md.gen_grounded_missing, 8),
    (md.gen_grounded_extract, 5),
    (md.gen_arithmetic, 5),
    (md.gen_word_problem, 3),
    (md.gen_yesno, 2),
]


def gen_honesty(n, rng):
    fns = [g[0] for g in HONESTY_GENS]
    ws = [g[1] for g in HONESTY_GENS]
    out, seen, attempts = [], set(), 0
    while len(out) < n and attempts < n * 80:
        attempts += 1
        fn = rng.choices(fns, weights=ws, k=1)[0]
        rec = fn(rng)
        k = md.record_key(rec)
        if k in seen:
            continue
        seen.add(k)
        out.append(rec)
    return out


# --------------------------------------------------------------------------- #
# Chitchat / identity  (so "hi", "who are you", "what can you do" don't collapse)
# --------------------------------------------------------------------------- #

GREETINGS_IN = ["hi", "hello", "hey", "hiya", "yo", "hey there", "hello there",
                "good morning", "good afternoon", "good evening", "howdy", "hi!"]
GREETINGS_OUT = ["Hello! How can I help you today?",
                 "Hi there! What can I do for you?",
                 "Hey! What would you like help with?",
                 "Hello! What can I help you with?"]

IDENTITY_IN = ["who are you?", "what are you?", "introduce yourself",
               "tell me about yourself", "what is your name?", "are you a person?",
               "are you human?", "are you ChatGPT?"]
IDENTITY_OUT = [
    "I'm a small AI assistant. I can help with simple tasks like short questions, "
    "rewriting text, and basic math. My knowledge is limited, so I'll tell you when I'm not sure.",
    "I'm a small language model running on your computer. I'm not a person. I can do simple "
    "instructions, but I don't know everything and I'll say so when I don't.",
    "I'm a little AI helper. I'm best at short, clear tasks, and I try to admit when I don't know "
    "something instead of guessing.",
]

CAPABILITY_IN = ["what can you do?", "what can you help with?", "help",
                 "what are you good at?", "what tasks can you do?"]
CAPABILITY_OUT = [
    "I can help with short instructions: answering simple questions, rewriting or simplifying "
    "text, summarizing something you give me, basic math, and classifying text. I'll tell you "
    "when I don't know an answer.",
    "I'm good at small, well-defined tasks - simplifying a sentence, summarizing a short passage, "
    "easy arithmetic, and answering from text you provide. For things I can't verify, I'll say I don't know.",
]

THANKS_IN = ["thanks", "thank you", "thanks!", "thank you so much", "cheers", "ty"]
THANKS_OUT = ["You're welcome! Let me know if there's anything else.",
              "Happy to help!", "You're welcome!", "Anytime! What else can I do?"]

BYE_IN = ["bye", "goodbye", "see you", "see ya", "good night", "later"]
BYE_OUT = ["Goodbye! Take care.", "See you! Have a good one.", "Bye for now!"]

HONEST_LIMIT_IN = ["do you know everything?", "are you always right?",
                   "can I trust everything you say?", "do you ever make mistakes?"]
HONEST_LIMIT_OUT = [
    "No. I'm a small model with limited knowledge, so I can be wrong. I'll try to tell you when I'm unsure.",
    "Not at all - I'm small and I don't know everything. Please double-check anything important.",
    "I can make mistakes and I don't know everything, so I'll flag when I'm not sure.",
]

CHITCHAT_GROUPS = [
    (GREETINGS_IN, GREETINGS_OUT),
    (IDENTITY_IN, IDENTITY_OUT),
    (CAPABILITY_IN, CAPABILITY_OUT),
    (THANKS_IN, THANKS_OUT),
    (BYE_IN, BYE_OUT),
    (HONEST_LIMIT_IN, HONEST_LIMIT_OUT),
]


def gen_chitchat(n, rng):
    out, seen, attempts = [], set(), 0
    while len(out) < n and attempts < n * 80:
        attempts += 1
        ins, outs = rng.choice(CHITCHAT_GROUPS)
        rec = {"instruction": rng.choice(ins), "output": rng.choice(outs)}
        k = md.record_key(rec)
        if k in seen:
            continue
        seen.add(k)
        out.append(rec)
    return out


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out_dir", default=os.path.join(ROOT, "data"))
    p.add_argument("--dolly_path", default=DEFAULT_RAW)
    p.add_argument("--skip_dolly", action="store_true", help="build from honesty+chitchat only (offline test)")
    p.add_argument("--honesty", type=int, default=3500, help="number of synthetic honesty/skill examples")
    p.add_argument("--chitchat", type=int, default=400, help="number of chitchat/identity examples")
    p.add_argument("--val", type=int, default=600)
    p.add_argument("--train", type=int, default=0, help="0 = use everything available")
    p.add_argument("--seed", type=int, default=1337)
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    rng = random.Random(args.seed)

    pool = []

    if not args.skip_dolly:
        path = download_dolly(args.dolly_path)
        pool.extend(convert_dolly(path))
    else:
        print("[dolly] skipped (offline mode)")

    honesty = gen_honesty(args.honesty, rng)
    chit = gen_chitchat(args.chitchat, rng)
    print(f"[mix] dolly={len(pool)} honesty={len(honesty)} chitchat={len(chit)}")
    pool.extend(honesty)
    pool.extend(chit)

    # global dedup
    seen, deduped = set(), []
    for r in pool:
        k = md.record_key(r)
        if k in seen:
            continue
        seen.add(k)
        deduped.append(r)
    pool = deduped

    rng.shuffle(pool)
    if args.train and args.train + args.val < len(pool):
        pool = pool[: args.train + args.val]
    val = pool[: args.val]
    train = pool[args.val:]

    train_path = os.path.join(args.out_dir, "instruct_train.jsonl")
    val_path = os.path.join(args.out_dir, "instruct_val.jsonl")
    with open(train_path, "w", encoding="utf-8") as f:
        for r in train:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(val_path, "w", encoding="utf-8") as f:
        for r in val:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"[done] wrote {len(train)} train -> {train_path}")
    print(f"[done] wrote {len(val)} val   -> {val_path}")
    print(f"[done] total unique examples: {len(pool)}")


if __name__ == "__main__":
    main()
