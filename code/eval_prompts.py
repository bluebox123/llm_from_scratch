"""
eval_prompts.py
===============
Quick diagnostic for an instruction-tuned checkpoint. For each test prompt it
prints BOTH the raw decoded generation (so we can see exactly what the model
emits, including immediate <|endoftext|>) and the cleaned reply the app would show.

Run:
    venv\\Scripts\\activate
    python code\\eval_prompts.py                 # uses ckpt_instruct.pt
    python code\\eval_prompts.py --ckpt ckpt.pt   # try a different checkpoint
"""
import argparse
import os
import sys

import torch
import torch.nn.functional as F
import tiktoken

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

from model import GPT
from prompting import build_inference_prompt, extract_assistant_reply

PROMPTS = [
    "hi",
    "how are you",
    "who are you",
    "what can you do",
    "What is 7 plus 5?",
    "What is the capital of France?",
    "Rewrite this in simpler English: The committee reached a unanimous decision.",
    "Who will win the 2040 World Cup?",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=os.path.join(ROOT, "ckpt_instruct.pt"))
    ap.add_argument("--max_new", type=int, default=80)
    ap.add_argument("--temp", type=float, default=0.3)
    ap.add_argument("--top_k", type=int, default=40)
    ap.add_argument("--rep_pen", type=float, default=1.2)
    ap.add_argument("--greedy", action="store_true", help="argmax instead of sampling")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[load] {args.ckpt} on {device}")
    ckpt = torch.load(args.ckpt, map_location=device)
    conf = ckpt["config"]
    print(f"[load] instruction_tuned={ckpt.get('instruction_tuned')} "
          f"best_val={ckpt.get('best_val')} block_size={conf['block_size']}")
    model = GPT(conf)
    state = {k.replace("_orig_mod.", ""): v for k, v in ckpt["model"].items()}
    model.load_state_dict(state, strict=False)
    model.to(device).eval()

    enc = tiktoken.get_encoding("gpt2")
    EOT = enc.eot_token
    sys_prompt = ckpt.get("default_system_prompt")

    @torch.no_grad()
    def gen(prompt):
        full = build_inference_prompt(prompt, sys_prompt) if ckpt.get("instruction_tuned") else prompt
        ids = enc.encode(full, allowed_special={"<|endoftext|>"})
        idx = torch.tensor([ids], device=device)
        n_prompt = len(ids)
        first_tok = None
        for i in range(args.max_new):
            cond = idx[:, -conf["block_size"]:]
            out = model(cond)
            logits = (out[0] if isinstance(out, tuple) else out)[:, -1, :].float()
            for t in set(idx[0].tolist()):
                lt = logits[0, t]
                logits[0, t] = lt / args.rep_pen if lt > 0 else lt * args.rep_pen
            if args.greedy:
                nxt = logits.argmax(dim=-1, keepdim=True)
            else:
                logits = logits / max(args.temp, 1e-5)
                if args.top_k:
                    v, _ = torch.topk(logits, min(args.top_k, logits.size(-1)))
                    logits[logits < v[:, [-1]]] = -float("inf")
                probs = F.softmax(logits, dim=-1)
                nxt = torch.multinomial(probs, 1)
            if first_tok is None:
                first_tok = nxt.item()
            idx = torch.cat([idx, nxt], dim=1)
            if nxt.item() == EOT and i > 2:
                break
        gen_ids = idx[0, n_prompt:].tolist()
        raw = enc.decode([t for t in gen_ids if t != EOT])
        first_str = "<|endoftext|>" if first_tok == EOT else enc.decode([first_tok])
        return raw, first_str, len(gen_ids)

    for p in PROMPTS:
        raw, first, n = gen(p)
        cleaned = extract_assistant_reply(build_inference_prompt(p, sys_prompt) + raw)
        print("\n" + "=" * 70)
        print("PROMPT :", p)
        print(f"1st tok: {first!r}   (generated {n} tokens)")
        print("RAW    :", repr(raw))
        print("CLEANED:", repr(cleaned))


if __name__ == "__main__":
    main()
