import argparse
import json
import math
import os
import random
import sys
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
import tiktoken

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

from model import GPT
from prompting import DEFAULT_SYSTEM_PROMPT, ROLE_HEADERS, normalize_record


def parse_args():
    p = argparse.ArgumentParser(description="Instruction-tune the 71M FineWeb-Edu GPT checkpoint.")
    p.add_argument("--base_ckpt", default=os.path.join(ROOT, "ckpt.pt"))
    p.add_argument("--train_jsonl", required=True)
    p.add_argument("--val_jsonl", default=None)
    p.add_argument("--out_ckpt", default=os.path.join(ROOT, "ckpt_instruct.pt"))
    p.add_argument("--system_prompt", default=DEFAULT_SYSTEM_PROMPT)
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--grad_accum", type=int, default=8)
    p.add_argument("--epochs", type=float, default=3.0)
    p.add_argument("--max_steps", type=int, default=0, help="0 means infer from epochs")
    p.add_argument("--seq_len", type=int, default=512)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--min_lr", type=float, default=1e-5)
    p.add_argument("--warmup_steps", type=int, default=100)
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--eval_every", type=int, default=100)
    p.add_argument("--save_every", type=int, default=200)
    p.add_argument("--snapshot_every", type=int, default=0,
                   help="also save a distinct checkpoint (ckpt_stepNNNN.pt) every N steps for later comparison")
    p.add_argument("--log_every", type=int, default=10)
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--compile", action="store_true")
    p.add_argument("--lm_mix_dir", default=None, help="Optional directory of fineweb_edu_train_*.npy shards for 5-20%% LM mixing.")
    p.add_argument("--lm_mix_ratio", type=float, default=0.0, help="Probability of drawing a plain LM batch instead of an instruction batch.")
    return p.parse_args()


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def encode_text(enc, text: str) -> List[int]:
    return enc.encode(text, allowed_special={"<|endoftext|>"})


def build_supervised_example(record: Dict, enc, default_system: str, max_seq_len: int) -> Optional[Tuple[List[int], List[int]]]:
    messages = normalize_record(record, default_system=default_system)
    input_ids: List[int] = []
    labels: List[int] = []

    for message in messages:
        role = message["role"]
        header_ids = encode_text(enc, ROLE_HEADERS[role])
        content_ids = encode_text(enc, message["content"])
        newline_ids = encode_text(enc, "\n\n")

        input_ids.extend(header_ids)
        input_ids.extend(content_ids)
        input_ids.extend(newline_ids)

        if role == "assistant":
            labels.extend([-1] * len(header_ids))
            labels.extend(content_ids)
            labels.extend(newline_ids)
        else:
            labels.extend([-1] * (len(header_ids) + len(content_ids) + len(newline_ids)))

    input_ids.append(enc.eot_token)
    labels.append(enc.eot_token if messages[-1]["role"] == "assistant" else -1)

    if len(input_ids) < 8:
        return None

    if len(input_ids) > max_seq_len:
        assistant_positions = [i for i, y in enumerate(labels) if y != -1]
        if not assistant_positions:
            return None
        start = max(0, assistant_positions[0] - max_seq_len // 3)
        end = start + max_seq_len
        if end > len(input_ids):
            end = len(input_ids)
            start = max(0, end - max_seq_len)
        input_ids = input_ids[start:end]
        labels = labels[start:end]
        if all(y == -1 for y in labels):
            return None

    return input_ids, labels


@dataclass
class Example:
    input_ids: List[int]
    labels: List[int]


class InstructionDataset:
    def __init__(self, path: str, enc, default_system: str, max_seq_len: int):
        self.path = path
        self.examples: List[Example] = []
        skipped = 0
        with open(path, "r", encoding="utf-8") as f:
            for line_no, line in enumerate(f, start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                    ex = build_supervised_example(record, enc, default_system, max_seq_len)
                    if ex is None:
                        skipped += 1
                        continue
                    self.examples.append(Example(*ex))
                except Exception as exc:
                    skipped += 1
                    print(f"[warn] skipped {path}:{line_no}: {exc}")
        if not self.examples:
            raise ValueError(f"no usable examples found in {path}")
        self.skipped = skipped

    def __len__(self):
        return len(self.examples)

    def sample_batch(self, batch_size: int, device: str):
        batch = random.choices(self.examples, k=batch_size)
        max_len = max(len(ex.input_ids) for ex in batch)
        x = torch.full((batch_size, max_len), 0, dtype=torch.long)
        y = torch.full((batch_size, max_len), -1, dtype=torch.long)
        for i, ex in enumerate(batch):
            n = len(ex.input_ids)
            x[i, :n] = torch.tensor(ex.input_ids, dtype=torch.long)
            y[i, :n] = torch.tensor(ex.labels, dtype=torch.long)
        # CRITICAL: next-token alignment. The model predicts token t+1 from
        # tokens <= t, so the input is positions [:-1] and the targets are the
        # labels shifted left by one ([1:]). Without this shift the model is
        # trained to copy the current token to itself (loss collapses to ~0 and
        # generation just echoes the last token forever). The LM-mix loader is
        # already shifted, so both paths now match.
        return x[:, :-1].contiguous().to(device), y[:, 1:].contiguous().to(device)


class LMMixLoader:
    def __init__(self, data_dir: str, seq_len: int):
        pattern = os.path.join(data_dir, "fineweb_edu_train_*.npy")
        self.files = sorted([p for p in os.listdir(data_dir) if p.startswith("fineweb_edu_train_") and p.endswith(".npy")])
        self.data_dir = data_dir
        self.seq_len = seq_len
        if not self.files:
            raise ValueError(f"no LM mix shards matching {pattern}")
        self.file_index = 0
        self.tokens = self._load_file(self.files[0])
        self.pos = 0

    def _load_file(self, name: str):
        path = os.path.join(self.data_dir, name)
        return np.load(path).astype(np.int64)

    def sample_batch(self, batch_size: int, device: str):
        xs = []
        ys = []
        needed = self.seq_len + 1
        for _ in range(batch_size):
            if self.pos + needed >= len(self.tokens):
                self.file_index = (self.file_index + 1) % len(self.files)
                self.tokens = self._load_file(self.files[self.file_index])
                self.pos = 0
            chunk = self.tokens[self.pos:self.pos + needed]
            self.pos += self.seq_len
            xs.append(torch.tensor(chunk[:-1], dtype=torch.long))
            ys.append(torch.tensor(chunk[1:], dtype=torch.long))
        return torch.stack(xs).to(device), torch.stack(ys).to(device)


def masked_token_accuracy(logits: torch.Tensor, labels: torch.Tensor) -> float:
    mask = labels != -1
    if not mask.any():
        return 0.0
    preds = logits.argmax(dim=-1)
    correct = (preds[mask] == labels[mask]).float().mean()
    return float(correct.item())


@torch.no_grad()
def evaluate(model, dataset: InstructionDataset, batch_size: int, device: str, steps: int = 20):
    model.eval()
    total_loss = 0.0
    total_acc = 0.0
    batches = max(1, min(steps, math.ceil(len(dataset) / batch_size)))
    use_amp = device.startswith("cuda")
    for _ in range(batches):
        x, y = dataset.sample_batch(batch_size, device)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
            logits, loss = model(x, y)
        total_loss += float(loss.item())
        total_acc += masked_token_accuracy(logits.float(), y)
    model.train()
    return total_loss / batches, total_acc / batches


def cosine_lr(step: int, max_steps: int, warmup_steps: int, base_lr: float, min_lr: float) -> float:
    if step < warmup_steps:
        return base_lr * float(step + 1) / max(1, warmup_steps)
    progress = (step - warmup_steps) / max(1, max_steps - warmup_steps)
    progress = min(max(progress, 0.0), 1.0)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + (base_lr - min_lr) * cosine


def main():
    args = parse_args()
    set_seed(args.seed)
    device = args.device
    os.makedirs(os.path.dirname(args.out_ckpt) or ".", exist_ok=True)

    print(f"[boot] loading base checkpoint from {args.base_ckpt}")
    ckpt = torch.load(args.base_ckpt, map_location="cpu")
    config = dict(ckpt["config"])
    config["block_size"] = min(args.seq_len, int(config["block_size"]))

    enc = tiktoken.get_encoding("gpt2")
    train_ds = InstructionDataset(args.train_jsonl, enc, args.system_prompt, config["block_size"])
    val_ds = InstructionDataset(args.val_jsonl, enc, args.system_prompt, config["block_size"]) if args.val_jsonl else None
    lm_loader = None
    if args.lm_mix_dir and args.lm_mix_ratio > 0:
        lm_loader = LMMixLoader(args.lm_mix_dir, config["block_size"])

    print(f"[data] train={len(train_ds)} examples, skipped={train_ds.skipped}, seq_len={config['block_size']}")
    if val_ds:
        print(f"[data] val={len(val_ds)} examples, skipped={val_ds.skipped}")
    if lm_loader:
        print(f"[data] LM mixing enabled: ratio={args.lm_mix_ratio:.2f} from {args.lm_mix_dir}")

    model = GPT(config)
    state = {k.replace("_orig_mod.", ""): v for k, v in ckpt["model"].items()}
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing:
        print("[warn] missing base keys:", missing)
    if unexpected:
        print("[warn] unexpected base keys:", unexpected)
    model.to(device)
    if args.compile:
        model = torch.compile(model)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        betas=(0.9, 0.95),
        weight_decay=args.weight_decay,
    )

    examples_per_step = args.batch_size * args.grad_accum
    inferred_steps = math.ceil((len(train_ds) * args.epochs) / max(1, examples_per_step))
    max_steps = args.max_steps if args.max_steps > 0 else max(1, inferred_steps)
    use_amp = device.startswith("cuda")

    print(
        f"[train] params={sum(p.numel() for p in model.parameters())/1e6:.1f}M "
        f"steps={max_steps} batch={args.batch_size} accum={args.grad_accum} device={device}"
    )
    print(
        "[train] recommended for 70M: high-quality instruction data, 5-20% LM mix, "
        "and refusal examples that teach 'I don't know' instead of bluffing."
    )

    started = time.time()
    best_val = float("inf")
    running_loss = 0.0
    running_acc = 0.0

    for step in range(max_steps):
        optimizer.zero_grad(set_to_none=True)
        micro_loss = 0.0
        micro_acc = 0.0
        for _ in range(args.grad_accum):
            use_lm_mix = lm_loader is not None and random.random() < args.lm_mix_ratio
            if use_lm_mix:
                x, y = lm_loader.sample_batch(args.batch_size, device)
            else:
                x, y = train_ds.sample_batch(args.batch_size, device)

            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
                logits, loss = model(x, y)
                loss = loss / args.grad_accum
            loss.backward()
            micro_loss += float(loss.item()) * args.grad_accum
            if not use_lm_mix:
                micro_acc += masked_token_accuracy(logits.float(), y)

        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        lr = cosine_lr(step, max_steps, args.warmup_steps, args.lr, args.min_lr)
        for group in optimizer.param_groups:
            group["lr"] = lr
        optimizer.step()

        running_loss += micro_loss
        running_acc += micro_acc / max(1, args.grad_accum)

        if step % args.log_every == 0 or step == max_steps - 1:
            elapsed = time.time() - started
            print(
                f"[step {step:05d}/{max_steps}] "
                f"loss={running_loss / max(1, args.log_every):.4f} "
                f"acc={running_acc / max(1, args.log_every):.4f} "
                f"lr={lr:.6f} grad={float(grad_norm):.3f} "
                f"time={elapsed/60:.1f}m"
            )
            running_loss = 0.0
            running_acc = 0.0

        should_eval = val_ds is not None and (step % args.eval_every == 0 or step == max_steps - 1)
        if should_eval:
            val_loss, val_acc = evaluate(model, val_ds, args.batch_size, device)
            print(f"[eval {step:05d}] val_loss={val_loss:.4f} val_acc={val_acc:.4f}")
            if val_loss < best_val:
                best_val = val_loss
                save_checkpoint(args.out_ckpt, model, config, step, args, best_val)
                print(f"[save] improved checkpoint -> {args.out_ckpt}")

        should_save = step > 0 and step % args.save_every == 0
        if should_save and val_ds is None:
            save_checkpoint(args.out_ckpt, model, config, step, args, None)
            print(f"[save] checkpoint -> {args.out_ckpt}")

        if args.snapshot_every > 0 and step > 0 and step % args.snapshot_every == 0:
            base, ext = os.path.splitext(args.out_ckpt)
            snap = f"{base}_step{step:04d}{ext}"
            save_checkpoint(snap, model, config, step, args, None)
            print(f"[snapshot] -> {snap}")

    save_checkpoint(args.out_ckpt, model, config, max_steps, args, best_val if val_ds else None)
    print(f"[done] final checkpoint -> {args.out_ckpt}")


def save_checkpoint(path: str, model, config: Dict, step: int, args, best_val: Optional[float]):
    state = model.state_dict()
    torch.save(
        {
            "model": state,
            "config": config,
            "step": step,
            "instruction_tuned": True,
            "chat_template": "triple_hash_v1",
            "default_system_prompt": args.system_prompt,
            "best_val": best_val,
        },
        path,
    )


if __name__ == "__main__":
    main()
