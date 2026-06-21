"""
validate_dataset.py
===================
Sanity-checks the generated instruction data against the SAME pipeline the
trainer uses (prompting.normalize_record + the assistant-only masking logic from
train_instruct.build_supervised_example), without needing torch/tiktoken.

It verifies, for every record:
  * it parses with normalize_record (the trainer's loader path)
  * the conversation ends with an assistant turn
  * masking yields >=1 trained (assistant) token and masks system/user
  * the rendered example is comfortably under the training seq_len

Token counts are ESTIMATED (no tiktoken in this sandbox). For English text the
GPT-2 BPE ratio is ~4 chars/token; we use a conservative 3.0 chars/token so the
estimate is an UPPER bound on the real token count.
"""

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

from prompting import normalize_record, ROLE_HEADERS, DEFAULT_SYSTEM_PROMPT

SEQ_LEN = 512
CHARS_PER_TOKEN = 3.0  # conservative -> overestimates tokens


def stub_encode(text):
    """A tokenizer-agnostic stand-in: one 'token' per whitespace chunk.
    Used only to validate the *masking structure*, not real token ids."""
    return text.split()


def build_mask_check(record):
    """Replicates train_instruct.build_supervised_example masking structure."""
    messages = normalize_record(record, default_system=DEFAULT_SYSTEM_PROMPT)
    assert messages[-1]["role"] == "assistant", "must end with an assistant turn"
    n_trained = 0
    n_masked = 0
    rendered_chars = 0
    for m in messages:
        header = ROLE_HEADERS[m["role"]]
        toks = stub_encode(header) + stub_encode(m["content"]) + stub_encode("\n\n")
        rendered_chars += len(header) + len(m["content"]) + 2
        if m["role"] == "assistant":
            n_trained += len(toks)
        else:
            n_masked += len(toks)
    return n_trained, n_masked, rendered_chars


def check_file(path):
    n = 0
    dup = 0
    seen = set()
    max_chars = 0
    max_est_tokens = 0
    over_seq = 0
    no_assistant_tokens = 0
    bad = 0
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        n += 1
        key = line
        if key in seen:
            dup += 1
        seen.add(key)
        try:
            rec = json.loads(line)
            trained, masked, chars = build_mask_check(rec)
            if trained == 0:
                no_assistant_tokens += 1
            max_chars = max(max_chars, chars)
            est_tokens = chars / CHARS_PER_TOKEN
            max_est_tokens = max(max_est_tokens, est_tokens)
            if est_tokens > SEQ_LEN:
                over_seq += 1
        except Exception as exc:
            bad += 1
            print(f"  [BAD] {path}: {exc}: {line[:80]}")
    print(f"\n== {os.path.basename(path)} ==")
    print(f"  records            : {n}")
    print(f"  exact duplicates   : {dup}")
    print(f"  parse/mask failures: {bad}")
    print(f"  no assistant tokens: {no_assistant_tokens}")
    print(f"  max rendered chars : {max_chars}")
    print(f"  max est. tokens    : {max_est_tokens:.0f}  (seq_len={SEQ_LEN}; est. is an upper bound)")
    print(f"  records over seq   : {over_seq}")
    ok = (bad == 0 and no_assistant_tokens == 0 and over_seq == 0)
    print(f"  RESULT             : {'PASS' if ok else 'FAIL'}")
    return ok


if __name__ == "__main__":
    data_dir = os.path.join(ROOT, "data")
    all_ok = True
    for fn in ("instruct_train.jsonl", "instruct_val.jsonl"):
        p = os.path.join(data_dir, fn)
        if os.path.exists(p):
            all_ok &= check_file(p)
        else:
            print(f"[missing] {p}")
            all_ok = False
    print("\nOVERALL:", "PASS - data is ready for training" if all_ok else "FAIL - fix issues above")
    sys.exit(0 if all_ok else 1)
