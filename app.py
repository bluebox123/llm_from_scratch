"""
Local inference server for the FineWeb-Edu GPT.

Loads ckpt.pt (or MODEL_CKPT), serves a small web UI (index.html) and:
  GET  /api/benchmarks  -> training metrics (benchmarks.json)
  GET  /api/info        -> model info
  POST /api/generate    -> {prompt, max_new, temp, top_k, rep_pen,
                            web, context_url} -> {text, source}

Web-context mode (optional): if the request sets web=true or a context_url, the
server fetches real text and feeds it to the model as grounded context, using the
"answer only from the context" format the instruction-tuned model was trained on.
This is the reliable way to get a tiny model to answer about things it can't know.

Run:  python app.py   then open  http://127.0.0.1:5000
"""
import os
import re
import urllib.parse
import urllib.request

import torch
import torch.nn.functional as F
import tiktoken
from flask import Flask, request, jsonify, send_from_directory

from model import GPT
from prompting import (
    DEFAULT_SYSTEM_PROMPT,
    build_inference_prompt,
    extract_assistant_reply,
    render_messages,
)

HERE = os.path.dirname(os.path.abspath(__file__))
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CKPT_PATH = os.environ.get("MODEL_CKPT", os.path.join(HERE, "ckpt.pt"))

print(f"[boot] loading checkpoint on {DEVICE} from {CKPT_PATH} ...")
ckpt = torch.load(CKPT_PATH, map_location=DEVICE)
CONF = ckpt["config"]
INSTRUCTION_TUNED = bool(ckpt.get("instruction_tuned", False))
SYSTEM_PROMPT = ckpt.get("default_system_prompt", DEFAULT_SYSTEM_PROMPT)
GROUNDED_SYSTEM = (
    "You are a helpful, concise assistant. Answer using ONLY the provided context. "
    "If the answer is not in the context, say you don't know. Do not make up facts."
)
model = GPT(CONF)
state = {k.replace("_orig_mod.", ""): v for k, v in ckpt["model"].items()}
missing, unexpected = model.load_state_dict(state, strict=False)
if missing:
    print("[warn] missing keys:", missing)
if unexpected:
    print("[warn] unexpected keys:", unexpected)
model.to(DEVICE).eval()
N_PARAMS = sum(p.numel() for p in model.parameters())
print(f"[boot] model ready: {N_PARAMS/1e6:.1f}M params | ctx {CONF['block_size']} | instruction_tuned={INSTRUCTION_TUNED}")

enc = tiktoken.get_encoding("gpt2")
EOT = enc.eot_token


# --------------------------------------------------------------------------- #
# Web-context retrieval helpers (best-effort, dependency-free)
# --------------------------------------------------------------------------- #

def _http_get(url, timeout=15):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (fineweb-gpt)"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read()
    return raw.decode("utf-8", "ignore")


def fetch_url_text(url, max_chars=600):
    """Fetch a page and return cleaned visible text, truncated to fit the model."""
    html = _http_get(url)
    html = re.sub(r"<(script|style|noscript)[^>]*>.*?</\1>", " ", html, flags=re.S | re.I)
    text = re.sub(r"<[^>]+>", " ", html)
    text = re.sub(r"&[a-zA-Z#0-9]+;", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text[:max_chars]


def web_search_url(query):
    """Best-effort: return the top result URL. Tries DuckDuckGo HTML, then Lite."""
    q = urllib.parse.quote(query)
    for endpoint in ("https://html.duckduckgo.com/html/?q=", "https://lite.duckduckgo.com/lite/?q="):
        try:
            html = _http_get(endpoint + q)
        except Exception as exc:
            print(f"[web] {endpoint} failed: {exc}")
            continue
        m = (re.search(r'href="(https?://[^"]*uddg=[^"]+)"', html)
             or re.search(r'href="(//duckduckgo\.com/l/\?[^"]*uddg=[^"]+)"', html)
             or re.search(r'result__a"[^>]*href="([^"]+)"', html))
        if not m:
            continue
        href = m.group(1)
        if href.startswith("//"):
            href = "https:" + href
        qs = urllib.parse.parse_qs(urllib.parse.urlparse(href).query)
        if "uddg" in qs:
            return qs["uddg"][0]
        if href.startswith("http") and "duckduckgo.com" not in href:
            return href
    return None


def get_web_context(prompt, context_url):
    """Returns (context_text, source_url, error_message)."""
    try:
        if context_url:
            return fetch_url_text(context_url), context_url, None
        url = web_search_url(prompt)
        if not url:
            return None, None, "web search returned no usable result link"
        return fetch_url_text(url), url, None
    except Exception as exc:
        msg = f"{type(exc).__name__}: {exc}"
        print(f"[web] retrieval failed: {msg}")
        return None, None, msg


def build_grounded_prompt(question, context):
    # Match the EXACT format grounded examples were trained in (same system prompt,
    # "Answer using only the context." + question + "Context:\n...").
    user = f"Answer using only the context.\n\n{question}\n\nContext:\n{context}"
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]
    return render_messages(messages, add_assistant_prefix=True)


# --------------------------------------------------------------------------- #
# Generation
# --------------------------------------------------------------------------- #

@torch.no_grad()
def generate(prompt, max_new=120, temp=0.9, top_k=50, rep_pen=1.3,
             system_prompt=None, raw_prompt=False, context=None):
    model_prompt = prompt
    if INSTRUCTION_TUNED and not raw_prompt:
        if context:
            model_prompt = build_grounded_prompt(prompt, context)
        else:
            model_prompt = build_inference_prompt(prompt, system_prompt or SYSTEM_PROMPT)

    ids = enc.encode(model_prompt) if model_prompt else [EOT]
    ids = ids[-(CONF["block_size"] - max_new):] if len(ids) > CONF["block_size"] - 8 else ids
    idx = torch.tensor([ids], device=DEVICE)
    gen_ids = []
    for _ in range(max_new):
        cond = idx[:, -CONF["block_size"]:]
        out = model(cond)
        logits = (out[0] if isinstance(out, tuple) else out)[:, -1, :].float()
        for t in set(idx[0].tolist()):
            lt = logits[0, t]
            logits[0, t] = lt / rep_pen if lt > 0 else lt * rep_pen
        logits = logits / max(temp, 1e-5)
        if top_k:
            v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
            logits[logits < v[:, [-1]]] = -float("inf")
        probs = F.softmax(logits, dim=-1)
        nxt = torch.multinomial(probs, 1)
        tid = int(nxt.item())
        idx = torch.cat([idx, nxt], dim=1)
        if tid == EOT and len(gen_ids) > 2:
            break
        gen_ids.append(tid)
        # Stop at the end of the assistant turn: a blank line or a new role
        # header. This trims the rambling tail a tiny model produces after its
        # actual answer.
        tail = enc.decode(gen_ids[-16:])
        if len(gen_ids) > 3 and ("\n\n" in tail or "###" in tail):
            break
    text = enc.decode(idx[0].tolist())
    if INSTRUCTION_TUNED and not raw_prompt:
        return extract_assistant_reply(text)
    return text


app = Flask(__name__)


@app.route("/")
def home():
    return send_from_directory(HERE, "index.html")


@app.route("/api/benchmarks")
def benchmarks():
    return send_from_directory(HERE, "benchmarks.json")


@app.route("/api/info")
def info():
    return jsonify({
        "device": DEVICE,
        "params_m": round(N_PARAMS / 1e6, 1),
        "context": CONF["block_size"],
        "instruction_tuned": INSTRUCTION_TUNED,
        "checkpoint": os.path.basename(CKPT_PATH),
    })


@app.route("/api/generate", methods=["POST"])
def gen():
    d = request.get_json(force=True)
    prompt = d.get("prompt", "")
    use_web = bool(d.get("web", False))
    context_url = (d.get("context_url") or "").strip()
    context, source, weberr = (None, None, None)
    if use_web or context_url:
        context, source, weberr = get_web_context(prompt, context_url)
    text = generate(
        prompt,
        max_new=int(d.get("max_new", 120)),
        temp=float(d.get("temp", 0.9)),
        top_k=int(d.get("top_k", 50)),
        rep_pen=float(d.get("rep_pen", 1.3)),
        system_prompt=d.get("system_prompt"),
        raw_prompt=bool(d.get("raw_prompt", False)),
        context=context,
    )
    resp = {"text": text, "source": source}
    if (use_web or context_url) and not context:
        resp["text"] = (f"(couldn't fetch web context - {weberr}; answered without it)\n\n" + text)
    return jsonify(resp)


if __name__ == "__main__":
    print("[boot] open http://127.0.0.1:5000")
    app.run(host="127.0.0.1", port=5000, debug=False)
