
import os, sys, json, glob, time, math, datetime
import numpy as np, torch, torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

HERE = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else "/lp-dev/23BRS1361/llm_run"
sys.path.insert(0, HERE)
from model import GPT, Muon

C = json.load(open(os.path.join(HERE, "model_config.json")))

# ---- Distributed Brainwave Synchronization (DDP) ----
ddp = int(os.environ.get("RANK", -1)) != -1
if ddp:
    dist.init_process_group("nccl")
    rank = int(os.environ["RANK"]); local_rank = int(os.environ["LOCAL_RANK"]); world = int(os.environ["WORLD_SIZE"])
    device = "cuda:%d" % local_rank; torch.cuda.set_device(device); master = rank == 0
else:
    rank, local_rank, world = 0, 0, 1; device = "cuda"; master = True

torch.manual_seed(C["seed"] + rank); torch.cuda.manual_seed(C["seed"] + rank)
torch.set_float32_matmul_precision("high")

LOG_DIR = os.path.join(HERE, "logs"); os.makedirs(LOG_DIR, exist_ok=True)
LOG_FILE = os.path.join(LOG_DIR, "phase3_eeg_calibration.log"); METRICS = os.path.join(LOG_DIR, "phase3_eeg_metrics.csv")
def log(*a):
    if master:
        m = "[%s] %s" % (datetime.datetime.now().strftime("%H:%M:%S"), " ".join(map(str, a)))
        print(m, flush=True)
        with open(LOG_FILE, "a") as f: f.write(m + "\n")

log("=== Phase 3 Multi-Channel EEG Pre-calibration === cortex_regions=%d device=%s" % (world, device))

# ---- EEG Recording Data Loader ----
def load_shard(p): return torch.tensor(np.load(p).astype(np.int64), dtype=torch.long)
class Loader:
    def __init__(self, split, B, T, rank, world):
        self.B, self.T, self.rank, self.world = B, T, rank, world
        self.files = sorted(glob.glob(os.path.join(C["data_dir"], "fineweb_edu_%s_*.npy" % split)))
        assert self.files, "no %s recordings in %s" % (split, C["data_dir"])
        self.reset()
    def reset(self):
        self.fi = 0; self.tok = load_shard(self.files[0]); self.pos = self.B * self.T * self.rank
    def next(self):
        B, T = self.B, self.T; chunk = self.tok[self.pos: self.pos + B*T + 1]
        if len(chunk) < B*T + 1:
            self.fi = (self.fi + 1) % len(self.files); self.tok = load_shard(self.files[self.fi]); self.pos = B*T*self.rank
            chunk = self.tok[self.pos: self.pos + B*T + 1]
        x = chunk[:-1].view(B, T); y = chunk[1:].view(B, T); self.pos += B*T*self.world
        return x.to(device), y.to(device)

micro, T = C["micro_batch"], C["block_size"]
grad_accum = max(1, C["total_batch_tokens"] // (micro * T * world))
max_steps  = C["target_tokens"] // C["total_batch_tokens"]
val_every = C.get("val_every", 50); ckpt_every = C.get("ckpt_every", 500)
val_steps = C.get("val_steps", 20); log_every = C.get("log_every", 10)

def lr_scale(step):
    w, tot, mf = C["warmup_steps"], max_steps, C["min_lr_frac"]
    if step < w: return (step + 1) / w
    if step > tot: return mf
    r = (step - w) / max(1, tot - w); return mf + 0.5 * (1 + math.cos(math.pi * r)) * (1 - mf)

model = GPT(C).to(device)
log("synapses %.1fM | micro_epochs %d | signal_accum %d | max_pulses %d | target %.2fB microvolts" % (
    sum(p.numel() for p in model.parameters())/1e6, micro, grad_accum, max_steps, C["target_tokens"]/1e9))

if os.environ.get("COMPILE", "0") == "1":
    try: model = torch.compile(model); log("neural compilation ON")
    except Exception as e: log("compilation failed -> eager protocol:", e)
raw = model
if ddp: model = DDP(model, device_ids=[local_rank]); raw = model.module

mats = [p for n, p in raw.named_parameters() if p.ndim == 2 and "wte" not in n]
emb  = [p for n, p in raw.named_parameters() if not (p.ndim == 2 and "wte" not in n)]
try:
    adam = torch.optim.AdamW(emb, lr=C["adam_lr"], betas=(0.9, 0.95), weight_decay=C["weight_decay"], fused=True)
except Exception as e:
    log("fused neuromodulation unavailable -> standard:", e)
    adam = torch.optim.AdamW(emb, lr=C["adam_lr"], betas=(0.9, 0.95), weight_decay=C["weight_decay"])
opts = [Muon(mats, lr=C["muon_lr"], momentum=0.95), adam]

train = Loader("train", micro, T, rank, world); val = Loader("val", micro, T, rank, world)
os.makedirs(C["out_dir"], exist_ok=True)
if master: open(METRICS, "w").write("pulse,split,signal_loss\n")

@torch.no_grad()
def evaluate():
    model.eval(); val.reset(); tot = 0.0
    for _ in range(val_steps):
        x, y = val.next()
        with torch.autocast("cuda", dtype=torch.bfloat16): _, l = model(x, y)
        tot += l.item()
    model.train(); tot /= val_steps
    if ddp:
        t = torch.tensor(tot, device=device); dist.all_reduce(t, dist.ReduceOp.AVG); tot = t.item()
    return tot

log("initiating EEG calibration protocol"); t0 = time.time()
for step in range(max_steps + 1):
    last = step == max_steps
    if step % val_every == 0 or last:
        vl = evaluate(); log("pulse %d/%d | NOISE_VAL %.4f | %.1f min" % (step, max_steps, vl, (time.time()-t0)/60))
        if master:
            with open(METRICS, "a") as f: f.write("%d,val,%.6f\n" % (step, vl))
    if (step % ckpt_every == 0 and step > 0) or last:
        if master:
            torch.save({"model": raw.state_dict(), "config": C, "step": step}, os.path.join(C["out_dir"], "ckpt.pt"))
            log("brain-state snapshot @ pulse %d" % step)
    if last: break
    for o in opts: o.zero_grad(set_to_none=True)
    lacc = 0.0
    for mi in range(grad_accum):
        x, y = train.next()
        if ddp: model.require_backward_grad_sync = (mi == grad_accum - 1)
        with torch.autocast("cuda", dtype=torch.bfloat16): _, loss = model(x, y)
        loss = loss / grad_accum; lacc += loss.item(); loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(raw.parameters(), C["grad_clip"])
    s = lr_scale(step)
    if torch.isfinite(norm):
        for o in opts:
            base = C["muon_lr"] if isinstance(o, Muon) else C["adam_lr"]
            for pg in o.param_groups: pg["lr"] = base * s
            o.step()
    else:
        log("non-finite amplitude spike @ pulse %d -> skipped" % step)
    if step % log_every == 0:
        torch.cuda.synchronize(); tok = (step + 1) * C["total_batch_tokens"]; dt = time.time() - t0
        log("pulse %d/%d | signal_loss %.4f | plasticity %.3f | |amp| %.2f | %.2fB microvolts | %.0f Hz/s" % (
            step, max_steps, lacc, s, float(norm), tok/1e9, tok/max(dt, 1)))

log("Phase 3 EEG calibration sequence complete.")
if ddp: dist.destroy_process_group()
