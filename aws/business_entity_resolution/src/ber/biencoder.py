"""Neural bi-encoder for candidate retrieval (layer 1c): intfloat/multilingual-e5 (MIT), fine-tuned contrastively.

Text of a record: "query: <raw business name> | <normalized address>" (e5 convention, symmetric task).
Training: InfoNCE over (Source-1 text, true record text) with in-batch negatives plus one mined hard negative per
pair (a retrieved non-match of the same Source-1 entity). Each batch holds at most one positive per entity.
Embeddings are mean-pooled, L2-normalized float16.
"""
import math
import time

import numpy as np
import torch
import torch.nn.functional as F

MAX_LEN = 64


def record_text(name_raw, addr_n) -> list:
    """e5 input text of records."""
    return [f"query: {n} | {a}" if a else f"query: {n}" for n, a in zip(name_raw, addr_n)]


def _amp():
    return torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16


def _load(model_dir, tries: int = 4):
    """Load to the GPU; laptop drivers occasionally refuse an allocation right after a model was freed -> retry."""
    import gc
    from transformers import AutoModel, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(model_dir))
    for attempt in range(tries):
        try:
            return tok, AutoModel.from_pretrained(str(model_dir)).to("cuda")
        except torch.OutOfMemoryError:
            if attempt == tries - 1:
                raise
            gc.collect()
            torch.cuda.empty_cache()
            time.sleep(20 * (attempt + 1))


def _embed(model, batch):
    out = model(**batch).last_hidden_state
    m = batch["attention_mask"].unsqueeze(-1).to(out.dtype)
    return F.normalize((out * m).sum(1) / m.sum(1).clamp_min(1e-6), dim=-1)


def train_biencoder(base, out_dir, anchors: list, positives: list, negatives: list, batch: int = 128, lr: float = 2e-5,
                    tau: float = 0.05, max_minutes: float = 60, log=print, seed: int = 0) -> dict:
    """One epoch of InfoNCE. anchors/positives/negatives are aligned text lists, already ordered so that a batch
    never holds two positives of the same entity."""
    torch.manual_seed(seed)
    tok, model = _load(base)
    model.train()
    n = len(anchors)
    steps = n // batch
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    warm = max(1, int(0.05 * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm) * max(0.05, 1 - s / max(steps, 1)))
    dt = _amp()
    scaler = torch.amp.GradScaler("cuda", enabled=dt == torch.float16)
    t0, run = time.time(), 0.0
    step = 0
    for step in range(1, steps + 1):
        sl = slice((step - 1) * batch, step * batch)
        enc = tok(anchors[sl] + positives[sl] + negatives[sl], truncation=True, max_length=MAX_LEN, padding=True,
                  return_tensors="pt").to("cuda")
        with torch.autocast("cuda", dtype=dt):
            e = _embed(model, enc).float()
        a, p, ng = e[:batch], e[batch:2 * batch], e[2 * batch:]
        cand = torch.cat([p, ng], 0)
        target = torch.arange(batch, device="cuda")
        loss = (F.cross_entropy(a @ cand.T / tau, target) + F.cross_entropy(p @ a.T / tau, target)) / 2
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        sched.step()
        run = 0.98 * run + 0.02 * loss.item() if step > 1 else loss.item()
        el = time.time() - t0
        if step % 200 == 0 or step == steps:
            log(f"bi-encoder step {step:,}/{steps:,} loss {run:.4f} {step * batch / el:.0f} pairs/s "
                f"ETA {(steps - step) * el / step / 60:.0f} min")
        if el > max_minutes * 60:
            log(f"bi-encoder: time limit {max_minutes} min reached at step {step:,}/{steps:,}")
            break
    model.save_pretrained(str(out_dir))
    tok.save_pretrained(str(out_dir))
    del model, opt, scaler
    import gc
    gc.collect()
    torch.cuda.empty_cache()
    return {"pairs": n, "steps": step, "total_steps": steps, "final_loss": run, "minutes": (time.time() - t0) / 60,
            "amp": str(dt)}


@torch.no_grad()
def encode(model_dir, texts: list, out_path, batch: int = 512, log=print) -> None:
    """Embed texts to a float16 .npy (rows aligned with texts), longest-first batches for speed."""
    tok, model = _load(model_dir)
    model.eval()
    dim = model.config.hidden_size
    arr = np.lib.format.open_memmap(str(out_path), mode="w+", dtype=np.float16, shape=(len(texts), dim))
    order = np.argsort([-len(t) for t in texts], kind="stable")
    dt = _amp()
    t0 = time.time()
    for i in range(0, len(order), batch):
        idx = order[i:i + batch]
        enc = tok([texts[j] for j in idx], truncation=True, max_length=MAX_LEN, padding=True,
                  return_tensors="pt").to("cuda")
        with torch.autocast("cuda", dtype=dt):
            e = _embed(model, enc)
        arr[idx] = e.float().cpu().numpy().astype(np.float16)
        if (i // batch) % 500 == 0 and i:
            el = time.time() - t0
            log(f"  encoded {i:,}/{len(texts):,} ({i / el:.0f}/s, ETA {(len(texts) - i) / max(i / el, 1) / 60:.0f} min)")
    arr.flush()
    del arr, model
    torch.cuda.empty_cache()


def batch_order(entity: np.ndarray, rng) -> np.ndarray:
    """Order pair indices so that consecutive rounds hold one pair per entity (no same-entity in-batch negatives)."""
    df_round = np.zeros(len(entity), np.int64)
    seen = {}
    for i, e in enumerate(entity):
        df_round[i] = seen.get(e, 0)
        seen[e] = df_round[i] + 1
    out = []
    for r in range(int(df_round.max()) + 1 if len(entity) else 0):
        idx = np.flatnonzero(df_round == r)
        out.append(rng.permutation(idx))
    return np.concatenate(out) if out else np.zeros(0, np.int64)


def expected_minutes(n: int, per_s: float) -> float:
    return math.ceil(n / max(per_s, 1) / 60)
