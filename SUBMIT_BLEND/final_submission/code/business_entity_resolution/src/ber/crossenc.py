"""Cross-encoder (microsoft/Multilingual-MiniLM-L12-H384, MIT, 118M params) for uncertain pairs.

Input: "<raw name> | <normalized address>" for the Source-1 record and the candidate, as one sequence pair.
The raw name keeps legal forms, scripts and spelling that the string features lose.
"""
import math
import time

import numpy as np
import pandas as pd
import torch

MAX_LEN = 96
CE_FEATURES = ["ce", "ce_gap_q", "ce_rank_q"]


def record_texts(name_raw, addr_n) -> list:
    """Cross-encoder text of records."""
    return [f"{n} | {a}" if a else str(n) for n, a in zip(name_raw, addr_n)]


def load(model_dir, device: str = "cuda"):
    """Tokenizer + sequence-classification model (1 logit)."""
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(model_dir))
    model = AutoModelForSequenceClassification.from_pretrained(str(model_dir), num_labels=1)
    return tok, model.to(device)


def tokenize(tok, a: list, b: list, bs: int = 20_000) -> list:
    """Token ids of sequence pairs (truncated to MAX_LEN)."""
    ids = []
    for i in range(0, len(a), bs):
        ids.extend(tok(a[i:i + bs], b[i:i + bs], truncation="longest_first", max_length=MAX_LEN)["input_ids"])
    return ids


def _batches(lengths: np.ndarray, bs: int, rng=None) -> list:
    """Length-bucketed batches (shuffled buckets when rng is given)."""
    n = len(lengths)
    if rng is None:
        order = np.argsort(lengths, kind="stable")
        return [order[i:i + bs] for i in range(0, n, bs)]
    perm = rng.permutation(n)
    out = []
    mega = bs * 50
    for i in range(0, n, mega):
        blk = perm[i:i + mega]
        blk = blk[np.argsort(lengths[blk], kind="stable")]
        out.extend(blk[j:j + bs] for j in range(0, len(blk), bs))
    rng.shuffle(out)
    return out


def _collate(ids: list, idx: np.ndarray, pad_id: int, device: str):
    """Padded input ids + attention mask on device."""
    L = max(len(ids[i]) for i in idx)
    x = np.full((len(idx), L), pad_id, np.int64)
    m = np.zeros((len(idx), L), np.int64)
    for r, i in enumerate(idx):
        s = ids[i]
        x[r, :len(s)] = s
        m[r, :len(s)] = 1
    return torch.from_numpy(x).to(device, non_blocking=True), torch.from_numpy(m).to(device, non_blocking=True)


def _amp_dtype():
    """bf16 only where it is fast (Ampere+, e.g. A10G, RTX 30xx); fp16 + loss scaling on T4 / V100."""
    return torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16


def train_ce(model_dir, out_dir, a: list, b: list, y: np.ndarray, bs: int = 64, lr: float = 8e-5,
             max_minutes: float = 120, log=print, seed: int = 0) -> dict:
    """Fine-tune one epoch (stops early at max_minutes); word embeddings frozen to save memory/time."""
    torch.manual_seed(seed)
    tok, model = load(model_dir)
    model.base_model.embeddings.word_embeddings.weight.requires_grad_(False)
    t0 = time.time()
    ids = tokenize(tok, a, b)
    lengths = np.array([len(s) for s in ids])
    log(f"CE: tokenized {len(ids):,} pairs in {time.time() - t0:.0f}s (mean length {lengths.mean():.1f})")
    batches = _batches(lengths, bs, np.random.default_rng(seed))
    total = len(batches)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    warm = max(1, int(0.03 * total))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm) * max(0.02, 1 - s / total))
    dt = _amp_dtype()
    scaler = torch.amp.GradScaler("cuda", enabled=dt == torch.float16)
    lossf = torch.nn.BCEWithLogitsLoss()
    yt = torch.tensor(y, dtype=torch.float32)
    model.train()
    t1, run, seen = time.time(), 0.0, 0
    step = 0
    for step, idx in enumerate(batches, 1):
        x, m = _collate(ids, idx, tok.pad_token_id, "cuda")
        with torch.autocast("cuda", dtype=dt):
            logit = model(input_ids=x, attention_mask=m).logits.squeeze(-1)
        loss = lossf(logit.float(), yt[idx].cuda(non_blocking=True))
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        scaler.step(opt)
        scaler.update()
        sched.step()
        run = 0.98 * run + 0.02 * loss.item() if step > 1 else loss.item()
        seen += len(idx)
        el = time.time() - t1
        if step % 500 == 0 or step == total:
            log(f"CE step {step:,}/{total:,} loss {run:.4f} {seen / el:.0f} pairs/s "
                f"ETA {(total - step) * el / step / 60:.0f} min")
        if el > max_minutes * 60:
            log(f"CE: time limit {max_minutes} min reached at step {step:,}/{total:,}")
            break
    model.save_pretrained(str(out_dir))
    tok.save_pretrained(str(out_dir))
    return {"pairs": len(ids), "steps": step, "total_steps": total, "final_loss": run,
            "minutes": (time.time() - t0) / 60, "amp": str(dt)}


@torch.no_grad()
def score(model, tok, a: list, b: list, bs: int = 256) -> np.ndarray:
    """Match probability of each pair (length-sorted batches, mixed precision)."""
    if not a:
        return np.zeros(0, np.float32)
    model.eval()
    ids = tokenize(tok, a, b)
    out = np.empty(len(ids), np.float32)
    dt = _amp_dtype()
    for idx in _batches(np.array([len(s) for s in ids]), bs):
        x, m = _collate(ids, idx, tok.pad_token_id, "cuda")
        with torch.autocast("cuda", dtype=dt):
            logit = model(input_ids=x, attention_mask=m).logits.squeeze(-1)
        out[idx] = torch.sigmoid(logit.float()).cpu().numpy()
    return out


def ce_features(qkey: np.ndarray, band: np.ndarray, ce_band: np.ndarray) -> pd.DataFrame:
    """ce score, gap to the entity's best ce, rank within the entity; NaN outside the uncertain band."""
    n = len(qkey)
    ce = np.full(n, np.nan, np.float32)
    gap = np.full(n, np.nan, np.float32)
    rank = np.full(n, np.nan, np.float32)
    if band.any():
        ce[band] = ce_band
        d = pd.DataFrame({"q": qkey[band], "c": ce_band})
        g = d.groupby("q", sort=False).c
        gap[band] = (d.c - g.transform("max")).values
        rank[band] = g.rank(ascending=False, method="first").values
    return pd.DataFrame({"ce": ce, "ce_gap_q": gap, "ce_rank_q": rank})


def auc(y: np.ndarray, p: np.ndarray) -> float:
    """ROC AUC without sklearn."""
    y = np.asarray(y).astype(bool)
    if y.all() or (~y).all():
        return math.nan
    r = pd.Series(p).rank().values
    return float((r[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum()))


def band_mask(qkey: np.ndarray, p1: np.ndarray, lo: float, hi: float, top_k: int = 0) -> np.ndarray:
    """Pairs sent to the cross-encoders: uncertain stage-1 probability (lo < p1 < hi) OR among the entity's top_k."""
    m = (p1 > lo) & (p1 < hi)
    if top_k > 0:
        r = pd.Series(p1).groupby(qkey).rank(ascending=False, method="first").values
        m |= (r <= top_k) & (p1 > 1e-4)
    return m


def prefixed(df: pd.DataFrame, prefix: str) -> pd.DataFrame:
    """Rename CE_FEATURES columns with a per-model prefix (several cross-encoders feed stage 3)."""
    return df.rename(columns={c: f"{prefix}{c}" for c in CE_FEATURES})
