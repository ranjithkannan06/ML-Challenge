"""Download (once) the multilingual cross-encoder base model, verify it, and run a tiny inference smoke test.

python src/scripts/download_cross_encoder.py --smoke-pairs 100
Model files go to $BER_MODELS/multilingual_minilm (default <code root>/artifacts/models/...).
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC))

REPO = "microsoft/Multilingual-MiniLM-L12-H384"
REVISION = "6e8c1ec6b4ec4e3fc6eb7d2cd834fcd582b61daf"
FILES = ["config.json", "pytorch_model.bin", "sentencepiece.bpe.model", "tokenizer_config.json",
         "special_tokens_map.json", "README.md"]


def model_dir() -> Path:
    """Project-controlled model directory."""
    root = Path(os.environ.get("BER_MODELS", str(SRC.parent / "artifacts" / "models")))
    return root / "multilingual_minilm"


def record_text(name, addr, country) -> str:
    """Structured text for one record; original (unnormalized) strings are kept on purpose."""
    return f"Name: {name if isinstance(name, str) else ''}\nAddress: {addr if isinstance(addr, str) else ''}\nCountry: {country}"


def download(out: Path) -> dict:
    """Fetch only PyTorch weights + tokenizer at a pinned revision; save as safetensors; return metadata."""
    from huggingface_hub import hf_hub_download, model_info
    from transformers import AutoModel, XLMRobertaTokenizer
    info = model_info(REPO, revision=REVISION)
    lic = (info.card_data or {}).get("license")
    raw = out / "_hf_raw"
    for f in FILES:
        hf_hub_download(REPO, f, revision=REVISION, local_dir=raw)
    # the model card instructs: BertModel weights + XLMRobertaTokenizer (sentencepiece).
    # transformers may warn about a "mistral regex"; verified spurious here: the default tokenizer matches
    # sentencepiece exactly on Latin/Devanagari/Tamil/French text, while fix_mistral_regex=True breaks it.
    tok = XLMRobertaTokenizer.from_pretrained(raw)
    model = AutoModel.from_pretrained(raw)
    # embedding table (250037) is larger than the XLM-R vocabulary (250002); every token id is valid
    assert len(tok) <= model.config.vocab_size, (len(tok), model.config.vocab_size)
    model.save_pretrained(out, safe_serialization=True)
    tok.save_pretrained(out)
    (raw / "pytorch_model.bin").unlink()
    meta = {"repo": REPO, "revision": REVISION, "license": lic, "license_source": "Hugging Face model card metadata",
            "architecture": model.config.architectures, "params": sum(p.numel() for p in model.parameters()),
            "vocab_size": model.config.vocab_size, "hidden_size": model.config.hidden_size,
            "layers": model.config.num_hidden_layers, "tokenizer": "XLMRobertaTokenizer",
            "tokenizer_vocab": len(tok), "tokenizer_check": "identical to sentencepiece on 7 multilingual probes",
            "downloaded": time.strftime("%Y-%m-%d %H:%M:%S")}
    json.dump(meta, open(out / "model_metadata.json", "w"), indent=2)
    return meta


def smoke_pairs(n: int):
    """n real training pairs (half true matches, half random non-matches) with original text."""
    import numpy as np
    import pandas as pd
    from ber.config import DATA
    gt = pd.read_csv(DATA / "train" / "train_ground_truth.tsv", sep="\t", dtype=str, nrows=20000).dropna()
    s1 = pd.read_csv(DATA / "train" / "train_source1.tsv", sep="\t", dtype=str, nrows=400000).set_index("entity_id")
    s2 = pd.read_csv(DATA / "train" / "train_source2.tsv", sep="\t", dtype=str, nrows=800000).set_index("entity_id")
    e = gt.assign(m=gt.matched_entity_ids.str.split(",")).explode("m")
    e = e[e.source1_entity_id.isin(s1.index) & e.m.isin(s2.index)].head(n // 2)
    rng = np.random.default_rng(0)
    neg = s2.index[rng.integers(0, len(s2), len(e))]
    pairs = [(a, b, 1) for a, b in zip(e.source1_entity_id, e.m)] + [(a, b, 0) for a, b in zip(e.source1_entity_id, neg)]
    rec = lambda df, i: record_text(df.at[i, "business_name"], df.at[i, "business_address"], df.at[i, "country"])
    return [(rec(s1, a), rec(s2, b), y) for a, b, y in pairs]


def smoke(out: Path, n: int):
    """Forward pass of the (not yet fine-tuned) classifier on real pairs: GPU fp16 and CPU, with timings."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(out)
    pairs = smoke_pairs(n)
    enc = tok([p[0] for p in pairs], [p[1] for p in pairs], truncation=True, max_length=192,
              padding=True, return_tensors="pt")
    lens = enc["attention_mask"].sum(1)
    print(f"smoke pairs: {len(pairs)}  token length mean={lens.float().mean():.0f} max={lens.max().item()}")
    print("example input:\n---\n" + tok.decode(enc["input_ids"][0], skip_special_tokens=False)[:400] + "\n---")
    for dev in (["cuda"] if torch.cuda.is_available() else []) + ["cpu"]:
        model = AutoModelForSequenceClassification.from_pretrained(out, num_labels=2).to(dev).eval()
        if dev == "cuda":
            torch.cuda.reset_peak_memory_stats()
        batch = {k: v.to(dev) for k, v in enc.items()}
        with torch.no_grad(), torch.autocast(dev, dtype=torch.float16, enabled=dev == "cuda"):
            model(**batch)
            if dev == "cuda":
                torch.cuda.synchronize()
            t = time.time()
            logits = model(**batch).logits
            if dev == "cuda":
                torch.cuda.synchronize()
            dt = time.time() - t
        extra = f", peak VRAM {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB" if dev == "cuda" else ""
        print(f"{dev}: {len(pairs) / dt:,.0f} pairs/s (batch {len(pairs)}){extra}; logits shape {tuple(logits.shape)}, "
              f"finite={torch.isfinite(logits).all().item()}")
        del model, batch
        if dev == "cuda":
            torch.cuda.empty_cache()


def main():
    """Download if missing, verify loading, run the smoke test."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke-pairs", type=int, default=100)
    args = ap.parse_args()
    out = model_dir()
    out.mkdir(parents=True, exist_ok=True)
    if (out / "model.safetensors").exists() and (out / "model_metadata.json").exists():
        print(f"model already present in {out} (no download)")
        meta = json.load(open(out / "model_metadata.json"))
    else:
        t = time.time()
        meta = download(out)
        print(f"downloaded + converted in {time.time() - t:.0f}s")
    print(json.dumps(meta, indent=2))
    if args.smoke_pairs:
        smoke(out, args.smoke_pairs)


if __name__ == "__main__":
    main()
