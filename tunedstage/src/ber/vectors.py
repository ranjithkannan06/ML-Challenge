"""Char n-gram TF-IDF hashed vectors, randomly projected to dense unit vectors on GPU."""
import numpy as np
import torch
import torch.nn.functional as F

from .hashing import NF, SPECS, hash_chunk


def fit_idf(pool, kind, texts, chunk=50_000):
    """Fit IDF weights for one text kind from a sample of texts."""
    df = np.zeros(NF, dtype=np.int64)
    for X in pool.imap(hash_chunk, [(kind, texts[i:i + chunk]) for i in range(0, len(texts), chunk)]):
        df += np.bincount(X.indices, minlength=NF)
    return (np.log((1 + len(texts)) / (1 + df)) + 1).astype(np.float32)


class Projector:
    """Projects IDF-weighted char n-gram vectors to dense unit vectors with a fixed random matrix (GPU)."""
    def __init__(self, idf: dict, device="cuda"):
        """Create the fixed random projection matrices (seeded, reproducible)."""
        self.device = device
        self.idf = {k: torch.from_numpy(v).to(device) for k, v in idf.items()}
        self.R = {}
        for kind, (_, _, dim, seed) in SPECS.items():
            g = torch.Generator(device=device).manual_seed(seed)
            self.R[kind] = torch.randn(NF, dim, generator=g, device=device, dtype=torch.float16)

    @torch.no_grad()
    def project(self, kind, X):
        """X: binary CSR (n x NF) -> (n x dim) float16 unit rows (zero rows stay zero)."""
        cols = torch.from_numpy(X.indices.astype(np.int64)).to(self.device)
        offs = torch.from_numpy(X.indptr[:-1].astype(np.int64)).to(self.device)
        w = self.idf[kind][cols]
        seg = torch.repeat_interleave(torch.arange(X.shape[0], device=self.device),
                                      torch.from_numpy(np.diff(X.indptr)).to(self.device))
        norm = torch.zeros(X.shape[0], device=self.device).index_add_(0, seg, w * w).sqrt_()
        w = (w / norm.clamp_min(1e-6)[seg]).half()
        Y = F.embedding_bag(cols, self.R[kind], offs, mode="sum", per_sample_weights=w)
        return F.normalize(Y.float(), dim=1).half()


def vectorize(pool, proj, df, chunk=50_000):
    """Return dict kind -> CPU float16 tensor (len(df) x dim) for all SPECS kinds."""
    out = {}
    for kind, (col, _, dim, _) in SPECS.items():
        texts = df[col].tolist()
        parts = [proj.project(kind, X).cpu()
                 for X in pool.imap(hash_chunk, [(kind, texts[i:i + chunk])
                                                  for i in range(0, len(texts), chunk)])]
        out[kind] = torch.cat(parts) if parts else torch.zeros((0, dim), dtype=torch.float16)
    return out
