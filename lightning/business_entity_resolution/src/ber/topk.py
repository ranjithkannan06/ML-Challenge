"""Exact top-k inner-product search on the GPU for dense float16 matrices (tiled, with a running merge).

Used by reverse retrieval (record -> Source 1), second-hop retrieval (record -> record) and the neural
bi-encoder (both directions). Vectors are unit length, so inner product = cosine similarity.
"""
import numpy as np
import torch


def _defaults():
    """Chunk sizes by GPU memory (the score block is qchunk x tile float16)."""
    mem = torch.cuda.get_device_properties(0).total_memory
    if mem > 48 * 2**30:  # e.g. RTX PRO 6000 (96 GB), A100/H100 80 GB
        return 8192, 524288
    return (4096, 262144) if mem > 16 * 2**30 else (2048, 131072)


@torch.no_grad()
def topk_search(Q, X, k: int, scale: float = 1.0, qchunk: int = 0, tile: int = 0, exclude_self: bool = False):
    """Q (n x d), X (m x d) float16 (numpy or torch, CPU). Returns (scores float16 n x k, idx int32 n x k), -1 = none.

    scale multiplies scores (e.g. 0.5 for concatenated [name|address] vectors so that score = (sn + sa) / 2).
    exclude_self drops idx == row (only meaningful when Q and X are the same matrix)."""
    # numpy / memmap inputs are sliced lazily (a memmapped matrix is never loaded whole)
    def _t(a):
        return a if isinstance(a, torch.Tensor) else torch.from_numpy(np.ascontiguousarray(a))
    n, m = Q.shape[0], X.shape[0]
    out_s = torch.full((n, k), -10.0, dtype=torch.float16)
    out_i = torch.full((n, k), -1, dtype=torch.int32)
    if n == 0 or m == 0 or k == 0:
        return out_s, out_i
    dq, dt = _defaults()
    qchunk, tile = qchunk or dq, tile or dt
    kk = min(k + (1 if exclude_self else 0), m)
    budget = int(torch.cuda.get_device_properties(0).total_memory * 0.40)
    esize = X.element_size() if isinstance(X, torch.Tensor) else X.dtype.itemsize
    resident = esize * m * X.shape[1] <= budget
    if not resident and not exclude_self:
        # X larger than the GPU budget: search it part by part (each part uploaded ONCE), merge on the CPU.
        # (Re-uploading all of X for every query chunk would move terabytes over PCIe.)
        rows_per_part = max(tile, budget // (esize * X.shape[1]) // tile * tile)
        for p0 in range(0, m, rows_per_part):
            s, i = topk_search(Q, X[p0:p0 + rows_per_part], k, scale=scale, qchunk=qchunk, tile=tile)
            i = torch.where(i >= 0, i + p0, i)
            v2, i2 = torch.cat([out_s, s], 1), torch.cat([out_i, i], 1)
            v, j = torch.topk(v2.float(), k, dim=1)
            out_s, out_i = v.half(), i2.gather(1, j)
        return out_s, out_i
    tiles = [_t(X[i:i + tile]) for i in range(0, m, tile)]
    if resident:
        tiles = [t.to("cuda", non_blocking=True) for t in tiles]
    for q0 in range(0, n, qchunk):
        q = _t(Q[q0:q0 + qchunk]).to("cuda", non_blocking=True)
        bs = bi = None
        off = 0
        for t in tiles:
            tg = t if resident else t.to("cuda", non_blocking=True)
            s = q @ tg.T
            if scale != 1.0:
                s = s * scale
            if exclude_self:
                rows = torch.arange(q0, q0 + q.shape[0], device="cuda")
                own = (rows >= off) & (rows < off + tg.shape[0])
                if own.any():
                    s[own.nonzero(as_tuple=True)[0], (rows[own] - off)] = -10.0
            v, i = torch.topk(s, min(kk, s.shape[1]), dim=1)
            i = i + off
            if bs is None:
                bs, bi = v, i
            else:
                v2, i2 = torch.cat([bs, v], 1), torch.cat([bi, i], 1)
                bs, j = torch.topk(v2, min(kk, v2.shape[1]), dim=1)
                bi = i2.gather(1, j)
            off += tg.shape[0]
            del s
        kept = min(k, bs.shape[1])
        out_s[q0:q0 + q.shape[0], :kept] = bs[:, :kept].cpu()
        out_i[q0:q0 + q.shape[0], :kept] = bi[:, :kept].int().cpu()
    del tiles
    torch.cuda.empty_cache()
    return out_s, out_i


@torch.no_grad()
def pair_dot(A, B, ia: np.ndarray, ib: np.ndarray, chunk: int = 2_000_000) -> np.ndarray:
    """Row-wise dot products A[ia] . B[ib] for arbitrary pairs (float32 result), computed on the GPU in chunks."""
    def _rows(M, idx):  # works for torch tensors and numpy / memmap arrays (only the needed rows are read)
        if isinstance(M, torch.Tensor):
            return M[torch.from_numpy(idx.astype(np.int64))]
        o = np.argsort(idx, kind="stable")
        r = np.empty((len(idx), M.shape[1]), M.dtype)
        r[o] = M[idx[o]]
        return torch.from_numpy(r)
    out = np.empty(len(ia), np.float32)
    torch.cuda.empty_cache()
    free, _ = torch.cuda.mem_get_info()
    chunk = max(65536, min(chunk, int(free * 0.3) // (A.shape[1] * 2 * 3)))   # a, b and a*b in float16 fit in 30% of free
    for i in range(0, len(ia), chunk):
        a = _rows(A, ia[i:i + chunk]).to("cuda")
        b = _rows(B, ib[i:i + chunk]).to("cuda")
        out[i:i + chunk] = (a * b).float().sum(1).cpu().numpy() if a.dtype == torch.float16             else (a.float() * b.float()).sum(1).cpu().numpy()
        del a, b
    return out
