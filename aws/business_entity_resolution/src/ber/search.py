"""Streaming multi-view top-k cosine search on GPU.

Views: n=name, a=address, c=(name+address)/2, k=phonetic skeleton, d=(skeleton+address)/2.
For every kept (query, target) pair the three base similarities (name, addr, skel) are stored.
"""
import torch

NEG = -10.0
GROUP = 64


def _view_score(v, sn, sa, sk):
    """Score used to rank a view: name, address, skeleton or an average of two."""
    if v == "n":
        return sn
    if v == "a":
        return sa
    if v == "k":
        return sk
    if v == "c":
        return (sn + sa) * 0.5
    return (sk + sa) * 0.5


def topk_grouped(S, k):
    """Exact top-k along dim 1: top-k groups by group max contain the top-k elements."""
    Q, T = S.shape
    if T % GROUP or T // GROUP < k:
        top = S.topk(min(k, T), dim=1, sorted=False)
        return top.values, top.indices
    Sg = S.view(Q, T // GROUP, GROUP)
    gi = Sg.amax(2).topk(k, dim=1, sorted=False).indices
    cand = Sg.gather(1, gi.unsqueeze(-1).expand(-1, -1, GROUP)).view(Q, k * GROUP)
    tv = cand.topk(k, dim=1, sorted=False)
    return tv.values, gi.gather(1, tv.indices // GROUP) * GROUP + tv.indices % GROUP


class MultiViewSearch:
    """Holds one batch of queries and their running top-k state on the GPU."""

    def __init__(self, qvecs: dict, ks: dict, device="cuda", qchunk=2048, tile=131072):
        """Move query vectors to GPU and allocate the running top-k state per view."""
        self.q = {k: v.to(device) for k, v in qvecs.items()}
        self.nq = self.q["name"].shape[0]
        self.ks = ks
        self.qchunk = qchunk
        self.tile = tile
        self.state = {v: [torch.full((self.nq, k), NEG, dtype=torch.float16, device=device),
                          torch.full((self.nq, k), -1, dtype=torch.int32, device=device),
                          torch.zeros((self.nq, k, 3), dtype=torch.float16, device=device)]
                      for v, k in ks.items()}

    @torch.no_grad()
    def add_block(self, T: dict, offset: int):
        """T: GPU float16 vectors of a contiguous target block starting at local offset."""
        nt = T["name"].shape[0]
        for q0 in range(0, self.nq, self.qchunk):
            q1 = min(q0 + self.qchunk, self.nq)
            Q = {k: v[q0:q1] for k, v in self.q.items()}
            for t0 in range(0, nt, self.tile):
                t1 = min(t0 + self.tile, nt)
                sn = Q["name"] @ T["name"][t0:t1].T
                sa = Q["addr"] @ T["addr"][t0:t1].T
                sk = Q["skel"] @ T["skel"][t0:t1].T
                for v, k in self.ks.items():
                    vals, idx = topk_grouped(_view_score(v, sn, sa, sk), k)
                    feats = torch.stack([sn.gather(1, idx), sa.gather(1, idx), sk.gather(1, idx)], -1)
                    st = self.state[v]
                    S = torch.cat([st[0][q0:q1], vals], 1)
                    I = torch.cat([st[1][q0:q1], (idx + offset + t0).int()], 1)
                    Fe = torch.cat([st[2][q0:q1], feats], 1)
                    top = S.topk(k, dim=1).indices
                    st[0][q0:q1] = S.gather(1, top)
                    st[1][q0:q1] = I.gather(1, top)
                    st[2][q0:q1] = Fe.gather(1, top.unsqueeze(-1).expand(-1, -1, 3))
                del sn, sa, sk

    def result_cpu(self):
        """Copy the per-view (score, target index, base similarities) state to CPU."""
        return {v: [x.cpu() for x in st] for v, st in self.state.items()}
