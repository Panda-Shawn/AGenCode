"""Bounded parameter table (xa_zrot). theta: None / dict of values / tensor rows in [0,1]^DIM (one row per env or one shared row)."""
import torch


class Spec:
    def __init__(self, rows):
        self.names = [r[0] for r in rows]
        self.lo = torch.tensor([float(r[1]) for r in rows]); self.hi = torch.tensor([float(r[2]) for r in rows])
        self.default = {r[0]: float(r[3]) for r in rows}; self.DIM = len(rows)
        for k, lo, hi in zip(self.names, self.lo.tolist(), self.hi.tolist()):
            assert lo <= self.default[k] <= hi, (k, lo, self.default[k], hi)

    def encode(self, vals=None):
        v = dict(self.default); v.update(vals or {})
        bad = set(v) - set(self.names); assert not bad, f'unknown params {bad}'
        x = torch.tensor([float(v[k]) for k in self.names])
        return ((x - self.lo) / (self.hi - self.lo)).float()

    def values(self, row):
        row = torch.as_tensor(row, dtype=torch.float32).cpu().clamp(0, 1)
        return {k: float(v) for k, v in zip(self.names, (self.lo + row * (self.hi - self.lo)).tolist())}

    def decode(self, theta, n, device):
        if theta is None or isinstance(theta, dict): theta = self.encode(theta)
        th = torch.as_tensor(theta, dtype=torch.float32, device=device)
        if th.dim() == 1: th = th[None].expand(n, -1)
        assert th.shape == (n, self.DIM), (th.shape, n, self.DIM)
        lo, hi = self.lo.to(device), self.hi.to(device)
        v = lo + th.clamp(0, 1) * (hi - lo)
        return {k: v[:, i] for i, k in enumerate(self.names)}
