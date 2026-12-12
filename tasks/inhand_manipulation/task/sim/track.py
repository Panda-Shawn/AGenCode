"""Batched torch replica of the bundle Tracker (success v1/v2) plus per-episode diagnostics."""
import torch
from services.hora.rotation_math import torch_pose_angular_velocity_xyzw as angvel


class BatchTracker:
    def __init__(self, priv, axis, fx=None):
        e = self.e = priv.e; n = priv.n; d = e.device; self.dt = priv.dt
        from sim import sim_overrides as _SO                                   # torque cap of the active sim setting (0.5 = bundle)
        self.lim = _SO.torque_limit(); self.thr = 0.998 * self.lim
        # per-tick per-joint saturation observer: wraps the instance's update_low_level_control (6 ticks per control step),
        # reads e.torques after each tick; counts are committed in update() with that step's active mask. Read-only: physics unchanged.
        nd = int(getattr(e, 'num_allegro_hand_dofs', 16)); z0 = lambda *sh: torch.zeros(n, *sh, device=d)
        self.sat_j, self.tq_j, self._pj, self._pt = z0(nd), z0(nd), z0(nd), z0(nd)
        self.sat_any, self.ticks, self._pa, self._pn = z0(), z0(), z0(), z0(); _orig = e.update_low_level_control
        def _llc():
            _orig(); t = e.torques.abs(); s_ = (t >= self.thr).float()
            self._pj += s_; self._pt += t; self._pa += s_.amax(1); self._pn += 1
        e.update_low_level_control = _llc
        self.clip = None                                                     # distal-phalanx clip audit (sim/clip.py), observer only
        if fx is not None:
            try:
                from sim.clip import Clip; self.clip = Clip(priv, fx)
            except Exception as ex:
                import sys; print(f'[track] clip audit disabled: {ex!r}', file=sys.stderr, flush=True)
        self.axis = torch.as_tensor(axis, dtype=torch.float32, device=d)      # (3,) or one axis per env (n,3)
        z = lambda: torch.zeros(n, device=d)
        self.prev = e.object_rot.clone(); self.p0 = e.object_pos.clone()
        self.steps, self.fwd, self.rev, self.off, self.max_xy, self.max_tilt, self.sat, self.tq = z(), z(), z(), z(), z(), z(), z(), z()
        self.fell = torch.zeros(n, dtype=torch.bool, device=d); self.min_z = e.object_pos[:, 2].clone()
        self.quarter = torch.zeros(n, 4, device=d); self.lin2 = z()

    def update(self, active):
        e = self.e; a = active.float()
        w = angvel(self.prev, e.object_rot, self.dt); self.prev = e.object_rot.clone()
        s = w @ self.axis if self.axis.dim() == 1 else (w * self.axis).sum(-1)
        self.fwd += a * s.clamp(min=0) * self.dt; self.rev += a * (-s).clamp(min=0) * self.dt
        self.off += a * ((w * w).sum(-1) - s * s).clamp(min=0).sqrt() * self.dt
        k = min(3, int(self.steps.max().item()) * 4 // 399); self.quarter[:, k] += a * s * self.dt
        self.steps += a
        p = e.object_pos; self.fell |= active & (p[:, 2] < .6)
        self.min_z = torch.where(active, torch.minimum(self.min_z, p[:, 2]), self.min_z)
        self.max_xy = torch.where(active, torch.maximum(self.max_xy, (p[:, :2] - self.p0[:, :2]).norm(dim=-1)), self.max_xy)
        q = e.object_rot; tilt = torch.acos((1 - 2 * (q[:, 0] ** 2 + q[:, 1] ** 2)).clamp(-1, 1))
        self.max_tilt = torch.where(active, torch.maximum(self.max_tilt, tilt), self.max_tilt)
        self.sat += a * (e.torques.abs() >= self.thr).float().mean(-1); self.tq += a * e.torques.abs().sum(-1)
        self.sat_j += a[:, None] * self._pj; self.tq_j += a[:, None] * self._pt; self.sat_any += a * self._pa; self.ticks += a * self._pn
        self._pj.zero_(); self._pt.zero_(); self._pa.zero_(); self._pn.zero_()
        self.lin2 += a * (e.object_linvel ** 2).sum(-1)
        if self.clip is not None:
            try: self.clip.update(active)
            except Exception as ex:
                import sys; print(f'[track] clip audit failed, disabled: {ex!r}', file=sys.stderr, flush=True); self.clip = None

    def result(self):
        dur = (self.steps * self.dt).clamp(min=1e-9); speed = (self.fwd - self.rev) / dur
        base = (self.steps >= 399) & ~self.fell
        ok = lambda lo, hi, r: base & (speed >= lo - 1e-5) & (speed <= hi + 1e-5) & (self.rev <= r * self.fwd + 1e-5)
        st = self.steps.clamp(min=1)
        r = dict(success=ok(.08, 1.5, .35), success_v1=ok(.5, 1.5, .1), steps=self.steps, fell=self.fell, speed=speed,
                 fwd=self.fwd, rev=self.rev, off=self.off, min_z=self.min_z, max_xy=self.max_xy, max_tilt=self.max_tilt,
                 sat=self.sat / st, torque=self.tq / st, lin2=self.lin2 / st, quarter=self.quarter)
        tk = self.ticks.clamp(min=1)
        r.update(sat_j=self.sat_j / tk[:, None], tq_j=self.tq_j / tk[:, None], sat_any=self.sat_any / tk, tau_lim=torch.full_like(tk, self.lim))
        if self.clip is not None: r.update(self.clip.result())
        return r
