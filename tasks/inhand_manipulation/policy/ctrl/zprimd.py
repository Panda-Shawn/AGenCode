"""DIRECTION-AFFINE PARAMETERS: one parameter set for both turning directions, with a fixed per-quantity offset that is affine in a
direction variable x (p_i = a_i x + b_i).
ZPrimD = ZPrimX (unchanged) with ONE continuous direction variable computed from the commanded rotation axis t (unit,
world; the hand is mounted identically in every fixture):
        x = (1 + t_z) / 2          (-Z -> 0 exactly, +Z -> 1 exactly, a horizontal axis -> 1/2)
and every quantity k in A_KEYS is   p_k(x) = b_k + a_k x   (b_k = the json value of k, a_k = the json value of 'dir_' + k; ONE a_k per
quantity, shared by all shapes and sizes).  All other quantities: a = 0 (not even a parameter).  At x = 0 the theta row is passed through
untouched -> -Z is bit-identical to ZPrimX for ANY a_*.  Values are clipped to k's bounds.
ZPrimX's +Z-only SWITCHES (dzp_*, pz_rot, pz_rgo, dzp_rl) are flags, not affine in x: they must stay 0 here (asserted); the B2 arc
placement dzp_f is the same thing as a(daz_f) (home_f = HOME_f + daz_f + a(daz_f) x).

A_KEYS = the quantities with a stated KINEMATIC reason to depend on the turning direction:
  daz_i, daz_m, daz_r, daz_t  HOME azimuth of each finger's walking arc (hand-fixed, NOT progress-frame): the gait lands at the arc end
                              AHEAD of the rotation, i.e. at opposite arc ends for -Z / +Z, while each finger's reachable azimuth window
                              is fixed by its kinematics and not centred on HOME (thumb: -Z lands at -83 deg inside its reach, +Z lands
                              at -129.6 deg = the edge of its reach, zprimx.py B2).
(further keys only after the progress-frame audit / clean attribution, each with its reason here.)"""
import torch
from ctrl.spec import Spec
from ctrl.zprimx import ZPrimX

A_KEYS = ['daz_i', 'daz_m', 'daz_r', 'daz_t']
SWITCHES = ['dzp_i', 'dzp_m', 'dzp_r', 'dzp_t', 'pz_rot', 'pz_rgo', 'dzp_rl']
_B = ZPrimX.SPEC
_ROWS = [(k, lo, hi, _B.default[k]) for k, lo, hi in zip(_B.names, _B.lo.tolist(), _B.hi.tolist())]
_ROWS += [('dir_' + k, -(hi - lo), hi - lo, 0.0) for k, lo, hi, _ in _ROWS if k in A_KEYS]


def direction_x(target_axis):
    t = torch.as_tensor(target_axis, dtype=torch.float64); t = t / t.norm()
    return float((1.0 + t[2]) / 2.0)


class ZPrimD(ZPrimX):
    SPEC = Spec(_ROWS)
    DIM = SPEC.DIM

    def __init__(self, fx, priv, theta=None):
        S = self.SPEC
        if theta is None or isinstance(theta, dict): theta = S.encode(theta)
        th = torch.as_tensor(theta, dtype=torch.float32)
        lo, hi = S.lo.to(th.device).double(), S.hi.to(th.device).double()
        v = lo + th.double().clamp(0, 1) * (hi - lo)
        for k in SWITCHES:                                                   # flags are not affine in x -> must be at their default
            i = S.names.index(k); assert bool((v[..., i] == S.default[k]).all()), f'{k} is a +Z-only switch: keep it at {S.default[k]}'
        x = direction_x(fx['target_axis']); self.x_dir = x
        if x != 0.0:
            th = th.clone()
            for k in A_KEYS:
                i, j = S.names.index(k), S.names.index('dir_' + k)
                a = v[..., j]
                if not bool((a != 0).any()): continue                        # a_k = 0 -> untouched
                p = (v[..., i] + a * x).clamp(float(S.lo[i]), float(S.hi[i]))
                th[..., i] = torch.where(a != 0, ((p - lo[i]) / (hi[i] - lo[i])).float(), th[..., i])
        super().__init__(fx, priv, th)
