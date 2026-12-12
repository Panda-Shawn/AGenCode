"""Quaternion math (default dt = 1/30)."""
import math

ROTATION_METRIC_VERSION = 'so3_shortest_arc_v2'

def torch_pose_angular_velocity_xyzw(previous, current, dt):
    """Batched world SO(3) velocity, invariant to either quaternion's sign.

    Lazy torch import keeps the CPU-only policy/metric helpers lightweight.
    This changes operator telemetry only, not native dynamics or rewards.
    """
    import torch
    p = previous / torch.linalg.vector_norm(previous, dim=-1, keepdim=True).clamp_min(1e-12)
    q = current / torch.linalg.vector_norm(current, dim=-1, keepdim=True).clamp_min(1e-12)
    pv, pw = p[..., :3], p[..., 3:]
    qv, qw = q[..., :3], q[..., 3:]
    vector = pw*qv - qw*pv - torch.cross(qv, pv, dim=-1)
    scalar = qw*pw + (qv*pv).sum(dim=-1, keepdim=True)
    sign = torch.where(scalar < 0, -torch.ones_like(scalar), torch.ones_like(scalar))
    vector, scalar = vector*sign, scalar*sign
    norm = torch.linalg.vector_norm(vector, dim=-1, keepdim=True)
    scale = torch.where(norm > 1e-8, 2*torch.atan2(norm, scalar)/norm.clamp_min(1e-12), 2*torch.ones_like(norm)) / dt
    return vector*scale

def normalized_quaternion(quaternion_wxyz):
    q = list(map(float, quaternion_wxyz))
    if len(q) != 4 or not all(math.isfinite(x) for x in q):
        raise ValueError('Spin metric requires a finite wxyz quaternion')
    norm = math.sqrt(sum(x*x for x in q))
    if norm < 1e-8:
        raise ValueError('Spin metric requires a nonzero quaternion')
    return [x/norm for x in q]

def pose_angular_velocity(previous_wxyz, current_wxyz, dt=1./30):
    """World-frame SO(3) log(q_current * inverse(q_previous)) / dt.

    This is interval-average motion at the control frequency, not the simulator's
    instantaneous velocity field. Sign-equivalent quaternions give identical motion.
    """
    if not math.isfinite(dt) or dt <= 0:
        raise ValueError('dt must be finite and positive')
    a, b, c, d = normalized_quaternion(current_wxyz)
    e, f, g, h = normalized_quaternion(previous_wxyz)
    q = [a*e+b*f+c*g+d*h, -a*f+b*e-c*h+d*g,
         -a*g+b*h+c*e-d*f, -a*h-b*g+c*f+d*e]
    if q[0] < 0:
        q = [-x for x in q]
    n = math.sqrt(sum(x*x for x in q[1:]))
    scale = (2.*math.atan2(n, q[0])/n if n > 1e-12 else 2.) / dt
    return [x*scale for x in q[1:]]
