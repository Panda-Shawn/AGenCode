"""Environment for a child process on GPU g: with PRIM_MPS=1 and a running private MPS daemon (env/mps/mps<g>/pipe) the client connects
to it (device 0 = GPU g); otherwise plain CUDA_VISIBLE_DEVICES=g."""
import os
from pathlib import Path
W = Path(__file__).resolve().parents[1]


def gpu_env(g, base=None):
    env = dict(base if base is not None else os.environ)
    pipe = W / 'env/mps' / f'mps{g}' / 'pipe'
    if env.get('PRIM_MPS') == '1' and (pipe / 'control').exists():
        env.update(CUDA_MPS_PIPE_DIRECTORY=str(pipe), CUDA_VISIBLE_DEVICES='0')
    else:
        env.pop('CUDA_MPS_PIPE_DIRECTORY', None); env['CUDA_VISIBLE_DEVICES'] = str(g)
    return env
