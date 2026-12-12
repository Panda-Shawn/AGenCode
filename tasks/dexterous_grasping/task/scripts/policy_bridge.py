"""Policy subprocess started by the evaluator: runs services/tro_grasp/policy_worker.py in the policy Python."""
import os
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
import argparse
import multiprocessing as mp
from multiprocessing.connection import Client
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import scipy
from services.tro_grasp.policy_worker import policy_worker


def main():
    p=argparse.ArgumentParser();p.add_argument('--socket',required=True);args=p.parse_args()
    connection=Client(args.socket,family='AF_UNIX')
    spec=connection.recv();n=spec['n'];dof=spec['dof'];assignments=spec['assignments'];slots=[s for s,_ in assignments]
    ctx=mp.get_context('spawn');ss=ctx.RawArray('d',n*(2*dof+7));sa=ctx.RawArray('d',n*dof);sp=ctx.RawArray('i',n)
    states=np.frombuffer(ss,dtype=np.float64).reshape(n,2*dof+7)
    actions=np.frombuffer(sa,dtype=np.float64).reshape(n,dof);phases=np.frombuffer(sp,dtype=np.int32)
    connection.send(('runtime',dict(python=sys.version,executable=sys.executable,numpy=np.__version__,scipy=scipy.__version__,blas_threads=os.environ['OPENBLAS_NUM_THREADS'])))
    class Bridge:
        def recv(self):
            msg=connection.recv()
            if msg[0] in ['act','post']:
                states[:]=msg[2]
                return msg[:2]
            return msg
        def send(self,msg):
            if msg[0]=='acted':
                connection.send(('acted',dict(seconds=msg[1],slots=slots,actions=actions[slots].tolist(),phases=phases[slots].tolist())))
            else:connection.send(msg)
        def close(self):connection.close()
    policy_worker(Bridge(),spec['root'],spec['policy'],spec['split'],assignments,n,ss,sa,sp)

if __name__=='__main__':main()
