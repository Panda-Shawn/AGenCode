import argparse
from pathlib import Path
from services.tro_grasp.xarm_joint_isaacsim import run
def main():
 p=argparse.ArgumentParser()
 for n in ("root","policy","output","asset-cache","policy-python"):p.add_argument("--"+n,type=Path,required=True)
 p.add_argument("--split",choices=["train","test"],default="train")
 p.add_argument("--indices",required=True)
 p.add_argument("--steps",type=int,default=200)
 p.add_argument("--workers",type=int,default=8)
 p.add_argument("--video-count",type=int,default=0)
 a=p.parse_args()
 # The policy process runs from the task directory: make file arguments independent of the caller's cwd.
 for k in ('root','policy','output','asset_cache'):setattr(a,k,getattr(a,k).absolute())
 if '/' in str(a.policy_python):a.policy_python=a.policy_python.absolute()
 run(a)
if __name__=="__main__":main()
