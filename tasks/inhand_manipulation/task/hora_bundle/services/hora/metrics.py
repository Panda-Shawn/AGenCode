"""Pose-derived full-episode metric; never treats transient simulator velocity as spin."""
import math
from .rotation_math import pose_angular_velocity
from .tasks import STEP_LIMIT,CRITERION_VERSION,TARGET


class Tracker:
    def __init__(self,quaternion,dt=.05,target_axis=None):
        self.axis=None if target_axis is None else tuple(float(x) for x in target_axis)
        if self.axis is not None and (len(self.axis)!=3 or not all(math.isfinite(x) for x in self.axis) or abs(sum(x*x for x in self.axis)-1)>1e-6):
            raise ValueError('Unit target axis required')
        self.previous=list(quaternion);self.dt=dt;self.steps=0
        self.forward=self.reverse=self.off_axis=0.;self.fell=False;self.omega=[0.,0.,0.]
        self.band_steps=self.band_run=self.longest_band_run=0

    def update(self,q,fell=False):
        self.omega=pose_angular_velocity(self.previous,q,self.dt);self.previous=list(q);self.steps+=1
        speed=-self.omega[2] if self.axis is None else sum(a*w for a,w in zip(self.axis,self.omega));self.forward+=max(speed,0.)*self.dt;self.reverse+=max(-speed,0.)*self.dt
        in_band=.5<=speed<=1.5
        self.band_steps+=int(in_band);self.band_run=self.band_run+1 if in_band else 0
        self.longest_band_run=max(self.longest_band_run,self.band_run)
        self.off_axis+=(math.hypot(*self.omega[:2]) if self.axis is None else math.sqrt(max(0.,sum(w*w for w in self.omega)-speed*speed)))*self.dt;self.fell |= bool(fell)
        return self.metrics()

    def metrics(self):
        duration=self.steps*self.dt;net=self.forward-self.reverse;speed=net/duration if duration else 0.
        success=(self.steps>=STEP_LIMIT and not self.fell and .5-1e-5<=speed<=1.5+1e-5
                 and self.reverse<=.1*self.forward+1e-5)
        return dict(criterion=CRITERION_VERSION,settings=TARGET if self.axis is None else dict(TARGET,axis=list(self.axis)),task_complete=bool(success),
                    steps=self.steps,controlled_seconds=duration,mean_target_axis_speed_rad_s=speed,
                    forward_angle_rad=self.forward,reverse_angle_rad=self.reverse,net_target_axis_angle_rad=net,
                    speed_band_fraction=self.band_steps/max(1,self.steps),
                    longest_speed_band_seconds=self.longest_band_run*self.dt,
                    mean_abs_speed_rad_s=(self.forward+self.reverse)/duration if duration else 0.,
                    off_axis_angle_rad=self.off_axis,angular_velocity_world=self.omega,fell=self.fell)
