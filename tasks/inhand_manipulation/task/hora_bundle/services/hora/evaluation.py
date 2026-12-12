"""Operator metrics for completed, paired HORA evaluation episodes.

Keep paper-style unbounded rotation return separate from the public repository's
clipped return. Repository denominators exclude terminal steps, while their
numerators include them; expose that convention explicitly as supplemental data.
"""
import math


class EvaluationTracker:
    def __init__(self, rotation_metric_version='legacy_quaternion_v1'):
        self.rotation_metric_version=rotation_metric_version
        self.steps=0
        self.nonterminal=0
        self.rotation=self.clipped_rotation=self.linvel2=self.linvel_l2=self.torque=0.

    def update(self,sample):
        keys=('target_axis_speed','clipped_rotation_reward','raw_linear_velocity_squared',
              'raw_linear_velocity_norm','command_torque_l1')
        if not all(math.isfinite(sample[k]) for k in keys):
            raise ValueError('Nonfinite HORA evaluation telemetry')
        self.steps+=1
        self.nonterminal+=int(not sample['terminal'])
        self.rotation+=sample['target_axis_speed']
        self.clipped_rotation+=sample['clipped_rotation_reward']
        self.linvel2+=sample['raw_linear_velocity_squared']
        self.linvel_l2+=sample['raw_linear_velocity_norm']
        self.torque+=sample['command_torque_l1']

    def metrics(self):
        n=max(1,self.steps);alive=max(1,self.nonterminal)
        return dict(version='hora_fourway_v1',native_samples=self.steps,
                    rotation_metric_version=self.rotation_metric_version,
                    includes_reset_zero_action=True,nonterminal_samples=self.nonterminal,
                    rotr=self.rotation,rotr_clipped=self.clipped_rotation,
                    ttf=min(self.steps/400.,1.),duration_seconds=self.steps/20.,
                    objvel=100*self.linvel2/alive,torque=self.torque/alive,
                    source_ttf=self.nonterminal/400.,
                    objvel_per_sample=100*self.linvel2/n,torque_per_sample=self.torque/n,
                    objvel_l2_x100=100*self.linvel_l2/n,
                    sum_raw_linear_velocity_squared=self.linvel2,
                    sum_command_torque_l1=self.torque)
