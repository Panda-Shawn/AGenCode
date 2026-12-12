"""Fixed geometry task; explicit local completion rule alongside HORA metrics."""
TASK='Hora-Fixed-Cylinder-Rotation-v1'
CONTROL_HZ=20
STEP_LIMIT=399  # Official reset already performs one of the 400 control intervals.
CRITERION_VERSION='hora_negative_z_full_episode_band_v1'
OBSERVATION_VERSION='hora_full_state_incremental_v1'
TARGET=dict(axis=[0.,0.,-1.],axis_frame='world',min_speed_rad_s=.5,max_speed_rad_s=1.5,
            max_reverse_ratio=.1,required_policy_steps=STEP_LIMIT,native_horizon_steps=400,
            drop_height=.6,criterion_version=CRITERION_VERSION)


def task_names():return (TASK,)


def task_info(task):
    if task!=TASK:raise ValueError('Unknown HORA task')
    return dict(instruction='Rotate the fixed cylinder about negative WORLD Z; retain it for the full 20-second native episode with mean signed target-axis speed 0.5–1.5 rad/s and reverse angle <=10% of forward angle.',
                control_mode='incremental_joint_targets',observation_dimension=96,
                observation_version=OBSERVATION_VERSION,criterion_version=CRITERION_VERSION,spin_target=TARGET)


def task_timeouts(task):
    task_info(task);return dict(episode_seconds=3600,startup_seconds=300)


def layout(task,collection,layout_id):
    task_info(task)
    if type(collection) is not int or collection not in (0,1) or type(layout_id) is not int or not 0<=layout_id<1000000:
        raise ValueError('Invalid HORA seed partition')
    return dict(seed=(collection+1)*1000000+layout_id)
