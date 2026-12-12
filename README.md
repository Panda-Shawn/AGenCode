<div align="center">

# AGenCode: Agents Synthesize Generalizable Low-Level Code Policies for Dexterous Manipulation and Humanoid Control

<b>A</b>gents write <b>Gen</b>eralizable <b>Code</b>: coding agents develop closed-loop robot policies as executable programs

<br>

[![Project WebPage](https://img.shields.io/badge/Project-webpage-%231261F9)](https://agencodeweb.github.io/) [![Paper](https://img.shields.io/badge/Paper-PDF-%23fc4d5d)](https://agencodeweb.github.io/assets/AGenCode.pdf?v=20261216a) [![arXiv](https://img.shields.io/badge/arXiv-2612.20951-b31b1b.svg)](https://arxiv.org/abs/2612.20951) [![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

<br>

[Zixuan&nbsp;Liu](https://panda-shawn.github.io/)<sup>1</sup>, Mingkai&nbsp;Jia<sup>2</sup>, Ziyue&nbsp;Zhu<sup>2</sup>, Lizhi&nbsp;Bi<sup>2</sup>, Rui&nbsp;Wang<sup>2</sup>, Jinlin&nbsp;Wang<sup>2</sup>, [Qixin&nbsp;Zeng](https://jackieqixin.github.io/)<sup>1</sup>, [Lin&nbsp;Shao](https://linsats.github.io/)<sup>1,2</sup>

<sup>1</sup>National University of Singapore &nbsp; <sup>2</sup>RoboScience

</div>

<br>

<p align="center">
  <img src="assets/teaser.png" alt="Code policies synthesized by AGenCode for dexterous grasping, bimanual lifting, in-hand manipulation, and humanoid control, each with a source excerpt and its held-out success rate" width="100%">
</p>

## 💡 Overview

AGenCode delegates policy design and development to coding agents. We give the agents a task package
(observation and action interfaces, simulator, metric, assets and training instances) and a short
[prompt](prompts/prompt_template.md). The agents choose how to develop: they write candidate policy scripts,
run them in parallel simulation, analyze failures, build their own tools, search online and revise the code.
They stop when the validation metric plateaus or the budget runs out ([stopping rule](prompts/stopping_criteria.md)).
We then freeze the selected program and evaluate it on held-out test instances, with no language-model
queries and no code changes at test time. The final policy is a closed-loop program that maps robot
observations to actions, with no neural network.

## ✨ Highlights

- 🧠 **Agents design the development process.** We specify no policy architecture, optimizer, agent roles or
  schedule, and provide no solution or pretrained policy.
- 🦾 **Four tasks, three embodiments.** Dexterous grasping (XHand), in-hand manipulation (Allegro), and humanoid
  control: LAFAN1 motion tracking and box carrying (Unitree G1).
- 📈 **Generalization to unseen instances.** Held-out success rates of **98.95%** for grasping (18,200 instances),
  **94.4%** for in-hand manipulation (4,096), and **100% / 71%** for humanoid control (LAFAN1 motion tracking /
  box carrying).
- ⚖️ **Competitive with neural policies on manipulation.** Under matched observation and action interfaces,
  the code policies match or exceed PPO and HORA baselines trained on the same instances.
- 🤖 **Real-world transfer.** The frozen [real-world grasping policy](tasks/dexterous_grasping_real_world), developed in simulation on 10,000 objects, grasps 48 of 50 real objects within three attempts on an xArm7 with an XHand.

## 📦 What's in this repository

For each task, this repository contains the task code given to the agents and the final frozen code policy
evaluated in the paper. Development records, intermediate policies and logs are not included.

```
prompts/                   prompt template and stopping rule
develop/                   launcher for agent development and API key template
tasks/<task>/task/         task package: README, simulator, evaluator and assets
tasks/<task>/policy/       final frozen code policy
tasks/<task>/develop.json  launch settings: instance type, final artifact, held-out content
data_prep/trograsp/        TROGrasp++ scene preparation for the grasping tasks
```

| Task | Robot | Simulator | Final code policy | Held-out SR |
|---|---|---|---|---|
| [Dexterous grasping](tasks/dexterous_grasping) | XHand | Isaac Sim 5.1 / Isaac Lab | [`policy.py`](tasks/dexterous_grasping/policy/policy.py) | 98.95% |
| [In-hand manipulation](tasks/inhand_manipulation) | Allegro | Isaac Gym preview 4 | [`zprimg.py`](tasks/inhand_manipulation/policy/ctrl/zprimg.py) + [`params.json`](tasks/inhand_manipulation/policy/params.json) | 94.4% |
| [Humanoid control: LAFAN1 motion tracking & box carrying](tasks/humanoid_control) | Unitree G1 | MuJoCo-Warp (mjlab) | [`mpc.py`](tasks/humanoid_control/policy/mpc.py) + [`params.yaml`](tasks/humanoid_control/policy/params.yaml) | 100% / 71% |
| [Dexterous grasping (real world)](tasks/dexterous_grasping_real_world) | xArm7 + XHand | Isaac Sim 5.1 / Isaac Lab | [`policy.py`](tasks/dexterous_grasping_real_world/policy/policy.py) | real robot: 48/50 objects |

Each task README explains how to
set up the simulator and run the evaluator.

> [!NOTE]
> The humanoid code policy is a sampling MPC that reads the full simulator state and uses MuJoCo-Warp for online
> prediction. It is an offline controller, not interface-matched with the neural baseline, and is not used as
> evidence for the comparison with neural policies.

## 🚀 Run agent development

Agents are [Claude Code](https://docs.claude.com/en/docs/claude-code) instances running **Claude Opus 5.5**
(`claude-opus-5-5`, high effort). [`develop/launch.py`](develop/launch.py) runs the development protocol for a task.
It does the following:

1. Copies the task package without its held-out content and mounts it read-only at `/task`.
2. Mounts the training data at `/development`.
3. Starts headless Claude Code in a [bubblewrap](https://github.com/containers/bubblewrap) sandbox, with
   `/work` as the writable workspace and network access enabled.
4. Sends the [prompt](prompts/prompt_template.md) with the [stopping rule](prompts/stopping_criteria.md)
   and the remaining budget.
5. Starts a new session after a time limit, context overflow or transient API error, until the agents
   finish or the budget is spent.
6. Copies the final `/work/policy.py` to `<run>/frozen/`.

**1. Configure the API key.** Copy the template and fill in `api_key`. `develop/api.json` is git-ignored.

```bash
cp develop/api.example.json develop/api.json
```

```json
{ "api_key": "sk-ant-...", "base_url": "", "model": "claude-opus-5-5", "effort": "high" }
```

**2. Launch.** This requires `bwrap` and the native Claude Code build (`claude` on `PATH`). Pass each simulator
environment with `--bind` and `--env`.

```bash
python develop/launch.py --task tasks/dexterous_grasping --run runs/grasp_01 \
  --train-root /data/tro_train_root --num-agents 3 --budget-usd 100 --session-hours 6 --gpus 0,1,2,3 \
  --bind /opt/isaac-sim-env --env SIM_PYTHON=/opt/isaac-sim-env/bin/python \
  --env POLICY_PYTHON=/opt/policy-env/bin/python
```

| Task | Extra launch arguments |
|---|---|
| Dexterous grasping, dexterous grasping (real world) | `--train-root <training scene root>`, `--bind`/`--env` for `SIM_PYTHON`, `POLICY_PYTHON` and `ISAACSIM_EXTRA_EXTENSIONS` (Isaac Sim URDF importer extension) |
| In-hand manipulation | `--bind <isaac-gym env> --env IH_PY=<isaac-gym env>/bin/python` |
| Humanoid control | `--bind <uv env> --env PY=<uv env>/bin/python`, after fetching LAFAN1 into `task/data/` |

Held-out content listed in `tasks/<task>/develop.json` (`hidden`) is never visible to the agents. Session
logs are written to `<run>/sessions/`, and the frozen policy and its hashes to `<run>/frozen/`. Evaluate the
frozen policy on the test split with the commands in each task README. `--resume` continues an
interrupted run.

## 🗂️ Data

Some datasets are not redistributed here.

- **Dexterous grasping and dexterous grasping (real world)** use object assets and scenes from
  TROGrasp++. Download them from
  [TROGraspV2](https://github.com/Barrybarry-Smith/TROGraspV2#download-dataset-and-checkpoint). The evaluator reads a
  prepared scene root (`--root`); [`data_prep/trograsp/`](data_prep/trograsp) describes its layout and contains the
  scripts we used to build it. The robot URDFs and meshes are included in each task's `task/robot/`, and the robot-dependent
  scene-root files in `task/scene_root/`.
- **LAFAN1 motion tracking** uses LAFAN1 motions retargeted to the G1 (CC BY-NC-ND 4.0). Download and convert
  them with [`fetch_lafan1.sh`](tasks/humanoid_control/task/scripts/fetch_lafan1.sh).
- **Box carrying** uses OmniRetarget clips, which you convert with
  [`convert_omniretarget.py`](tasks/humanoid_control/task/eval/box/convert_omniretarget.py), plus the scripted box clips
  included in `tasks/humanoid_control/task/data/box_s/`.

## 🔥 News

- **[2026-12]** 📄 The paper is on [arXiv](https://arxiv.org/abs/2612.20951).
- **[2026-12]** 🌐 The [project page](https://agencodeweb.github.io/) and [paper](https://agencodeweb.github.io/assets/AGenCode.pdf?v=20261216a) are live.
- **[2026-12]** 📦 Released the prompts, task packages and final code policies for all tasks.

## 📖 Citation

```bibtex
@misc{liu2026agencodeagentssynthesizegeneralizable,
      title={AGenCode: Agents Synthesize Generalizable Low-Level Code Policies for Dexterous Manipulation and Humanoid Control}, 
      author={Zixuan Liu and Mingkai Jia and Ziyue Zhu and Lizhi Bi and Rui Wang and Jinlin Wang and Qixin Zeng and Lin Shao},
      year={2026},
      eprint={2612.20951},
      archivePrefix={arXiv},
      primaryClass={cs.RO},
      url={https://arxiv.org/abs/2612.20951}, 
}
```

## 📄 License

AGenCode is released under the [MIT License](LICENSE). Third-party components keep their original
licenses: HORA (`tasks/inhand_manipulation/task/hora_bundle/runtime/hora/repo`, MIT), and mjlab and SuperMimic
(`tasks/humanoid_control/task/deps`, Apache-2.0). See the license files in each directory.
