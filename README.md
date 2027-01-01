# Imitation-learning pick-and-place (MuJoCo, LeRobot ACT)

A learning project: teach a simulated Franka Panda arm to pick up a cube by
imitating a scripted expert, then measure how well it works and why it fails.

## Pipeline

1. **Scripted expert** (`scripts/scripted_pick.py`): a state machine (approach, descend, close, lift) that succeeds on 20/20 seeds.
2. **Record demonstrations** (`scripts/record_scripted.py`): keeps only successful episodes and writes them as a LeRobot dataset.
3. **Train ACT** (LeRobot 0.7.0): an Action Chunking Transformer with a ResNet-18 vision backbone, 30k steps.
4. **Evaluate** (`scripts/eval_policy.py`): fixed seed protocol (train 0–49, validation 20000+, test 10000+).
5. **Analyze failures** and record demo videos (`scripts/record_video.py`).

## Results

- Test seeds: **47/50** successes with `n_action_steps=10` (chosen on validation seeds).
- Failure analysis at `n_action_steps=20`: all 11 failures were failed grasps.
- Full numbers and tables: [`docs/results.md`](docs/results.md). Evidence logs: `docs/logs/`.

## Setup

- Ubuntu 24.04, ROS 2 Jazzy, NVIDIA GPU
- Python environment in `.venv` with LeRobot 0.7.0 and gym_hil 0.1.14


## Datasets

The recorded demonstrations are attached to the [phase-a-datasets release](https://github.com/Abhinav2140/il-pick-and-place/releases/tag/phase-a-datasets):

- `scripted_demos_v1.zip`: 50 scripted episodes, used to train the final model
- `gym_hil_demos_v1.zip`, `gym_hil_demos_v2.zip`: teleoperated demonstrations from the early experiments

Unzip them into `data/` to reproduce the results.
