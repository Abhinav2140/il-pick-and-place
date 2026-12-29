"""Register our environments, then run LeRobot's gym_manipulator in the same process."""
import runpy

import gym_hil_envs  # noqa: F401  (step 1: registers gym_hil/PandaPickCubeKeyboardRandom-v0)

# Step 2: run LeRobot's recorder exactly as `python -m lerobot.rl.gym_manipulator ...` would.
runpy.run_module("lerobot.rl.gym_manipulator", run_name="__main__", alter_sys=True)
