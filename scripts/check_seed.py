"""Does reset(seed=0) give the same cube position every time?"""
import gymnasium as gym
import numpy as np
import gym_hil  # noqa: F401

env = gym.make("gym_hil/PandaPickCubeBase-v0", random_block_position=True)

print("Test 1: only reset(seed=0)")
for i in range(3):
    obs, _ = env.reset(seed=0)
    print(f"  run {i}: cube = {obs['environment_state']}")

print("Test 2: np.random.seed(0) + reset(seed=0)")
for i in range(3):
    np.random.seed(0)
    obs, _ = env.reset(seed=0)
    print(f"  run {i}: cube = {obs['environment_state']}")

env.close()
