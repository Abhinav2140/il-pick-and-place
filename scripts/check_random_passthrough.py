"""Does random_block_position=True survive the factory (make_env) and reach the base env?"""
import gymnasium as gym
from gymnasium.envs.registration import register
import gym_hil  # noqa: F401

# 1. Register our own environment name, built by the same factory as the Keyboard version
register(
    id="gym_hil/PandaPickCubeRandomTest-v0",
    entry_point="gym_hil.wrappers.factory:make_env",
    max_episode_steps=100,
    kwargs={
        "env_id": "gym_hil/PandaPickCubeBase-v0",
        "random_block_position": True,   # our extra option, goes into **kwargs
        "image_obs": True,               # cameras on, like the LeRobot recorder
    },
)

# 2. Create it (no viewer, no keyboard, so nothing waits for input)
env = gym.make("gym_hil/PandaPickCubeRandomTest-v0")

# 3. Reset 3 times and read the TRUE cube position from the simulator
for i in range(3):
    obs, _ = env.reset()
    cube = env.unwrapped._data.sensor("block_pos").data
    print(f"reset {i}: cube = {cube}, obs keys = {list(obs.keys())}")

env.close()
