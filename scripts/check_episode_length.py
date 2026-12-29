"""Measure after how many steps an episode ends, for two ways of setting the time limit."""
import gymnasium as gym
import numpy as np
from gymnasium.envs.registration import register
import gym_hil  # noqa: F401

BASE = "gym_hil/PandaPickCubeBase-v0"

# Variant A: only the outer limit raised to 300
register(id="gym_hil/LenTestA-v0", entry_point="gym_hil.wrappers.factory:make_env",
         max_episode_steps=300, kwargs={"env_id": BASE})

# Variant B: outer limit 300 AND ask the factory to pass max_episode_steps=300 to the inner env
register(id="gym_hil/LenTestB-v0", entry_point="gym_hil.wrappers.factory:make_env",
         max_episode_steps=300, kwargs={"env_id": BASE, "max_episode_steps": 300})


def steps_until_end(env_id, limit=400):
    env = gym.make(env_id)
    env.reset()
    still = np.zeros(env.action_space.shape, dtype=np.float32)   # "do nothing" action
    for t in range(1, limit + 1):
        _, _, terminated, truncated, _ = env.step(still)
        if terminated or truncated:
            env.close()
            return f"ended at step {t} (terminated={terminated}, truncated={truncated})"
    env.close()
    return f"still running after {limit} steps"


for env_id in ["gym_hil/LenTestA-v0", "gym_hil/LenTestB-v0"]:
    try:
        print(env_id, "->", steps_until_end(env_id))
    except Exception as e:
        print(env_id, "-> ERROR:", type(e).__name__, e)
