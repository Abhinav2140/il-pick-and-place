"""Drive gym_hil with the keyboard WITHOUT LeRobot. Prints intervention status and gripper position."""
import sys
import time

import gymnasium as gym
import numpy as np

sys.path.insert(0, "scripts")
import gym_hil_envs  # noqa: F401,E402  (registers PandaPickCubeKeyboardRandom-v0)

env = gym.make("gym_hil/PandaPickCubeKeyboardRandom-v0", image_obs=False, render_mode="human")
obs, info = env.reset()
still = np.zeros(env.action_space.shape, dtype=np.float32)   # we send "do nothing"; your keys should override it

prev = None
for t in range(300):
    obs, reward, terminated, truncated, info = env.step(still)
    tcp = tuple(float(v) for v in np.round(obs["agent_pos"][15:18], 3))
    grip = round(float(obs["agent_pos"][14]), 3)          # state number 14 = gripper opening
    state = (info.get("is_intervention"), tcp, grip)
    if state != prev:                                    # print only when something changed
        action = np.round(np.asarray(info.get("teleop_action")), 3)
        print(f"t={t:3d}  intervention={state[0]}  xyz={tcp}  grip={grip}  action={action}")        
        prev = state
    time.sleep(0.1)
    if terminated or truncated:
        print("episode ended:", "terminated" if terminated else "truncated")
        break

env.close()
