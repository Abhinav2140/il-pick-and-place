"""Scripted demonstrator for gym_hil pick-cube. Uses the TRUE cube position (privileged sim info)."""
import sys

import gymnasium as gym
import numpy as np
from gymnasium.envs.registration import register

sys.path.insert(0, "scripts")
import gym_hil_envs  # noqa: F401,E402  (our setup: key patch + registrations)

# Same factory as the keyboard env, but no human input and no viewer: the script drives.
register(
    id="gym_hil/PandaPickCubeScripted-v0",
    entry_point="gym_hil.wrappers.factory:make_env",
    max_episode_steps=300,
    kwargs={
        "env_id": "gym_hil/PandaPickCubeBase-v0",
        "use_viewer": False,
        "use_inputs_control": False,
        "random_block_position": True,
    },
)

OPEN, STAY, CLOSE = 0.0, 1.0, 2.0   # gripper commands; 2 = close was MEASURED (grip 0 -> 255)
GAIN = 100.0                        # 1 action unit moved the gripper about 1 cm per step in teleop
HOVER = 0.08                        # approach height above the cube (m)
LIFT_Z = 0.20                       # lift target height (m); success needs > 10 cm above start


class PickController:
    """State machine: approach -> descend -> close -> lift."""

    def __init__(self):
        self.phase = "approach"
        self.wait = 0

    def act(self, tcp, cube):
        if self.phase == "approach":
            target, grip = cube + np.array([0.0, 0.0, HOVER]), OPEN
            if np.linalg.norm(tcp[:2] - target[:2]) < 0.005 and abs(tcp[2] - target[2]) < 0.01:
                self.phase = "descend"
        elif self.phase == "descend":
            target, grip = cube.copy(), OPEN
            if abs(tcp[2] - cube[2]) < 0.005:
                self.phase = "close"
        elif self.phase == "close":
            target, grip = tcp.copy(), CLOSE          # stand still while the fingers close
            self.wait += 1
            if self.wait >= 10:                       # 10 steps = 1 s at 10 FPS
                self.phase = "lift"
        else:  # lift
            target, grip = np.array([tcp[0], tcp[1], LIFT_Z]), CLOSE

        move = np.clip(GAIN * (target - tcp), -1.0, 1.0)
        return np.array([*move, grip], dtype=np.float32)


def run_episode(env, seed):
    np.random.seed(seed)                              # workaround for the gym_hil seed bug
    obs, _ = env.reset(seed=seed)
    ctrl = PickController()
    for t in range(1, 301):
        tcp = np.asarray(obs["agent_pos"][15:18], dtype=np.float64)
        cube = env.unwrapped._data.sensor("block_pos").data.copy()
        obs, reward, terminated, truncated, info = env.step(ctrl.act(tcp, cube))
        if terminated or truncated:
            return reward > 0, t, ctrl.phase
    return False, 300, ctrl.phase


if __name__ == "__main__":
    env = gym.make("gym_hil/PandaPickCubeScripted-v0")
    print("action space:", env.action_space)          # must be 4 numbers: dx, dy, dz, gripper
    successes = 0
    for seed in range(20):
        ok, steps, phase = run_episode(env, seed)
        successes += ok
        print(f"seed {seed:2d}: {'SUCCESS' if ok else 'fail   '}  steps={steps:3d}  last phase={phase}")
    print(f"\nsuccess rate: {successes}/20")
    env.close()
