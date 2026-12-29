"""Record scripted pick-cube demos as a LeRobotDataset (same format as the teleop recordings)."""
import argparse
import sys
from pathlib import Path

import gymnasium as gym
import numpy as np
from lerobot.datasets.lerobot_dataset import LeRobotDataset

sys.path.insert(0, "scripts")
from scripted_pick import PickController  # noqa: E402  (also registers PandaPickCubeScripted-v0)

FPS = 10
TASK = "pick up the cube"
IMAGE = {"dtype": "video", "shape": (3, 128, 128), "names": ["channels", "height", "width"]}

# Copied from the teleop dataset's meta/info.json, so both datasets have the SAME format.
FEATURES = {
    "observation.images.front": IMAGE,
    "observation.images.wrist": IMAGE,
    "observation.state": {"dtype": "float32", "shape": (18,), "names": None},
    "action": {"dtype": "float32", "shape": (4,), "names": ["delta_x", "delta_y", "delta_z", "gripper"]},
    "next.reward": {"dtype": "float32", "shape": (1,), "names": None},
    "next.done": {"dtype": "bool", "shape": (1,), "names": None},
    "complementary_info.discrete_penalty": {"dtype": "float32", "shape": (1,), "names": ["discrete_penalty"]},
}


def to_chw(img):
    """Simulator image (height, width, 3) -> (3, height, width), as declared in FEATURES."""
    return np.ascontiguousarray(np.asarray(img).transpose(2, 0, 1))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True, help="output folder, must not exist yet")
    parser.add_argument("--episodes", type=int, default=50, help="number of SUCCESSFUL episodes to save")
    parser.add_argument("--first-seed", type=int, default=0)
    args = parser.parse_args()

    env = gym.make("gym_hil/PandaPickCubeScripted-v0", image_obs=True)
    dataset = LeRobotDataset.create(
        "local/" + Path(args.root).name, FPS, features=FEATURES,
        root=args.root, use_videos=True, image_writer_threads=4,
    )

    saved, seed = 0, args.first_seed
    while saved < args.episodes:
        np.random.seed(seed)                      # seed-bug workaround: reproducible cube position
        obs, _ = env.reset(seed=seed)
        ctrl = PickController()
        success = False

        for t in range(300):
            tcp = np.asarray(obs["agent_pos"][15:18], dtype=np.float64)
            cube = env.unwrapped._data.sensor("block_pos").data.copy()   # privileged: only the demonstrator uses it
            action = ctrl.act(tcp, cube)
            next_obs, reward, terminated, truncated, _ = env.step(action)

            dataset.add_frame({
                "observation.images.front": to_chw(obs["pixels"]["front"]),
                "observation.images.wrist": to_chw(obs["pixels"]["wrist"]),
                "observation.state": np.asarray(obs["agent_pos"], dtype=np.float32),
                "action": action,
                "next.reward": np.array([reward], dtype=np.float32),
                "next.done": np.array([terminated or truncated], dtype=bool),
                "complementary_info.discrete_penalty": np.array([0.0], dtype=np.float32),
                "task": TASK,
            })
            obs = next_obs                        # the NEXT frame uses the observation after this step
            if terminated or truncated:
                success = reward > 0
                break

        if success:
            dataset.save_episode()
            saved += 1
            print(f"seed {seed}: saved episode {saved}/{args.episodes} ({t + 1} frames)")
        else:
            dataset.clear_episode_buffer()        # throw away failed attempts
            print(f"seed {seed}: FAILED, discarded")
        seed += 1

    dataset.finalize()                            # close the files properly
    env.close()


if __name__ == "__main__":
    main()
