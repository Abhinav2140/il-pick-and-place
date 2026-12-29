"""Per-episode summary of a LeRobot dataset: length, how it ended, how much the operator moved."""
import sys

import numpy as np
import pandas as pd

root = sys.argv[1]                                       # dataset folder, given on the command line
df = pd.read_parquet(f"{root}/data/chunk-000/file-000.parquet")

print(f"columns: {list(df.columns)}")
print(f"total frames: {len(df)}\n")

for ep, frames in df.groupby("episode_index"):
    actions = np.stack(frames["action"].to_numpy())      # shape: (num_frames, 4)
    moving = np.any(np.abs(actions[:, :3]) > 1e-6, axis=1)   # did x/y/z differ from 0 at this step?
    done = np.asarray(frames["next.done"].to_list()).ravel().astype(bool)
    reward = np.asarray(frames["next.reward"].to_list()).ravel()
    state = np.stack(frames["observation.state"].to_numpy())   # (num_frames, 18)
    tcp = state[:, 15:18]                                       # columns 15,16,17 = gripper x, y, z
    travel = np.linalg.norm(tcp[-1] - tcp[0])
    print(f"  gripper start: {np.round(tcp[0], 3)}  end: {np.round(tcp[-1], 3)}  moved: {travel:.3f} m")

    print(f"episode {ep}:")
    print(f"  frames: {len(frames)}  ({len(frames) / 10:.1f} s at 10 FPS)")
    print(f"  steps with x/y/z movement: {moving.sum()} of {len(frames)}")
    print(f"  first movement at frame: {np.argmax(moving) if moving.any() else 'never'}")
    print(f"  gripper commands used: {sorted(set(np.round(actions[:, 3], 2)))}")
    print(f"  ended with done=True: {done[-1]},  total reward: {reward.sum():.1f}")
