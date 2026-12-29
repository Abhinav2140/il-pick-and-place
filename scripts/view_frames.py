"""Save a few camera frames from a LeRobotDataset as PNG files, to check the images by eye."""
import sys

import imageio.v3 as iio
import numpy as np
from lerobot.datasets.lerobot_dataset import LeRobotDataset

root = sys.argv[1]
ds = LeRobotDataset("local/" + root.rstrip("/").split("/")[-1], root=root)
print(f"episodes: {ds.num_episodes}, frames: {ds.num_frames}")

for i in [0, 15, 30]:                                   # start, middle, near the end of episode 0
    item = ds[i]
    for cam in ["front", "wrist"]:
        img = item[f"observation.images.{cam}"]         # tensor (3, H, W), values 0..1
        img = (img.permute(1, 2, 0).numpy() * 255).astype(np.uint8)   # -> (H, W, 3), 0..255
        iio.imwrite(f"frame_{i:03d}_{cam}.png", img)
        print(f"saved frame_{i:03d}_{cam}.png  shape={img.shape}")
