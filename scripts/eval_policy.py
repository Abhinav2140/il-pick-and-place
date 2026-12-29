"""Evaluate a trained policy with the fixed protocol from docs/task.md:
seeds 10000-10019 (never used in training), same success check, same 300-step limit.
Also prints diagnostics per trial, for failure analysis."""
import argparse
import sys

import gymnasium as gym
import numpy as np
import torch
from lerobot.policies import make_pre_post_processors
from lerobot.policies.act.modeling_act import ACTPolicy

sys.path.insert(0, "scripts")
import scripted_pick  # noqa: F401,E402  (registers PandaPickCubeScripted-v0: no keyboard, no viewer)


def to_policy_obs(obs):
    """Simulator observation -> the same keys and formats as the training dataset."""
    def image(x):                                     # (H, W, 3) uint8 0..255 -> (3, H, W) float 0..1
        return torch.from_numpy(np.ascontiguousarray(x)).permute(2, 0, 1).float() / 255.0

    return {
        "observation.images.front": image(obs["pixels"]["front"]),
        "observation.images.wrist": image(obs["pixels"]["wrist"]),
        "observation.state": torch.from_numpy(np.asarray(obs["agent_pos"], dtype=np.float32)),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True, help=".../checkpoints/030000/pretrained_model")
    parser.add_argument("--first-seed", type=int, default=10000)
    parser.add_argument("--trials", type=int, default=20)
    parser.add_argument("--n-action-steps", type=int, default=20)
    args = parser.parse_args()

    policy = ACTPolicy.from_pretrained(args.checkpoint)
    policy.eval()
    policy.config.n_action_steps = args.n_action_steps
    preprocessor, postprocessor = make_pre_post_processors(policy.config, pretrained_path=args.checkpoint)

    env = gym.make("gym_hil/PandaPickCubeScripted-v0", image_obs=True)
    low, high = env.action_space.low, env.action_space.high

    successes, success_steps = 0, []
    for seed in range(args.first_seed, args.first_seed + args.trials):
        np.random.seed(seed)                          # seed-bug workaround: same cube position every run
        obs, _ = env.reset(seed=seed)
        policy.reset()                                # forget the previous episode's action chunk
        sim = env.unwrapped._data                     # true simulator state, used only for MEASURING
        cube_start = sim.sensor("block_pos").data.copy()
        min_xy, max_lift, max_grip = np.inf, 0.0, 0.0

        for t in range(1, 301):
            tcp = np.asarray(obs["agent_pos"][15:18])
            cube = sim.sensor("block_pos").data
            min_xy = min(min_xy, np.linalg.norm(tcp[:2] - cube[:2]))       # closest approach above the cube
            max_lift = max(max_lift, cube[2] - cube_start[2])              # highest the cube ever got
            max_grip = max(max_grip, float(obs["agent_pos"][14]))         # 0 = open, 255 = closed
            with torch.inference_mode():
                action = postprocessor(policy.select_action(preprocessor(to_policy_obs(obs))))
            action = np.clip(action.squeeze(0).cpu().numpy().astype(np.float32), low, high)
            obs, reward, terminated, truncated, _ = env.step(action)
            if terminated or truncated:
                break

        ok = reward > 0
        successes += ok
        if ok:
            success_steps.append(t)
        print(f"seed {seed}: {'SUCCESS' if ok else 'fail   '}  steps={t:3d}  "
              f"cube_start=({cube_start[0]:.3f}, {cube_start[1]:+.3f})  "
              f"closest_xy={min_xy * 1000:5.1f} mm  gripper_max={max_grip:5.1f}  "
              f"max_lift={max_lift * 100:4.1f} cm", flush=True)

    print(f"\nsuccess rate: {successes}/{args.trials}")
    if success_steps:
        print(f"steps to success: mean {np.mean(success_steps):.1f}, min {min(success_steps)}, max {max(success_steps)}")
    env.close()


if __name__ == "__main__":
    main()