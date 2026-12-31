"""Evaluate a trained policy with the fixed protocol from docs/task.md.
Seeds: training 0-49, validation 20000+, test 10000+. Prints per-trial diagnostics."""
import argparse
import sys

import gymnasium as gym
import numpy as np
import torch
from lerobot.policies import make_pre_post_processors
from lerobot.policies.act.configuration_act import ACTConfig
from lerobot.policies.act.modeling_act import ACTPolicy

sys.path.insert(0, "scripts")
import scripted_pick  # noqa: F401,E402  (registers PandaPickCubeScripted-v0: no keyboard, no viewer)


def to_policy_obs(obs):
    """Simulator observation -> the same keys and formats as the training dataset."""
    def image(x):
        return torch.from_numpy(np.ascontiguousarray(x)).permute(2, 0, 1).float() / 255.0

    return {
        "observation.images.front": image(obs["pixels"]["front"]),
        "observation.images.wrist": image(obs["pixels"]["wrist"]),
        "observation.state": torch.from_numpy(np.asarray(obs["agent_pos"], dtype=np.float32)),
    }


def load_policy(checkpoint, n_action_steps, temporal_ensemble):
    """Settings that change how the policy is BUILT must be set before loading, not after."""
    cfg = ACTConfig.from_pretrained(checkpoint)
    if temporal_ensemble is not None:
        cfg.temporal_ensemble_coeff = temporal_ensemble
        cfg.n_action_steps = 1                     # rule from configuration_act.py line 139
    else:
        cfg.n_action_steps = n_action_steps
    policy = ACTPolicy.from_pretrained(checkpoint, config=cfg)
    policy.eval()
    return policy


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--first-seed", type=int, default=10000)
    parser.add_argument("--trials", type=int, default=20)
    parser.add_argument("--n-action-steps", type=int, default=10)
    parser.add_argument("--temporal-ensemble", type=float, default=None, help="e.g. 0.05; forces n_action_steps=1")
    args = parser.parse_args()

    policy = load_policy(args.checkpoint, args.n_action_steps, args.temporal_ensemble)
    print(f"n_action_steps={policy.config.n_action_steps}  "
          f"temporal_ensemble_coeff={policy.config.temporal_ensemble_coeff}  "
          f"ensembler_built={hasattr(policy, 'temporal_ensembler')}", flush=True)
    preprocessor, postprocessor = make_pre_post_processors(policy.config, pretrained_path=args.checkpoint)

    env = gym.make("gym_hil/PandaPickCubeScripted-v0", image_obs=True)
    low, high = env.action_space.low, env.action_space.high

    successes, success_steps, jitters = 0, [], []
    for seed in range(args.first_seed, args.first_seed + args.trials):
        np.random.seed(seed)
        obs, _ = env.reset(seed=seed)
        policy.reset()
        sim = env.unwrapped._data
        cube_start = sim.sensor("block_pos").data.copy()
        min_xy, max_lift, max_grip = np.inf, 0.0, 0.0
        prev_move, changes = None, []

        for t in range(1, 301):
            tcp = np.asarray(obs["agent_pos"][15:18])
            cube = sim.sensor("block_pos").data
            min_xy = min(min_xy, np.linalg.norm(tcp[:2] - cube[:2]))
            max_lift = max(max_lift, cube[2] - cube_start[2])
            max_grip = max(max_grip, float(obs["agent_pos"][14]))
            with torch.inference_mode():
                action = postprocessor(policy.select_action(preprocessor(to_policy_obs(obs))))
            action = np.clip(action.squeeze(0).cpu().numpy().astype(np.float32), low, high)
            if prev_move is not None:
                changes.append(np.linalg.norm(action[:3] - prev_move))      # step-to-step change of the x/y/z command
            prev_move = action[:3].copy()
            obs, reward, terminated, truncated, _ = env.step(action)
            if terminated or truncated:
                break

        ok = reward > 0
        jitter = float(np.mean(changes)) if changes else 0.0
        successes += ok
        jitters.append(jitter)
        if ok:
            success_steps.append(t)
        print(f"seed {seed}: {'SUCCESS' if ok else 'fail   '}  steps={t:3d}  "
              f"cube_start=({cube_start[0]:.3f}, {cube_start[1]:+.3f})  "
              f"closest_xy={min_xy * 1000:5.1f} mm  gripper_max={max_grip:5.1f}  "
              f"max_lift={max_lift * 100:4.1f} cm  jitter={jitter:.3f}", flush=True)

    print(f"\nsuccess rate: {successes}/{args.trials}")
    if success_steps:
        print(f"steps to success: mean {np.mean(success_steps):.1f}, min {min(success_steps)}, max {max(success_steps)}")
    print(f"jitter (mean step-to-step change of x/y/z command): {np.mean(jitters):.3f}")
    env.close()


if __name__ == "__main__":
    main()
