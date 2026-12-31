"""Record a short demo video of the trained policy: a few successful picks and one failure.

The policy still sees only its usual 128 x 128 camera images. The video is rendered separately
from the front camera at a higher resolution, so it is watchable.

Example:
    python scripts/record_video.py \
        --checkpoint outputs/train/act_scripted_v1/checkpoints/030000/pretrained_model \
        --seeds 10001 10002 10003 --fail-seed 10005 --out docs/media/demo.mp4
"""
import argparse
import sys
from pathlib import Path

import gymnasium as gym
import imageio.v2 as imageio
import mujoco
import numpy as np
import torch
from lerobot.policies import make_pre_post_processors
from lerobot.policies.act.modeling_act import ACTPolicy
from PIL import Image, ImageDraw

sys.path.insert(0, "scripts")
import scripted_pick  # noqa: F401,E402  (registers PandaPickCubeScripted-v0: no keyboard, no viewer)
from eval_policy import to_policy_obs  # noqa: E402  (same observation format as in evaluation)

FPS = 10                       # the simulator runs at 10 steps per second, so the video plays in real time


def make_renderer(model, width, height):
    """Offscreen renderer at the requested size.

    gym_hil's model sets its offscreen framebuffer to 128 x 128 (enough for the policy's camera images).
    We enlarge it in memory before creating the video renderer; the XML file on disk is not changed.
    """
    model.vis.global_.offwidth = max(model.vis.global_.offwidth, width)
    model.vis.global_.offheight = max(model.vis.global_.offheight, height)
    return mujoco.Renderer(model, height=height, width=width)


def label(frame, text, ok):
    """Write a caption in the top-left corner: green for success, red for failure, white otherwise."""
    img = Image.fromarray(frame)
    draw = ImageDraw.Draw(img)
    colour = (60, 200, 90) if ok is True else (230, 70, 60) if ok is False else (255, 255, 255)
    draw.rectangle([0, 0, img.width, 30], fill=(0, 0, 0))
    draw.text((10, 8), text, fill=colour)
    return np.asarray(img)


def run_clip(env, policy, pre, post, renderer, seed, max_steps, low, high):
    """Run one episode, return (frames, success, steps)."""
    np.random.seed(seed)                      # seed-bug workaround: same cube position as in evaluation
    obs, _ = env.reset(seed=seed)
    policy.reset()
    sim, model = env.unwrapped._data, env.unwrapped._model
    frames, reward, t = [], 0.0, 0

    for t in range(1, max_steps + 1):
        renderer.update_scene(sim, camera="front")
        frames.append(renderer.render().copy())
        with torch.inference_mode():
            action = post(policy.select_action(pre(to_policy_obs(obs))))
        action = np.clip(action.squeeze(0).cpu().numpy().astype(np.float32), low, high)
        obs, reward, terminated, truncated, _ = env.step(action)
        if terminated or truncated:
            break

    renderer.update_scene(sim, camera="front")   # the final moment too (cube in the air, or not)
    frames.append(renderer.render().copy())
    return frames, reward > 0, t


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--seeds", type=int, nargs="+", required=True, help="seeds expected to succeed")
    p.add_argument("--fail-seed", type=int, required=True, help="a seed that failed in evaluation")
    p.add_argument("--n-action-steps", type=int, default=10)
    p.add_argument("--fail-seconds", type=float, default=8.0, help="how much of the failure to show")
    p.add_argument("--width", type=int, default=640)
    p.add_argument("--height", type=int, default=480)
    p.add_argument("--out", default="docs/media/demo.mp4")
    args = p.parse_args()

    policy = ACTPolicy.from_pretrained(args.checkpoint)
    policy.eval()
    policy.config.n_action_steps = args.n_action_steps
    pre, post = make_pre_post_processors(policy.config, pretrained_path=args.checkpoint)

    env = gym.make("gym_hil/PandaPickCubeScripted-v0", image_obs=True)
    low, high = env.action_space.low, env.action_space.high
    renderer = make_renderer(env.unwrapped._model, args.width, args.height)

    video = []
    plan = [(s, 300) for s in args.seeds] + [(args.fail_seed, int(args.fail_seconds * FPS))]
    for seed, max_steps in plan:
        frames, ok, steps = run_clip(env, policy, pre, post, renderer, seed, max_steps, low, high)
        if ok:
            text = f"seed {seed}: SUCCESS in {steps / FPS:.1f} s"
        elif max_steps < 300:
            text = f"seed {seed}: FAILURE (missed grasp; first {args.fail_seconds:.0f} s of 30 s shown)"
        else:
            text = f"seed {seed}: FAILURE"
        print(text)
        frames = [label(f, text, ok) for f in frames]
        video += frames + [frames[-1]] * FPS           # hold the last frame for 1 second

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(out, video, fps=FPS)
    print(f"saved {out}  ({len(video) / FPS:.1f} s, {len(video)} frames)")
    env.close()


if __name__ == "__main__":
    main()
