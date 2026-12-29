"""Smoke test: inspect what gym_hil's Panda environment observes and accepts."""
import gymnasium as gym
import gym_hil  # noqa: F401  (registers the gym_hil/... environments)


def print_structure(obj, indent=0):
    """Print keys, types and shapes of a (possibly nested) observation."""
    pad = "  " * indent
    if isinstance(obj, dict):
        for key, value in obj.items():
            print(f"{pad}{key}:")
            print_structure(value, indent + 1)
    else:
        print(f"{pad}  type={type(obj).__name__}, shape={getattr(obj, 'shape', obj)}")


def main():
    env = gym.make("gym_hil/PandaPickCubeBase-v0", image_obs=True)
    obs, info = env.reset(seed=0)

    print("=== observation ===")
    print_structure(obs)

    print("=== action_space ===")
    print(env.action_space)
    print("=== observation_space ===")
    print(env.observation_space)

    for _ in range(20):
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)

    print("=== after 20 random steps ===")
    print(f"reward={reward}, terminated={terminated}, truncated={truncated}")

    env.close()


if __name__ == "__main__":
    main()