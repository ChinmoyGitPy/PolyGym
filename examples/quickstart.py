"""The smallest useful loop: one learner seat against the built-in bot, choosing random legal actions.

    pip install -e ".[rl]"
    python examples/quickstart.py
"""
import gymnasium as gym
import numpy as np

import polygym.envs  # noqa: F401  (registers PolyGym-v0)

env = gym.make("PolyGym-v0", tribes=("imperius", "bardur"), opponents="bot:easy", max_turns=20,
               render_mode="ansi")
obs, info = env.reset(seed=42)
print("map", obs["map"].shape, "global", obs["global"].shape, "actions", env.action_space.n)

rng = np.random.default_rng(0)
total, steps, done = 0.0, 0, False
while not done:
    legal = np.flatnonzero(info["action_mask"])          # only a few dozen of the ~94k ids are legal
    action = int(rng.choice(legal))
    if steps < 5:
        print("turn", info["turn"], "->", env.unwrapped.describe_action(action))
    obs, reward, terminated, truncated, info = env.step(action)
    total += reward
    steps += 1
    done = terminated or truncated

print(env.render())                                       # ASCII map from the learner's point of view
print(f"{steps} actions, return {total:.2f}, turn {info['turn']}, score {info['score']}, "
      f"winner {info['winner'] or 'none (cut off)'}")
