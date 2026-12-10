"""Several learning agents in one game with the PettingZoo AEC API (self-play, multi-agent RL libraries).

    pip install -e ".[rl]"
    python examples/multiagent_pettingzoo.py
    python examples/multiagent_pettingzoo.py --model runs/ppo_random/model.zip   # seat 1 = a trained model

Every "agent" seat is driven from here; seats given to "bot:<difficulty>" in `controllers` are played by the
engine between agent turns. The agent to act is always the player whose turn it is, and it acts once per
command until it ends its turn. A trained model only fits games with the map width and number of players it
was trained on (two players here).
"""
import argparse

import numpy as np

from polygym.envs import aec_env

ap = argparse.ArgumentParser()
ap.add_argument("--model", default=None, help="a MaskablePPO model.zip to play player_1")
ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args()

env = aec_env(tribes=("imperius", "bardur"), controllers=("agent", "agent"), max_turns=20)
# three seats with one built-in bot: aec_env(tribes=("imperius", "bardur", "oumaji"),
#                                           controllers=("agent", "agent", "bot:normal"))
env.reset(seed=args.seed)
rng = np.random.default_rng(args.seed)

model = None
if args.model:
    from sb3_contrib import MaskablePPO
    model = MaskablePPO.load(args.model, device="cpu")


def act(agent, obs):
    mask = obs["action_mask"].astype(bool)
    if model is not None and agent == "player_1":
        # the Gymnasium env's observation is obs["observation"]; MaskablePPO takes the mask separately
        action, _ = model.predict(obs["observation"], action_masks=mask, deterministic=True)
        return int(action)
    return int(rng.choice(np.flatnonzero(mask)))


returns = {a: 0.0 for a in env.possible_agents}
for agent in env.agent_iter():
    obs, reward, termination, truncation, info = env.last()
    returns[agent] += reward
    env.step(None if termination or truncation else act(agent, obs))

eng = env.unwrapped.engine if hasattr(env, "unwrapped") else env.engine
print("turn", eng.turn(), "winner", eng.winner() or "none (cut off)")
for a, r in returns.items():
    pid = int(a.split("_")[1])
    print(f"{a}: {eng.tribes[pid - 1]:9s} score {eng.score(pid):6d} return {r:+.2f}")
