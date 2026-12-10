"""Train a MaskablePPO agent against a fixed opponent, then evaluate it.

    pip install -e ".[train]"
    python examples/train_maskable_ppo.py --opponent random --timesteps 200000
    python examples/train_maskable_ppo.py --opponent bot:easy --timesteps 1000000 --init runs/ppo_random/model.zip

Opponents: "random", "passive", "bot", "bot:easy|normal|hard|crazy" (the game's AI), or "sb3:<model.zip>" (another
trained agent). Everything is saved under --out: periodic checkpoints, the final model.zip, and an HTML replay
of one evaluation game that opens in any browser.

The action space is large (94,142 ids on an 11x11 map) but almost all of it is masked off at any moment, which
is what MaskablePPO is for. Models are tied to the map width, number of players and observation format they
were trained with.
"""
import argparse
import os

import gymnasium as gym
from sb3_contrib import MaskablePPO
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

import polygym.envs  # noqa: F401  (registers PolyGym-v0)
from polygym.arena import evaluate, play_game


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--opponent", default="random")
    ap.add_argument("--tribes", nargs=2, default=["imperius", "bardur"], help="learner tribe, opponent tribe")
    ap.add_argument("--width", type=int, default=11)
    ap.add_argument("--preset", default="lakes")
    ap.add_argument("--max-turns", type=int, default=30, help="episode cut-off (turns)")
    ap.add_argument("--reward", default="score", choices=["score", "win"])
    ap.add_argument("--timesteps", type=int, default=200_000)
    ap.add_argument("--n-envs", type=int, default=4, help="parallel environments (processes)")
    ap.add_argument("--n-steps", type=int, default=512, help="rollout length per env")
    ap.add_argument("--init", default=None, help="continue from a saved model.zip")
    ap.add_argument("--eval-games", type=int, default=20)
    ap.add_argument("--out", default=None, help="output directory (default runs/ppo_<opponent>)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    out = args.out or os.path.join("runs", "ppo_" + args.opponent.replace(":", "_").replace("/", "_").replace("\\", "_"))
    os.makedirs(out, exist_ok=True)

    env_kwargs = dict(tribes=tuple(args.tribes), map_width=args.width, map_preset=args.preset,
                      opponents=args.opponent, max_turns=args.max_turns, reward_mode=args.reward,
                      render_mode=None)        # make_vec_env would otherwise ask for "rgb_array"
    vec_cls = SubprocVecEnv if args.n_envs > 1 else DummyVecEnv
    venv = make_vec_env("PolyGym-v0", n_envs=args.n_envs, seed=args.seed, env_kwargs=env_kwargs, vec_env_cls=vec_cls)

    if args.init:
        model = MaskablePPO.load(args.init, env=venv, device="cpu")
    else:
        model = MaskablePPO("MultiInputPolicy", venv, n_steps=args.n_steps, batch_size=256, n_epochs=4,
                            learning_rate=3e-4, gamma=0.995, ent_coef=0.01, seed=args.seed, device="cpu", verbose=1,
                            policy_kwargs=dict(net_arch=[256, 256]))
    checkpoints = CheckpointCallback(save_freq=max(50_000 // args.n_envs, 1), save_path=os.path.join(out, "checkpoints"),
                                     name_prefix="ppo")
    model.learn(total_timesteps=args.timesteps, callback=checkpoints, reset_num_timesteps=args.init is None)
    path = os.path.join(out, "model.zip")
    model.save(path)
    venv.close()
    print(f"saved {path}")

    # Evaluate the saved model with the same settings, the agent alternating seats (and so tribes).
    game = dict(tribes=tuple(args.tribes), map_width=args.width, map_preset=args.preset, max_turns=args.max_turns)
    res = evaluate("sb3:" + path, args.opponent, n_games=args.eval_games, seed=10_000, verbose=True, **game)
    print(f"\nvs {args.opponent}: won {res['wins']}/{res['games']}, won or led at the cut-off "
          f"{res['leads']}/{res['games']}, lost {res['losses']}; mean score {res['mean_score']:.0f} vs "
          f"{res['mean_best_opponent_score']:.0f}")
    replay = os.path.join(out, "eval_game.html")
    play_game(["sb3:" + path, args.opponent], seed=10_000, replay=replay, **game)
    print(f"replay of an evaluation game: {replay}")


if __name__ == "__main__":
    main()
