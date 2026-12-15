"""Play many games on the Python and C++ engines side by side and report the first divergence of each.

    python scripts/cpp_parity.py --games 200 --steps 400 --workers 8

Every game draws a random config (tribes from all 16, 2..8 players, every preset and mode, bot or agent seats),
plays random legal actions mixed with the built-in bot's moves, and compares everything the engine API exposes plus
the full game state after every step (see tests/parity.py).
"""
import argparse
import os
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

PRESETS = ["lakes", "dryland", "continents", "archipelago", "waterworld", "pangea"]
MODES = ["domination", "perfection", "glory", "might"]
BOTS = ["bot:easy", "bot:normal", "bot:hard", "bot:crazy"]


def game_config(i, base_seed):
    from polygym.engine.api import EngineConfig
    rng = random.Random(base_seed * 100003 + i)
    n = rng.choice([2, 2, 2, 3, 4, 4, 6, 8])
    tribes = rng.choice(["random", "random_regular", "random"])
    width = rng.choice([11, 11, 12, 14, 16])
    ctrl = ["agent"] + [rng.choice(["agent", "agent"] + BOTS) for _ in range(n - 1)]
    rng.shuffle(ctrl)
    if "agent" not in ctrl:
        ctrl[0] = "agent"
    cfg = EngineConfig(tribes=tribes, n_players=n, map_width=width, map_preset=rng.choice(PRESETS),
                       game_mode=rng.choice(MODES), controllers=ctrl, max_turns=rng.choice([0, 30, 60]),
                       obs_format=rng.choice(["onehot", "compact"]))
    return cfg, rng.randrange(1 << 30), rng.randrange(1 << 30), rng.choice([0.0, 0.3, 0.7])


def run_one(args):
    i, base_seed, steps, check_every = args
    from tests.parity import play_both
    cfg, seed, pseed, bot_share = game_config(i, base_seed)
    t = time.perf_counter()
    try:
        n, diff = play_both(cfg, seed, steps, policy_seed=pseed, check_every=check_every, bot_share=bot_share)
    except Exception as e:      # a crash on either side is a divergence too
        import traceback
        n, diff = -1, "exception: " + "".join(traceback.format_exception_only(type(e), e)).strip()
    return i, cfg, seed, pseed, bot_share, n, diff, time.perf_counter() - t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=50)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--check-every", type=int, default=1)
    ap.add_argument("--start", type=int, default=0)
    args = ap.parse_args()
    jobs = [(i, args.seed, args.steps, args.check_every) for i in range(args.start, args.start + args.games)]
    bad = 0
    total_steps = 0
    t0 = time.perf_counter()
    with ProcessPoolExecutor(args.workers) as ex:
        for i, cfg, seed, pseed, share, n, diff, dt in ex.map(run_one, jobs):
            total_steps += max(0, n)
            if diff:
                bad += 1
                print(f"[{i}] DIVERGED seed={seed} policy_seed={pseed} bot_share={share} {cfg}\n    {diff}", flush=True)
    print(f"{args.games} games, {total_steps} steps compared, {bad} diverged, {time.perf_counter() - t0:.0f}s")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
