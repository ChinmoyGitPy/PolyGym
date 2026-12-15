"""Run many random-agent episodes through the Gymnasium env and report crashes, runaway episodes, memory growth
and throughput (steps per second).

    python scripts/sanity_check.py --episodes 1000 --workers 12
    python scripts/sanity_check.py --episodes 100 --opponents bot:normal
    python scripts/sanity_check.py --episodes 100 --backend python      # the pure-Python engine

Every episode gets its own seed (base seed + episode index), so any failure can be replayed exactly with
`--replay <episode index>`. A JSON report is written to --out.
"""
import argparse
import json
import multiprocessing as mp
import os
import sys
import time
import traceback

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

PRESETS = ["lakes", "dryland", "continents", "archipelago", "waterworld", "pangea"]


def episode_config(args, index):
    """Vary players, preset and map size across episodes, deterministically from the index."""
    rng = np.random.default_rng(args.seed + index)
    n_players = int(rng.choice([2, 2, 3, 4]))
    return dict(tribes="random" if args.special_tribes else "random_regular", n_players=n_players,
                map_preset=PRESETS[int(rng.integers(len(PRESETS)))], map_width=int(rng.choice([11, 14])),
                opponents=args.opponents, max_turns=args.max_turns, invalid_action="raise", backend=args.backend)


def run_episode(args, index):
    import polygym.envs  # noqa: F401
    from polygym.envs import PolytopiaEnv
    cfg = episode_config(args, index)
    env = PolytopiaEnv(**cfg)
    rng = np.random.default_rng(args.seed + 10_000_019 * (index + 1))
    t0 = time.perf_counter()
    obs, info = env.reset(seed=args.seed + index)
    steps = 0
    terminated = truncated = False
    while not (terminated or truncated):
        legal = np.flatnonzero(info["action_mask"])
        if legal.size == 0:
            raise RuntimeError("no legal action while the episode is running")
        obs, reward, terminated, truncated, info = env.step(int(legal[rng.integers(legal.size)]))
        steps += 1
        if steps > args.step_cap:
            raise RuntimeError(f"episode exceeded {args.step_cap} learner steps (possible infinite loop)")
    elapsed = time.perf_counter() - t0
    commands = len(env.engine._state.command_stack)          # every command, opponents and Nature included
    return dict(index=index, steps=steps, commands=commands, seconds=elapsed, terminated=bool(terminated),
                truncated=bool(truncated), turn=info["turn"], winner=info["winner"], players=cfg["n_players"],
                preset=cfg["map_preset"], width=cfg["map_width"], tribes=info["tribes"])


def worker(job):
    args, indices = job
    import psutil
    proc = psutil.Process()
    results, errors, rss = [], [], []
    for k, i in enumerate(indices):
        try:
            results.append(run_episode(args, i))
        except Exception:
            errors.append(dict(index=i, traceback=traceback.format_exc()[-3000:]))
        if k in (4, len(indices) - 1) or k % 25 == 0:
            rss.append((k, proc.memory_info().rss / 2 ** 20))
    return results, errors, rss


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--opponents", default="random")
    ap.add_argument("--backend", default="auto", choices=["auto", "cpp", "python"], help="engine backend")
    ap.add_argument("--max-turns", type=int, default=30)
    ap.add_argument("--step-cap", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--special-tribes", action="store_true", help="include Aquarion, Elyrion, Polaris, Cymanti")
    ap.add_argument("--replay", type=int, default=None, help="run one episode index in-process and re-raise")
    ap.add_argument("--out", default=os.path.join(ROOT, "sanity_report.json"))
    args = ap.parse_args()

    if args.replay is not None:
        print(run_episode(args, args.replay))
        return

    chunks = [list(range(w, args.episodes, args.workers)) for w in range(args.workers)]
    t0 = time.perf_counter()
    with mp.get_context("spawn").Pool(args.workers) as pool:
        outs = pool.map(worker, [(args, c) for c in chunks if c])
    wall = time.perf_counter() - t0

    results = [r for o in outs for r in o[0]]
    errors = [e for o in outs for e in o[1]]
    steps = sum(r["steps"] for r in results)
    commands = sum(r["commands"] for r in results)
    busy = sum(r["seconds"] for r in results)
    growth = [o[2][-1][1] - o[2][1][1] for o in outs if len(o[2]) >= 2]
    report = dict(
        episodes=args.episodes, completed=len(results), crashed=len(errors), opponents=args.opponents,
        backend=args.backend,
        max_turns=args.max_turns, workers=args.workers, wall_seconds=round(wall, 1),
        terminated=sum(r["terminated"] for r in results), truncated=sum(r["truncated"] for r in results),
        learner_steps=steps, engine_commands=commands,
        sps_per_core=round(steps / busy, 1) if busy else 0.0,
        commands_per_second_per_core=round(commands / busy, 1) if busy else 0.0,
        sps_total=round(steps / wall, 1), mean_episode_seconds=round(busy / max(1, len(results)), 3),
        max_episode_steps=max((r["steps"] for r in results), default=0),
        mean_episode_steps=round(steps / max(1, len(results)), 1),
        rss_growth_mb_per_worker_after_warmup=[round(g, 1) for g in growth],
        errors=errors[:20],
    )
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    for k, v in report.items():
        if k != "errors":
            print(f"{k:42s} {v}")
    for e in errors[:5]:
        print(f"--- episode {e['index']} ---\n{e['traceback']}")
    sys.exit(1 if errors else 0)


if __name__ == "__main__":
    main()
