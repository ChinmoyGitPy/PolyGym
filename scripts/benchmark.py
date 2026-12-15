"""Engine throughput, Python vs C++ backend.

    python scripts/benchmark.py                 # both backends
    python scripts/benchmark.py --backend cpp   # one backend, longer runs

Measures, on one CPU core: resets per second, random agent-vs-agent play (mask + step) with and without
observations, and whole bot-vs-bot games (the built-in AI on every seat).
"""
import argparse
import os
import random
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from polygym.engine.api import EngineConfig, cpp_available, make_engine  # noqa: E402


def bench_reset(backend, seconds):
    e = make_engine(EngineConfig(tribes=("imperius", "bardur"), map_width=11), backend)
    n, t0 = 0, time.perf_counter()
    while time.perf_counter() - t0 < seconds:
        e.reset(n)
        n += 1
    return n / (time.perf_counter() - t0)


def bench_random(backend, seconds, observe):
    cfg = EngineConfig(tribes=("imperius", "bardur"), map_width=11, max_turns=30)
    e = make_engine(cfg, backend)
    rng = random.Random(0)
    steps, games, t0 = 0, 0, time.perf_counter()
    e.reset(0)
    while time.perf_counter() - t0 < seconds:
        if e.is_terminal() or e.is_truncated():
            games += 1
            e.reset(games)
        legal = e.get_legal_actions()
        e.step(int(legal[rng.randrange(len(legal))]))
        if observe:
            e.observe(e.current_player())
        steps += 1
    return steps / (time.perf_counter() - t0)


def bench_bots(backend, seconds, n_players=2, max_turns=30):
    cfg = EngineConfig(tribes="random_regular", n_players=n_players, map_width=14,
                       controllers=["agent"] + ["bot:normal"] * (n_players - 1), max_turns=max_turns)
    e = make_engine(cfg, backend)
    games, turns, t0 = 0, 0, time.perf_counter()
    while time.perf_counter() - t0 < seconds:
        e.reset(games)
        while not e.is_terminal() and not e.is_truncated():
            e.step_bot()
        turns += e.turn()
        games += 1
    dt = time.perf_counter() - t0
    return games / dt, turns / dt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["python", "cpp", "both"], default="both")
    ap.add_argument("--seconds", type=float, default=5.0)
    args = ap.parse_args()
    backends = ["python", "cpp"] if args.backend == "both" else [args.backend]
    if "cpp" in backends and not cpp_available():
        sys.exit("the C++ engine is not built (python setup.py build_ext --inplace)")
    rows = {}
    for b in backends:
        s = args.seconds
        rows[b] = dict(reset=bench_reset(b, s), random=bench_random(b, s, False), random_obs=bench_random(b, s, True))
        g, t = bench_bots(b, s * 2)
        rows[b]["bot_games"], rows[b]["bot_turns"] = g, t
        g4, t4 = bench_bots(b, s * 2, n_players=4)
        rows[b]["bot4_games"], rows[b]["bot4_turns"] = g4, t4
    labels = [("reset", "resets / s (11x11, 2 players)"), ("random", "random play steps / s (mask + step)"),
              ("random_obs", "random play steps / s (+ onehot observe)"),
              ("bot_games", "bot-vs-bot games / s (2 players, 14x14, 30 turns)"),
              ("bot_turns", "bot-vs-bot game turns / s (2 players)"),
              ("bot4_games", "bot games / s (4 players, 14x14, 30 turns)"), ("bot4_turns", "bot game turns / s (4 players)")]
    head = f"{'':52}" + "".join(f"{b:>12}" for b in backends) + ("     speedup" if len(backends) == 2 else "")
    print(head)
    for k, label in labels:
        line = f"{label:52}" + "".join(f"{rows[b][k]:12.1f}" for b in backends)
        if len(backends) == 2:
            line += f"{rows['cpp'][k] / rows['python'][k]:11.0f}x"
        print(line)


if __name__ == "__main__":
    main()
