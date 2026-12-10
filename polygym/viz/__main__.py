"""Record a built-in-bot game and write a self-contained HTML replay.

    python -m polygym.viz --tribes bardur imperius xinxi oumaji --turns 40 --out demo.html
"""
import argparse
import time

from .replay import play_bot_game


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tribes", nargs="+", default=["bardur", "imperius", "xinxi", "oumaji"])
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--turns", type=int, default=40)
    ap.add_argument("--width", type=int, default=16)
    ap.add_argument("--preset", default="continents")
    ap.add_argument("--mode", default="domination")
    ap.add_argument("--difficulty", default="normal")
    ap.add_argument("--out", default="replay.html")
    ap.add_argument("--json", default=None, help="also write the raw replay JSON here")
    a = ap.parse_args()
    t0 = time.time()
    rec = play_bot_game(a.tribes, seed=a.seed, max_turns=a.turns, map_width=a.width, map_preset=a.preset,
                        game_mode=a.mode, difficulty=a.difficulty)
    rec.save_html(a.out, title="PolyGym replay: " + ", ".join(p["name"] for p in rec.players))
    if a.json:
        rec.save_json(a.json)
    last = rec.frames[-1]
    print(f"{len(rec.frames)} frames, turn {last['turn']}, winner {last.get('winner', '-')}, "
          f"{time.time() - t0:.1f}s -> {a.out}")


if __name__ == "__main__":
    main()
