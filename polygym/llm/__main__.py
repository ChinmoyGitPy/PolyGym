"""Watch Claude play one game: python -m polygym.llm [--opponent bot:normal] [--turns 20] [--replay game.html]

Prints every decision with the model's notes, then the result and the tokens used. Needs the Anthropic SDK
(pip install "polygym[llm]") and credentials (`ant auth login`, or ANTHROPIC_API_KEY).
"""
import argparse
import sys

from ..arena import play_game
from .agent import LLMPolicy
from .claude import DEFAULT_MODEL, AnthropicLLM


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m polygym.llm", description=__doc__.splitlines()[0])
    ap.add_argument("--model", default=DEFAULT_MODEL, help=f"Claude model id (default {DEFAULT_MODEL})")
    ap.add_argument("--effort", default="medium", choices=["low", "medium", "high", "xhigh", "max"])
    ap.add_argument("--opponent", default="bot:normal", help="any arena spec: bot:easy|normal|hard|crazy, random, ...")
    ap.add_argument("--tribes", nargs="*", default=None, help="one tribe per seat (default imperius bardur)")
    ap.add_argument("--turns", type=int, default=20, help="cut the game off at this turn")
    ap.add_argument("--width", type=int, default=11, help="map width")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-actions-per-turn", type=int, default=40)
    ap.add_argument("--replay", default=None, help="write the game to this .html or .json file")
    ap.add_argument("--quiet", action="store_true", help="do not print every decision")
    args = ap.parse_args(argv)

    llm = AnthropicLLM(args.model, effort=args.effort)
    player = LLMPolicy(llm, max_actions_per_turn=args.max_actions_per_turn, verbose=not args.quiet,
                       name=f"llm:{args.model}")
    r = play_game([player, args.opponent], tribes=args.tribes or None, seed=args.seed, map_width=args.width,
                  max_turns=args.turns, replay=args.replay)
    result = ("won" if r.winner == 1 else "lost" if r.winner else
              f"cut off at turn {r.turns}: score {r.scores[1]} vs {r.scores[2]}")
    print(f"\n{r.players[0]} vs {r.players[1]}: {result}")
    u = llm.usage
    print(f"{u['requests']} requests, {u['input_tokens']:,} input tokens ({u['cache_read_input_tokens']:,} from "
          f"cache), {u['output_tokens']:,} output tokens; {player.illegal} unusable replies, {player.errors} failed "
          "calls")
    if args.replay:
        print(f"replay: {args.replay}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
