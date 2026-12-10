"""Matches between agents: your trained models, scripted policies and the built-in bots.

    from polygym.arena import play_game, evaluate, tournament

    play_game(["sb3:runs/ppo.zip", "bot:hard"], seed=1, replay="game.html")    # one game, recorded
    evaluate("sb3:runs/ppo.zip", opponents="bot:normal", n_games=50)            # win rate against a baseline
    tournament({"ppo": "sb3:runs/ppo.zip", "easy": "bot:easy", "rnd": "random"}, n_games=10)

    python -m polygym.arena ppo=sb3:runs/ppo.zip bot:hard random --games 20

A player spec is anything `polygym.policies.load_policy` accepts ("random", "passive", "sb3:<model.zip>", a
model object, a callable `policy(engine, player_id) -> int`) or "bot" / "bot:easy|normal|hard|crazy" for the
game's built-in AI. Games end when a player wins or at `max_turns`; a game cut off at `max_turns` has no
winner, and `GameResult.leader` then names the player with the highest score.
"""
import argparse
import itertools
import os
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

from .engine.api import EngineConfig, HANDICAP_BY_DIFFICULTY, make_engine
from .policies import load_policy

DEFAULT_TRIBES = ("imperius", "bardur")


def _is_bot(spec) -> bool:
    return isinstance(spec, str) and (spec == "bot" or (spec.startswith("bot:") and spec[4:] in HANDICAP_BY_DIFFICULTY))


def spec_name(spec) -> str:
    if isinstance(spec, str):
        return spec
    return getattr(spec, "name", None) or type(spec).__name__


def short_name(spec) -> str:
    """A compact label for replays: 'sb3:runs/ppo_random/model.zip' -> 'sb3:ppo_random'."""
    name = spec_name(spec)
    if name.startswith("sb3:") or name.endswith(".zip"):
        path = name[4:] if name.startswith("sb3:") else name
        stem = os.path.splitext(os.path.basename(path))[0]
        if stem in ("model", "best_model", "final") and os.path.basename(os.path.dirname(path)):
            stem = os.path.basename(os.path.dirname(path))
        return "sb3:" + stem
    return name


@dataclass
class GameResult:
    seed: int
    tribes: List[str]
    players: List[str]                  # spec name per seat
    winner: int                         # player id (seat + 1), 0 if nobody won before max_turns
    turns: int
    truncated: bool
    scores: Dict[int, int]
    alive: Dict[int, bool]
    commands: int
    seconds: float
    illegal: Dict[int, int] = field(default_factory=dict)   # illegal choices replaced by end turn, per seat

    @property
    def leader(self) -> int:
        """The winner, or after a cut-off the living player with the highest score (0 on a tie)."""
        if self.winner:
            return self.winner
        alive = [pid for pid, a in self.alive.items() if a]
        best = max((self.scores[p] for p in alive), default=None)
        top = [p for p in alive if self.scores[p] == best]
        return top[0] if len(top) == 1 else 0


def play_game(seats: Sequence, tribes: Sequence = None, seed: int = 0, *, map_width: int = 11,
              map_preset: str = "lakes", game_mode: str = "domination", max_turns: int = 50,
              obs_format: str = "onehot", replay=None, max_commands_per_turn: int = 2000,
              backend: str = "python") -> GameResult:
    """Play one game. `seats`: a player spec per seat (seat 0 moves first). `tribes`: one per seat (default
    Imperius vs Bardur for two seats, "random_regular" otherwise). `replay`: a path ending in .html or .json, or
    a `ReplayRecorder`, to record the game for the viewer. `obs_format` must match what model players were
    trained with."""
    n = len(seats)
    if tribes is None:
        tribes = DEFAULT_TRIBES if n == 2 else "random_regular"
    if not isinstance(tribes, str) and len(tribes) != n:
        raise ValueError("one tribe per seat")
    # Bots run inside the engine. Seat 1 is always driven from here (with the bot's handicap) so that a
    # replay can start before anything happens and an all-bot game is not ended by the 'no real players' rule.
    controllers = [s if _is_bot(s) and i > 0 else "agent" for i, s in enumerate(seats)]
    driven_bot = _is_bot(seats[0])
    policies = {i + 1: load_policy(s) for i, s in enumerate(seats) if not _is_bot(s)}
    eng = make_engine(EngineConfig(tribes=tribes, n_players=n if isinstance(tribes, str) else None,
                                   map_width=map_width, map_preset=map_preset, game_mode=game_mode,
                                   controllers=controllers, max_turns=max_turns, obs_format=obs_format), backend)
    recorder, out = None, None
    if replay is not None:
        from .viz import ReplayRecorder
        recorder = replay if isinstance(replay, ReplayRecorder) else ReplayRecorder()
        out = None if isinstance(replay, ReplayRecorder) else str(replay)
        recorder.meta.update(seed=seed, max_turns=max_turns, seats=[spec_name(s) for s in seats])
        eng.add_command_listener(recorder)
    t0 = time.perf_counter()
    eng.reset(seed)
    if driven_bot:
        level = seats[0].split(":")[1] if ":" in seats[0] else "normal"
        eng._state.player(1).handicap = HANDICAP_BY_DIFFICULTY[level]
    if recorder is not None:
        recorder.start(eng._state)
        for p, s in zip(recorder.players, seats):
            p["name"] = f"{p['name']} ({short_name(s)})"
    for pid, pol in policies.items():
        if hasattr(pol, "seed"):
            pol.seed(eng.policy_seed(pid))
    commands, per_turn, last = 0, 0, None
    while not eng.is_terminal() and not eng.is_truncated():
        pid = eng.current_player()
        key = (eng.turn(), pid)
        per_turn = per_turn + 1 if key == last else 1
        last = key
        if pid == 1 and driven_bot:
            eng.step_bot()
        elif per_turn > max_commands_per_turn:              # a policy that never ends its turn
            eng.step(eng.end_turn_action if eng.action_mask()[eng.end_turn_action] else int(eng.get_legal_actions()[0]))
        else:
            eng.step(policies[pid](eng, pid))
        commands += 1
    result = GameResult(seed=seed, tribes=list(eng.tribes), players=[spec_name(s) for s in seats],
                        winner=eng.winner(), turns=eng.turn(), truncated=eng.is_truncated(),
                        scores={p: eng.score(p) for p in eng.player_ids},
                        alive={p: eng.is_alive(p) for p in eng.player_ids}, commands=commands,
                        seconds=time.perf_counter() - t0,
                        illegal={p: getattr(pol, "illegal", 0) for p, pol in policies.items()})
    if out:
        title = " vs ".join(f"{t} ({short_name(s)})" for t, s in zip(result.tribes, seats))
        (recorder.save_json if out.endswith(".json") else recorder.save_html)(out, *(() if out.endswith(".json") else (title,)))
    return result


def evaluate(agent, opponents="bot:normal", n_games: int = 20, *, n_players: int = 2, tribes: Sequence = None,
             seed: int = 0, rotate_seats: bool = True, verbose: bool = False, **game_kwargs) -> Dict:
    """Play `agent` against `opponents` (one spec for every other seat, or a list) for `n_games`, moving the
    agent to the next seat each game when `rotate_seats` so that it does not always move first.
    Returns counts and rates: wins (won the game), leads (won, or led on score at the cut-off), losses
    (another player won or the agent was eliminated), mean scores, and the list of GameResults."""
    others = list(opponents) if isinstance(opponents, (list, tuple)) else [opponents] * (n_players - 1)
    n_players = len(others) + 1
    agent_policy = agent if _is_bot(agent) else load_policy(agent)
    other_policies = [o if _is_bot(o) else load_policy(o) for o in others]
    results, agent_ids, wins, leads, losses = [], [], 0, 0, 0
    agent_scores, opp_scores = [], []
    for g in range(n_games):
        seat = g % n_players if rotate_seats else 0
        seats = list(other_policies)
        seats.insert(seat, agent_policy)
        r = play_game(seats, tribes=tribes, seed=seed + g, **game_kwargs)
        pid = seat + 1
        results.append(r)
        agent_ids.append(pid)
        wins += r.winner == pid
        leads += r.leader == pid
        losses += (r.winner not in (0, pid)) or not r.alive[pid]
        agent_scores.append(r.scores[pid])
        opp_scores.append(max(s for p, s in r.scores.items() if p != pid))
        if verbose:
            outcome = "win" if r.winner == pid else "loss" if (r.winner or not r.alive[pid]) else \
                ("lead" if r.leader == pid else "behind") + f" at turn {r.turns}"
            print(f"game {g + 1:3d}  seat {seat}  {r.tribes[seat]:9s} {outcome:18s} "
                  f"score {r.scores[pid]:6d} vs {opp_scores[-1]:6d}  ({r.seconds:.1f}s)")
    n = max(n_games, 1)
    return {"games": n_games, "wins": wins, "leads": leads, "losses": losses, "win_rate": wins / n,
            "lead_rate": leads / n, "loss_rate": losses / n, "mean_score": sum(agent_scores) / n,
            "mean_best_opponent_score": sum(opp_scores) / n, "results": results, "agent_ids": agent_ids}


def tournament(players: Dict[str, object], n_games: int = 10, *, verbose: bool = True, **kwargs) -> Dict:
    """Round robin of two-player matches: every pair plays `n_games` (seats alternate). Returns
    {"table": {a: {b: lead_rate of a vs b}}, "points": {name: total leads}, "pairs": {(a, b): evaluate dict}}."""
    names = list(players)
    loaded = {k: v if _is_bot(v) else load_policy(v) for k, v in players.items()}
    table = {a: {} for a in names}
    points = {a: 0.0 for a in names}
    pairs = {}
    for a, b in itertools.combinations(names, 2):
        res = evaluate(loaded[a], loaded[b], n_games=n_games, **kwargs)
        pairs[(a, b)] = res
        b_leads = sum(1 for r, pid in zip(res["results"], res["agent_ids"]) if r.leader and r.leader != pid)
        table[a][b] = res["leads"] / n_games
        table[b][a] = b_leads / n_games
        points[a] += res["leads"]
        points[b] += b_leads
        if verbose:
            print(f"{a:>14s} vs {b:<14s}  {res['leads']:3d} - {b_leads:<3d} (wins {res['wins']}, "
                  f"cut off {sum(r.truncated for r in res['results'])})")
    return {"table": table, "points": points, "pairs": pairs}


def format_table(table: Dict[str, Dict[str, float]]) -> str:
    names = list(table)
    w = max(8, max(len(n) for n in names) + 1)
    lines = [" " * w + "".join(f"{n[:w - 1]:>{w}s}" for n in names)]
    for a in names:
        lines.append(f"{a[:w - 1]:<{w}s}" + "".join(f"{'-':>{w}s}" if a == b else f"{table[a][b]:>{w}.0%}"
                                                     for b in names))
    return "\n".join(lines)


def _parse_players(items):
    players = {}
    for it in items:
        name, _, spec = it.partition("=") if "=" in it and not it.startswith(("bot", "sb3:")) else (it, "", it)
        base, k = name, 2
        while name in players:                       # "random random" -> random, random#2
            name, k = f"{base}#{k}", k + 1
        players[name] = spec
    return players


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m polygym.arena",
                                 description="Play agents against each other: a head-to-head for two players, a "
                                             "round robin for more. Players: bot, bot:easy|normal|hard|crazy, random, "
                                             "passive, sb3:<model.zip>, optionally named as name=spec.")
    ap.add_argument("players", nargs="+")
    ap.add_argument("--games", type=int, default=10, help="games per pairing (seats alternate)")
    ap.add_argument("--tribes", nargs="+", default=None, help="tribe per seat (default imperius bardur)")
    ap.add_argument("--width", type=int, default=11)
    ap.add_argument("--preset", default="lakes")
    ap.add_argument("--mode", default="domination")
    ap.add_argument("--turns", type=int, default=50, help="cut-off turn")
    ap.add_argument("--obs", default="onehot", help="observation format the model players were trained with")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--replay", default=None, help="record the first game of the first pairing (.html or .json)")
    args = ap.parse_args(argv)
    players = _parse_players(args.players)
    if len(players) < 2:
        ap.error("need at least two players")
    kw = dict(tribes=args.tribes, map_width=args.width, map_preset=args.preset, game_mode=args.mode,
              max_turns=args.turns, obs_format=args.obs, seed=args.seed)
    names = list(players)
    if args.replay:
        r = play_game([players[names[0]], players[names[1]]], replay=args.replay,
                      **{k: v for k, v in kw.items()})
        print(f"replay of {names[0]} vs {names[1]} -> {args.replay} (winner: "
              f"{r.players[r.winner - 1] if r.winner else 'none, leader ' + (r.players[r.leader - 1] if r.leader else 'tied')})")
    if len(players) == 2:
        res = evaluate(players[names[0]], players[names[1]], n_games=args.games, verbose=True, **kw)
        print(f"\n{names[0]} vs {names[1]} over {res['games']} games: {res['wins']} wins, {res['losses']} losses, "
              f"{res['leads']} games won or led at the cut-off ({res['lead_rate']:.0%}); mean score "
              f"{res['mean_score']:.0f} vs {res['mean_best_opponent_score']:.0f}")
    else:
        out = tournament(players, n_games=args.games, **kw)
        print("\nshare of games won or led at the cut-off (row vs column):")
        print(format_table(out["table"]))
        print("\npoints:", ", ".join(f"{k} {v:g}" for k, v in sorted(out["points"].items(), key=lambda kv: -kv[1])))


if __name__ == "__main__":
    main()
