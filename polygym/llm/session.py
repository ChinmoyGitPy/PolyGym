"""Play PolyGym from a shell, one command at a time: for coding agents (or people) taking a seat.

A session is a game saved to disk between commands. Seats are "agent:<name>" (played through these commands) or
"bot", "bot:<difficulty>" (the built-in AI, run inside the engine). Several agents can share a game; each one
waits for its turn.

    python -m polygym.llm.session new  game.json --seats agent:alice bot:normal bot:normal bot:normal --turns 30
    python -m polygym.llm.session show game.json --seat 1      # your view and your legal actions
    python -m polygym.llm.session act  game.json --seat 1 --notes "take the village" 84211 85547 94141
    python -m polygym.llm.session wait game.json --seat 1      # blocks until it is your turn again
    python -m polygym.llm.session status game.json             # turn, scores, who is to move
    python -m polygym.llm.session rules                         # how the game works
    python -m polygym.llm.session replay game.json game.html   # rebuild the whole game for the replay viewer

`act` applies the ids in order and stops at the first one that is no longer legal (ids name a tile and an action,
so they stay valid while that action does). End your turn with the end-turn id. The session keeps each seat's
notes and recent actions and shows them with the next prompt, and logs every applied action, so `replay`
reproduces the game exactly. The game, the log and the notes are one JSON file, replaced in one step on every
save.
"""
import argparse
import base64
import json
import os
import sys
import time
from typing import List

from ..engine.api import EngineConfig, HANDICAP_BY_DIFFICULTY, make_engine
from .text import describe_action
from .agent import SYSTEM_PROMPT, build_prompt

MAX_ACTIONS_PER_TURN = 80


# ------------------------------------------------------------------------------------------------------------
# Storage
# ------------------------------------------------------------------------------------------------------------
def _state_path(path):
    return path + ".state"


def _lock(path, timeout=120.0):
    lock = path + ".lock"
    t0 = time.time()
    while True:
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.close(fd)
            return lock
        except FileExistsError:
            if time.time() - t0 > timeout:
                raise TimeoutError(f"{lock} is held; delete it if no command is running")
            time.sleep(0.05)


def _unlock(lock):
    try:
        os.remove(lock)
    except FileNotFoundError:
        pass


def _config(meta) -> EngineConfig:
    c = meta["config"]
    return EngineConfig(tribes=tuple(c["tribes"]), map_width=c["map_width"], map_preset=c["map_preset"],
                        game_mode=c["game_mode"], controllers=tuple(c["controllers"]), max_turns=c["max_turns"])


def load(path):
    with open(path, encoding="utf-8") as fh:
        meta = json.load(fh)
    engine = make_engine(_config(meta), meta.get("backend", "auto"))
    blob = meta.pop("state", None)
    if blob is not None:
        engine.set_state(base64.b64decode(blob))
    else:                                    # sessions saved before the state moved into the JSON file
        with open(_state_path(path), "rb") as fh:
            engine.set_state(fh.read())
    return meta, engine


def _replace(src, dst, attempts=100):
    """os.replace, retried: on Windows a file another process (a sync client, a virus scanner, a reader) holds
    open briefly cannot be replaced."""
    for i in range(attempts):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if i == attempts - 1:
                raise
            time.sleep(0.05)


def save(path, meta, engine):
    """Write the game and its metadata (log, notes) as one file, replaced in one step, so they never disagree."""
    data = dict(meta, state=base64.b64encode(engine.get_state()).decode("ascii"))
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(data, fh)
    _replace(tmp, path)
    try:
        os.remove(_state_path(path))
    except FileNotFoundError:
        pass


# ------------------------------------------------------------------------------------------------------------
# Game helpers
# ------------------------------------------------------------------------------------------------------------
def _over(engine):
    return engine.is_terminal() or engine.is_truncated()


def result_text(meta, engine) -> str:
    lines = []
    if engine.is_terminal():
        w = engine.winner()
        lines.append(f"GAME OVER at turn {engine.turn()}: player {w} ({_seat_name(meta, w)}) won.")
    else:
        lines.append(f"GAME OVER: cut off at turn {engine.turn()}. Ranking by score:")
    ranked = sorted(engine.player_ids, key=lambda p: (engine.is_alive(p), engine.score(p)), reverse=True)
    st = engine._state
    for rank, pid in enumerate(ranked, 1):
        p = st.player(pid)
        lines.append(f"{rank}. player {pid} {_seat_name(meta, pid)} ({engine.tribes[pid - 1]}): score {p.score}, "
                     f"{p.cities} cities, {p.kills} kills" + ("" if engine.is_alive(pid) else ", eliminated"))
    return "\n".join(lines)


def _seat_name(meta, pid):
    return meta["seats"][pid - 1] if pid and pid <= len(meta["seats"]) else "?"


def status_text(meta, engine) -> str:
    if _over(engine):
        return result_text(meta, engine)
    pid = engine.current_player()
    lines = [f"Turn {engine.turn()}, player {pid} ({_seat_name(meta, pid)}) to move."]
    for p in engine.player_ids:
        lines.append(f"- player {p} {_seat_name(meta, p)} ({engine.tribes[p - 1]}): score {engine.score(p)}"
                     + ("" if engine.is_alive(p) else ", eliminated"))
    return "\n".join(lines)


def prompt_for(meta, engine, seat) -> str:
    s = meta["seat_state"][str(seat)]
    text = build_prompt(engine, seat, s["notes"], s["recent"][-12:])
    return (text + f"\n\nUse: act --seat {seat} [--notes \"plan\"] <id> [<id> ...]. Ids run in order and stop at the "
            "first one that is no longer legal; end your turn with the end-turn id.")


def _advance_view(meta, engine, seat) -> str:
    if _over(engine):
        return result_text(meta, engine)
    if engine.current_player() != seat:
        cur = engine.current_player()
        return (f"Turn ended. Player {cur} ({_seat_name(meta, cur)}) is to move. "
                f"Run: wait --seat {seat}")
    return prompt_for(meta, engine, seat)


# ------------------------------------------------------------------------------------------------------------
# Commands
# ------------------------------------------------------------------------------------------------------------
def cmd_new(args):
    seats = list(args.seats)
    controllers = []
    for s in seats:
        if s.startswith("agent"):
            controllers.append("agent")
        elif s == "bot" or (s.startswith("bot:") and s[4:] in HANDICAP_BY_DIFFICULTY):
            controllers.append(s)
        else:
            raise SystemExit(f"seat {s!r}: use agent:<name>, bot or bot:easy|normal|hard|crazy")
    tribes = args.tribes or ["imperius", "bardur", "xinxi", "oumaji", "hoodrick", "kickoo", "luxidoor",
                             "zebasi"][:len(seats)]
    if len(tribes) != len(seats):
        raise SystemExit("one tribe per seat")
    meta = {"format": "polygym-session", "seed": args.seed, "backend": args.backend, "seats": seats,
            "config": {"tribes": tribes, "map_width": args.width, "map_preset": args.preset,
                       "game_mode": args.mode, "controllers": controllers, "max_turns": args.turns},
            "log": [], "seat_state": {str(i + 1): {"notes": "", "recent": [], "actions": 0, "rejected": 0}
                                      for i in range(len(seats))}}
    engine = make_engine(_config(meta), args.backend)
    engine.reset(args.seed)
    save(args.path, meta, engine)
    print(f"New game: {len(seats)} players, {engine.map_width}x{engine.map_width} {args.preset}, {args.mode}, "
          f"cut off at turn {args.turns}.")
    print(status_text(meta, engine))


def cmd_show(args):
    meta, engine = _load_retry(args.path)
    if _over(engine):
        print(result_text(meta, engine))
    elif engine.current_player() != args.seat:
        cur = engine.current_player()
        print(f"Not your turn: player {cur} ({_seat_name(meta, cur)}) is to move. Run: wait --seat {args.seat}")
    else:
        print(prompt_for(meta, engine, args.seat))


def cmd_act(args):
    lock = _lock(args.path)
    try:
        meta, engine = _load_retry(args.path)
        seat = args.seat
        s = meta["seat_state"][str(seat)]
        if args.notes is not None:
            s["notes"] = args.notes[:500]
        out: List[str] = []
        if _over(engine):
            print(result_text(meta, engine))
            return
        if engine.current_player() != seat:
            cur = engine.current_player()
            print(f"Not your turn: player {cur} ({_seat_name(meta, cur)}) is to move. Run: wait --seat {seat}")
            return
        turn = engine.turn()
        for a in args.actions:
            if _over(engine) or engine.current_player() != seat:
                out.append(f"skipped {a} and the rest: your turn is over")
                break
            legal = set(int(x) for x in engine.get_legal_actions())
            if a not in legal:
                s["rejected"] += 1
                out.append(f"stopped: {a} is not a legal action now (actions after it were not applied)")
                break
            desc = describe_action(engine, a, seat)
            engine.step(a)
            s["actions"] += 1
            s["recent"] = (s["recent"] + [f"turn {turn}: {desc}"])[-24:]
            meta["log"].append([seat, a])
            out.append(f"done: {desc}")
        # a runaway turn is ended for the seat
        same_turn = sum(1 for r in s["recent"] if r.startswith(f"turn {turn}:"))
        if not _over(engine) and engine.current_player() == seat and same_turn >= MAX_ACTIONS_PER_TURN:
            engine.step(engine.end_turn_action)
            meta["log"].append([seat, int(engine.end_turn_action)])
            out.append(f"turn ended automatically after {MAX_ACTIONS_PER_TURN} actions")
        save(args.path, meta, engine)
        print("\n".join(out))
        print()
        print(_advance_view(meta, engine, seat))
    finally:
        _unlock(lock)


def _load_retry(path):
    for i in range(100):
        try:
            return load(path)
        except (PermissionError, json.JSONDecodeError):
            if i == 99:
                raise
            time.sleep(0.05)


def cmd_wait(args):
    t0 = time.time()
    while True:
        meta, engine = _load_retry(args.path)
        if _over(engine) or engine.current_player() == args.seat:
            print(_advance_view(meta, engine, args.seat))
            return
        if time.time() - t0 > args.timeout:
            cur = engine.current_player()
            print(f"Still waiting: player {cur} ({_seat_name(meta, cur)}) is to move. Run wait again.")
            return
        time.sleep(1.0)


def rules_text() -> str:
    """The game rules from the LLM system prompt, without its reply-format paragraph."""
    body = SYSTEM_PROMPT.split("Answer with JSON only")[0].rstrip()
    body = body.replace("you answer with the id of the action to take next", "you apply action ids with `act`")
    return body


def cmd_rules(args):
    print(rules_text())


def cmd_status(args):
    meta, engine = _load_retry(args.path)
    print(status_text(meta, engine))


def cmd_replay(args):
    """Replay the logged actions on a fresh game with a recorder attached (the game is deterministic)."""
    from ..viz import ReplayRecorder
    with open(args.path, encoding="utf-8") as fh:
        meta = json.load(fh)
    meta.pop("state", None)
    engine = make_engine(_config(meta), meta.get("backend", "auto"))
    rec = ReplayRecorder({"seed": meta["seed"], "seats": meta["seats"]})
    engine.add_command_listener(rec)
    engine.reset(meta["seed"])
    rec.start(engine._state)
    for p, name in zip(rec.players, meta["seats"]):
        p["name"] = f"{p['name']} ({name})"
    for seat, a in meta["log"]:
        if engine.current_player() != seat:
            raise SystemExit(f"replay diverged: expected seat {seat} to move")
        engine.step(a)
    if args.out.endswith(".json"):
        rec.save_json(args.out)
    else:
        rec.save_html(args.out, " vs ".join(meta["seats"]))
    print(f"wrote {args.out} ({len(rec.frames)} frames)")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m polygym.llm.session", description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("new", help="start a game")
    p.add_argument("path")
    p.add_argument("--seats", nargs="+", required=True, help="agent:<name> | bot | bot:<difficulty>, one per seat")
    p.add_argument("--tribes", nargs="+", default=None)
    p.add_argument("--turns", type=int, default=30, help="cut the game off at this turn")
    p.add_argument("--width", type=int, default=14)
    p.add_argument("--preset", default="lakes")
    p.add_argument("--mode", default="domination")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--backend", default="auto")
    p.set_defaults(fn=cmd_new)
    for name, fn, hlp in (("show", cmd_show, "your view and legal actions"), ("wait", cmd_wait, "wait for your turn")):
        p = sub.add_parser(name, help=hlp)
        p.add_argument("path")
        p.add_argument("--seat", type=int, required=True)
        if name == "wait":
            p.add_argument("--timeout", type=float, default=600.0)
        p.set_defaults(fn=fn)
    p = sub.add_parser("act", help="apply action ids in order")
    p.add_argument("path")
    p.add_argument("--seat", type=int, required=True)
    p.add_argument("--notes", default=None, help="your plan, shown with your next prompt")
    p.add_argument("actions", nargs="*", type=int)
    p.set_defaults(fn=cmd_act)
    p = sub.add_parser("rules", help="how the game works")
    p.set_defaults(fn=cmd_rules)
    p = sub.add_parser("status", help="turn, scores and who is to move")
    p.add_argument("path")
    p.set_defaults(fn=cmd_status)
    p = sub.add_parser("replay", help="write the game for the replay viewer (.html or .json)")
    p.add_argument("path")
    p.add_argument("out")
    p.set_defaults(fn=cmd_replay)
    # Before Python 3.12, argparse gives `actions` (nargs="*") its empty match while it parses `path`, so ids written
    # after --seat/--notes come back unparsed. Collect them here so `act PATH --seat 1 12 34` works on every version.
    args, extra = ap.parse_known_args(argv)
    if extra:
        if args.cmd != "act" or not all(x.isdigit() for x in extra):
            ap.error(f"unrecognized arguments: {' '.join(extra)}")
        args.actions = list(args.actions) + [int(x) for x in extra]
    args.fn(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
