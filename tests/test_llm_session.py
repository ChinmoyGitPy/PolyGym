"""polygym.llm.session: a game played one shell command at a time, by several agents and bots."""
import json
import random
import re

from polygym.llm import session as S


def run(capsys, *argv):
    S.main([str(a) for a in argv])
    return capsys.readouterr().out


def test_agents_and_bots_play_a_whole_game_and_the_replay_matches(tmp_path, capsys):
    path = tmp_path / "game.json"
    out = run(capsys, "new", path, "--seats", "agent:a", "agent:b", "bot:easy", "--turns", 4, "--width", 11,
              "--seed", 3)
    assert "player 1 (agent:a) to move" in out
    assert "Not your turn" in run(capsys, "show", path, "--seat", 2)
    rng = random.Random(0)
    for _ in range(400):
        meta, engine = S.load(str(path))
        if engine.is_terminal() or engine.is_truncated():
            break
        seat = engine.current_player()
        assert seat in (1, 2)                                   # bots never surface
        prompt = run(capsys, "show", path, "--seat", seat)
        ids = [int(x) for x in re.findall(r"\[(\d+)\]", prompt)]
        end = int(engine.end_turn_action)
        picks = [a for a in ids if a != end]
        chosen = rng.sample(picks, min(2, len(picks))) + ([end] if rng.random() < 0.5 or not picks else [])
        out = run(capsys, "act", path, "--seat", seat, "--notes", f"plan {seat}", *chosen)
        assert "done:" in out or "stopped:" in out or "skipped" in out
    status = run(capsys, "status", path)
    assert "GAME OVER" in status
    meta = json.loads(path.read_text(encoding="utf-8"))
    assert meta["seat_state"]["1"]["notes"] == "plan 1" and meta["seat_state"]["1"]["actions"] > 0
    replay = tmp_path / "game.json.replay.json"
    assert "wrote" in run(capsys, "replay", path, replay)
    frames = json.loads(replay.read_text(encoding="utf-8"))["frames"]
    _, engine = S.load(str(path))
    final = frames[-1]["stats"]
    assert {int(k): v["score"] for k, v in final.items()} == {p: engine.score(p) for p in engine.player_ids}


def test_wait_returns_when_it_is_your_turn(tmp_path, capsys):
    path = tmp_path / "g.json"
    run(capsys, "new", path, "--seats", "agent:a", "bot:easy", "--turns", 3, "--width", 11)
    meta, engine = S.load(str(path))
    end = int(engine.end_turn_action)
    out = run(capsys, "act", path, "--seat", 1, end)
    assert "end your turn" in out                               # the bot played, it is seat 1 again
    out = run(capsys, "wait", path, "--seat", 1, "--timeout", 5)
    assert "You are player 1" in out
    assert "not a legal action" in run(capsys, "act", path, "--seat", 1, 7)
