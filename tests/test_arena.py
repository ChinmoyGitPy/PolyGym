"""Matches between agents (polygym/arena.py) and the policy adapters (polygym/policies.py)."""
import numpy as np
import pytest

from polygym.arena import _parse_players, evaluate, format_table, main, play_game, tournament
from polygym.policies import (ObservationPolicy, OpponentPool, PassivePolicy, RandomPolicy, SB3Policy,
                              load_policy)

FAST = dict(max_turns=6, map_width=11)


def test_play_game_is_reproducible_and_consistent():
    a = play_game(["bot:hard", "random"], seed=4, **FAST)
    b = play_game(["bot:hard", "random"], seed=4, **FAST)
    assert (a.winner, a.turns, a.scores, a.commands) == (b.winner, b.turns, b.scores, b.commands)
    assert a.players == ["bot:hard", "random"] and a.tribes == ["imperius", "bardur"]
    assert a.truncated == (a.winner == 0) and a.turns <= FAST["max_turns"]
    assert a.leader in (0, 1, 2)


def test_all_bot_game_is_not_ended_by_the_no_real_players_rule():
    r = play_game(["bot:easy", "bot:normal"], seed=1, **FAST)
    assert r.turns == FAST["max_turns"] or r.winner          # it was actually played
    assert r.commands > 10


def test_three_seats_with_random_tribes():
    r = play_game(["random", "passive", "bot"], tribes="random_regular", seed=2, **FAST)
    assert len(r.tribes) == 3 and set(r.scores) == {1, 2, 3}


def test_evaluate_counts_and_seat_rotation():
    res = evaluate("random", "passive", n_games=4, **FAST)
    assert res["games"] == 4 and res["agent_ids"] == [1, 2, 1, 2]
    assert res["wins"] <= res["leads"] <= 4 and res["losses"] <= 4 - res["wins"]
    assert 0 <= res["lead_rate"] <= 1 and len(res["results"]) == 4


def test_tournament_table_is_complementary():
    out = tournament({"rnd": "random", "pas": "passive", "easy": "bot:easy"}, n_games=2, verbose=False, **FAST)
    t = out["table"]
    assert set(t) == {"rnd", "pas", "easy"}
    for a in t:
        for b in t[a]:
            assert t[a][b] + t[b][a] <= 1.0 + 1e-9               # ties count for nobody
    assert "rnd" in format_table(t)


def test_replay_files(tmp_path):
    html, js = tmp_path / "g.html", tmp_path / "g.json"
    play_game(["random", "bot:easy"], seed=0, replay=str(html), max_turns=3)
    play_game(["random", "bot:easy"], seed=0, replay=str(js), max_turns=3)
    assert "(bot:easy)" in html.read_text(encoding="utf-8") and js.read_text(encoding="utf-8").startswith("{")


def test_observation_policy_replaces_illegal_choices():
    pol = ObservationPolicy(lambda obs, mask: 10 ** 9)       # always out of range
    r = play_game([pol, "passive"], seed=0, max_turns=3)
    assert r.illegal[1] > 0


class FakeModel:
    """Stands in for a Stable-Baselines3 model: picks the first legal action from the mask."""
    def __init__(self, engine_like):
        from polygym.envs.gym_env import observation_space
        self.observation_space = observation_space(engine_like)
        self.action_space = type("S", (), {"n": engine_like.num_actions})()

    def predict(self, obs, action_masks=None, deterministic=True):
        return np.flatnonzero(action_masks)[-1], None


def test_sb3_policy_uses_masks_and_checks_shapes():
    from polygym import EngineConfig, PyEngine
    eng = PyEngine(EngineConfig(tribes=("imperius", "bardur")))
    pol = SB3Policy(FakeModel(eng))
    assert pol.maskable and not pol.mask_in_obs
    r = play_game([pol, "random"], seed=3, max_turns=4)
    assert r.illegal[1] == 0
    with pytest.raises(ValueError, match="different map width, number of players"):
        play_game([pol, "random", "random"], seed=3, max_turns=2)
    assert isinstance(load_policy(FakeModel(eng)), SB3Policy)


def test_opponent_pool_draws_per_episode_and_spawns_share_members():
    pool = OpponentPool(["random", "passive"], seed=0)
    picks = set()
    for s in range(20):
        pool.seed(s)
        picks.add(type(pool.current).__name__)
    assert picks == {"RandomPolicy", "PassivePolicy"}
    child = pool.spawn(seed=1)
    pool.add("random")
    assert child.policies is pool.policies and len(child.policies) == 3
    latest = OpponentPool(["passive", "random"], latest_weight=1.0)
    latest.seed(5)
    assert isinstance(latest.current, RandomPolicy)


def test_load_policy_specs():
    assert isinstance(load_policy("random"), RandomPolicy) and load_policy("random").name == "random"
    assert isinstance(load_policy("passive"), PassivePolicy)
    f = lambda engine, pid: engine.end_turn_action                       # noqa: E731
    assert load_policy(f) is f
    with pytest.raises(ValueError):
        load_policy("nonsense")


def test_cli_head_to_head_and_round_robin(capsys, tmp_path):
    main(["random", "bot:easy", "--games", "2", "--turns", "3"])
    assert "random vs bot:easy over 2 games" in capsys.readouterr().out
    main(["a=random", "random", "passive", "--games", "1", "--turns", "2", "--replay", str(tmp_path / "r.html")])
    out = capsys.readouterr().out
    assert "points:" in out and (tmp_path / "r.html").exists()
    assert list(_parse_players(["random", "random", "x=bot:hard"])) == ["random", "random#2", "x"]


def test_player_count_is_validated():
    with pytest.raises(ValueError, match="2 to 16 players"):
        play_game(["random"] * 17, tribes="random", max_turns=1)
    with pytest.raises(ValueError, match="12 tribes"):
        play_game(["random"] * 13, tribes="random_regular", max_turns=1)


def test_sb3_load_without_the_library_says_what_to_install(monkeypatch):
    import sys
    monkeypatch.setitem(sys.modules, "sb3_contrib", None)
    monkeypatch.setitem(sys.modules, "stable_baselines3", None)
    with pytest.raises(ImportError, match=r"polygym\[train\]"):
        load_policy("sb3:missing.zip")
