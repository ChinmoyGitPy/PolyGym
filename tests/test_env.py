"""Gym wrapper: action codec, observations, the Gymnasium env and the PettingZoo AEC env."""
import random

import numpy as np
import pytest

gym = pytest.importorskip("gymnasium")

import polygym.env  # noqa: F401  (registers PolyGym-v0)
from polygym import Game, GameSettings
from polygym.codec import ActionCodec
from polygym.commands import EndTurnCommand
from polygym.enums import MapPreset, TribeType
from polygym.env import PolytopiaEnv
from polygym.observation import PLANE
from polygym.policies import PassivePolicy


def test_codec_round_trips_every_legal_command():
    """Every legal command in random games has a unique integer that decodes back to the same command."""
    for map_seed, tribes in ((1, (TribeType.Imperius, TribeType.Bardur)),
                             (2, (TribeType.Oumaji, TribeType.Hoodrick, TribeType.Xinxi))):
        g = Game.new(list(tribes), map_seed=map_seed, seed=3,
                     settings=GameSettings(map_preset=MapPreset.Lakes, map_width=11))
        codec = ActionCodec(g.state.map.width)
        rng = random.Random(map_seed)
        for _ in range(300):
            if g.is_over:
                break
            legal = g.legal_commands()
            codes = [codec.encode(c) for c in legal]
            assert len(set(codes)) == len(codes)
            for a, c in zip(codes, legal):
                assert codec.decode(a, g.state) == c
            mask = codec.mask(g.state)
            assert mask.sum() == len(legal)
            non_end = [c for c in legal if not isinstance(c, EndTurnCommand)]
            g.step(rng.choice(non_end) if non_end and rng.random() < 0.8 else legal[-1])


def test_reset_is_deterministic_and_observation_fits_space():
    env = PolytopiaEnv(max_turns=10)
    o1, i1 = env.reset(seed=42)
    o2, i2 = env.reset(seed=42)
    for k in o1:
        assert np.array_equal(o1[k], o2[k])
    assert np.array_equal(i1["action_mask"], i2["action_mask"])
    assert env.observation_space.contains(o1)
    assert i1["action_mask"].any()


def test_fog_hides_unexplored_tiles():
    """Spec 04 §5: only explored tiles are observed; at the start that is the capital's 5x5."""
    env = PolytopiaEnv(map_width=14, max_turns=5)
    obs, _ = env.reset(seed=1)
    explored = obs["tiles"][PLANE["explored"]]
    assert 9 <= explored.sum() <= 25
    assert (obs["tiles"][PLANE["terrain"]][explored == 0] == 0).all()
    assert (obs["tiles"][PLANE["unit_owner"]] == 1).sum() == 1          # just our starting unit


def test_illegal_action_policies():
    env = PolytopiaEnv(max_turns=5)
    _, info = env.reset(seed=0)
    bad = int(np.flatnonzero(~info["action_mask"])[0])
    with pytest.raises(ValueError):
        env.step(bad)
    env2 = PolytopiaEnv(max_turns=5, invalid_action="penalty")
    env2.reset(seed=0)
    _, r, term, trunc, _ = env2.step(bad)
    assert r == -0.1 and not term and not trunc


def test_episode_runs_to_truncation_with_random_play():
    env = gym.make("PolyGym-v0", tribes=("imperius", "bardur"), max_turns=8)
    obs, info = env.reset(seed=3)
    done, steps = False, 0
    while not done:
        obs, r, term, trunc, info = env.step(env.unwrapped.sample_legal_action())
        done = term or trunc
        steps += 1
        assert steps < 5000
    assert trunc or term
    assert info["turn"] >= 8 or term


def test_score_reward_sums_to_score_change():
    env = PolytopiaEnv(max_turns=6, opponents=PassivePolicy())
    _, info = env.reset(seed=5)
    start = info["score"]
    total, done = 0.0, False
    while not done:
        _, r, term, trunc, info = env.step(env.sample_legal_action())
        total += r
        done = term or trunc
    terminal = (1.0 if info["winner"] == 1 else -1.0) if term else 0.0
    assert total == pytest.approx((info["score"] - start) / 1000.0 + terminal)


def test_learner_in_second_seat_and_random_tribes():
    env = PolytopiaEnv(tribes="random_regular", n_players=3, learner_seat=1, max_turns=4)
    _, info = env.reset(seed=9)
    assert env.game.current_player.id == 2 and len(set(env.tribes)) == 3
    done = False
    while not done:
        _, _, term, trunc, info = env.step(env.sample_legal_action())
        done = term or trunc


def test_gymnasium_env_checker():
    from gymnasium.utils.env_checker import check_env
    check_env(PolytopiaEnv(max_turns=4, invalid_action="end_turn"), skip_render_check=True)


def test_pettingzoo_api():
    pytest.importorskip("pettingzoo")
    from pettingzoo.test import api_test
    from polygym.pz_env import env as make_env
    api_test(make_env(max_turns=4), num_cycles=300, verbose_progress=False)


def test_pettingzoo_selfplay_game_ends():
    pytest.importorskip("pettingzoo")
    from polygym.pz_env import env as make_env
    e = make_env(tribes=("imperius", "bardur", "oumaji"), max_turns=6)
    e.reset(seed=4)
    rng = np.random.default_rng(0)
    for agent in e.agent_iter(max_iter=20000):
        obs, reward, term, trunc, info = e.last()
        if term or trunc:
            e.step(None)
            continue
        legal = np.flatnonzero(obs["action_mask"])
        assert len(legal) > 0
        e.step(int(rng.choice(legal)))
    assert not e.agents
