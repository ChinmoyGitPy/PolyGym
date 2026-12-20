"""Engine API (polygym/engine/api.py) and the RL wrappers built on it."""
import random

import numpy as np
import pytest

gym = pytest.importorskip("gymnasium")

import polygym.envs  # noqa: F401  (registers PolyGym-v0)
from polygym import EngineConfig, Game, GameSettings, IllegalAction, PyEngine, derive_seed, make_engine
from polygym.engine.codec import ActionCodec
from polygym.engine.commands import EndTurnCommand
from polygym.engine.enums import MapPreset, TribeType
from polygym.engine.observation import global_feature_names, map_channel_names
from polygym.envs import PolytopiaEnv
from polygym.envs.policies import PassivePolicy, RandomPolicy


# ---- engine API -----------------------------------------------------------------------------------
def _play(engine, n, seed):
    rng = random.Random(seed)
    for _ in range(n):
        if engine.is_terminal():
            break
        legal = engine.get_legal_actions()
        engine.step(int(legal[rng.randrange(len(legal))]))


def test_one_seed_reproduces_everything(backend):
    """Every random stream comes from reset(seed): same seed -> identical maps, tribes and play."""
    cfg = EngineConfig(tribes="random", n_players=3)
    a, b = make_engine(cfg, backend), make_engine(cfg, backend)
    a.reset(11)
    b.reset(11)
    assert a.tribes == b.tribes
    _play(a, 150, 5)
    _play(b, 150, 5)
    assert a.get_state() == b.get_state()
    fresh, other = make_engine(cfg, backend), make_engine(cfg, backend)
    fresh.reset(11)
    other.reset(12)
    assert other.get_state() != fresh.get_state()        # a different seed gives a different game
    assert derive_seed(11, 1) != derive_seed(11, 2) and derive_seed(11, 1) == derive_seed(11, 1)


def test_snapshot_round_trip(backend):
    e = make_engine(EngineConfig(), backend)
    e.reset(3)
    _play(e, 40, 1)
    snap = e.get_state()
    mask = e.action_mask().copy()
    obs = e.observe(1)
    _play(e, 40, 2)
    e.set_state(snap)
    assert np.array_equal(e.action_mask(), mask)
    assert np.array_equal(e.observe(1)["map"], obs["map"])
    f = e.clone()
    _play(f, 20, 3)
    assert e.get_state() == snap                         # the clone is independent


def test_mask_matches_legal_actions_and_illegal_raises(backend):
    e = make_engine(EngineConfig(), backend)
    e.reset(0)
    legal = e.get_legal_actions()
    assert np.array_equal(np.flatnonzero(e.action_mask()), legal)
    assert e.end_turn_action in legal
    bad = int(np.flatnonzero(~e.action_mask())[0])
    with pytest.raises(IllegalAction):
        e.step(bad)


def test_bot_controllers_run_inside_the_engine(backend):
    e = make_engine(EngineConfig(controllers=("agent", "bot:hard"), max_turns=5), backend)
    e.reset(1)
    assert e.agent_ids() == [1]
    while not e.is_terminal() and not e.is_truncated():
        assert e.current_player() == 1                    # bots never surface to the caller
        e.step(e.end_turn_action)
    assert e.turn() >= 5 or e.is_terminal()


def test_observation_shapes_match_declaration(backend):
    for fmt in ("onehot", "compact"):
        e = make_engine(EngineConfig(tribes=("imperius", "bardur", "oumaji"), obs_format=fmt), backend)
        e.reset(4)
        obs = e.observe(1)
        for name, (shape, dtype) in e.observation_shapes().items():
            assert obs[name].shape == shape and obs[name].dtype == dtype
    e = make_engine(EngineConfig(), backend)
    e.reset(4)
    o = e.observe(1)
    names = map_channel_names(2)
    assert o["map"].shape[-1] == len(names)
    explored = o["map"][..., names.index("explored")]
    assert 9 <= explored.sum() <= 25                       # fog: only the capital's 5x5 at the start
    assert (o["map"][explored == 0] == 0).all()
    assert o["map"][..., names.index("unit_owner_seat0")].sum() == 1
    g = global_feature_names(2)
    assert o["global"][g.index("stars")] == e.stars(1)


# ---- codec ------------------------------------------------------------------------------------------
def test_codec_round_trips_every_legal_command():
    """Every legal command in random games has a unique integer that decodes back to the same command."""
    for map_seed, tribes in ((1, (TribeType.Imperius, TribeType.Bardur)),
                             (2, (TribeType.Oumaji, TribeType.Hoodrick, TribeType.Xinxi)),
                             (3, (TribeType.Polaris, TribeType.Aquarion))):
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
            non_end = [c for c in legal if not isinstance(c, EndTurnCommand)]
            g.step(rng.choice(non_end) if non_end and rng.random() < 0.8 else legal[-1])


# ---- Gymnasium ----------------------------------------------------------------------------------
def test_reset_is_deterministic_and_fits_space(backend):
    env = PolytopiaEnv(max_turns=10, backend=backend)
    o1, i1 = env.reset(seed=42)
    o2, i2 = env.reset(seed=42)
    for k in o1:
        assert np.array_equal(o1[k], o2[k])
    assert i1["episode_seed"] == i2["episode_seed"]
    assert env.observation_space.contains(o1)
    assert o1["map"].shape == (11, 11, len(env.unwrapped.map_channels))
    assert i1["action_mask"].any()


def test_mask_in_obs_option():
    env = PolytopiaEnv(max_turns=5, mask_in_obs=True)
    obs, info = env.reset(seed=1)
    assert np.array_equal(obs["action_mask"].astype(bool), info["action_mask"])
    assert env.observation_space.contains(obs)


def test_illegal_action_policies():
    env = PolytopiaEnv(max_turns=5)
    _, info = env.reset(seed=0)
    bad = int(np.flatnonzero(~info["action_mask"])[0])
    with pytest.raises(IllegalAction):
        env.step(bad)
    env2 = PolytopiaEnv(max_turns=5, invalid_action="penalty")
    env2.reset(seed=0)
    _, r, term, trunc, _ = env2.step(bad)
    assert r == -0.1 and not term and not trunc


def test_episode_runs_to_the_end(backend):
    env = gym.make("PolyGym-v0", tribes=("imperius", "bardur"), max_turns=8, backend=backend)
    env.reset(seed=3)
    done, steps = False, 0
    while not done:
        _, _, term, trunc, info = env.step(env.unwrapped.sample_legal_action())
        done = term or trunc
        steps += 1
        assert steps < 5000
    assert info["turn"] >= 8 or term


def test_score_reward_sums_to_score_change(backend):
    env = PolytopiaEnv(max_turns=6, opponents="passive", backend=backend)
    _, info = env.reset(seed=5)
    start = info["score"]
    total, done = 0.0, False
    while not done:
        _, r, term, trunc, info = env.step(env.sample_legal_action())
        total += r
        done = term or trunc
    terminal = (1.0 if info["winner"] == 1 else -1.0) if term else 0.0
    assert total == pytest.approx((info["score"] - start) / 1000.0 + terminal)


def test_mixed_opponents_and_second_seat():
    env = PolytopiaEnv(tribes="random_regular", n_players=3, learner_seat=1,
                       opponents=["bot:easy", RandomPolicy()], max_turns=4)
    env.reset(seed=9)
    assert env.engine.current_player() == 2 and len(set(env.engine.tribes)) == 3
    assert env.engine.controller(1) == "bot:easy" and env.engine.controller(3) == "agent"
    done = False
    while not done:
        _, _, term, trunc, _ = env.step(env.sample_legal_action())
        done = term or trunc


def test_bot_opponents(backend):
    env = PolytopiaEnv(opponents="bot:hard", max_turns=6, backend=backend)
    env.reset(seed=2)
    done = False
    while not done:
        _, _, term, trunc, _ = env.step(env.sample_legal_action())
        done = term or trunc


def test_gymnasium_env_checker(backend):
    from gymnasium.utils.env_checker import check_env
    check_env(PolytopiaEnv(max_turns=4, invalid_action="end_turn", backend=backend), skip_render_check=True)


# ---- PettingZoo ----------------------------------------------------------------------------------
def test_pettingzoo_api():
    pytest.importorskip("pettingzoo")
    from pettingzoo.test import api_test
    from polygym.envs import aec_env
    api_test(aec_env(max_turns=4), num_cycles=300, verbose_progress=False)


@pytest.mark.parametrize("controllers", [None, ("agent", "bot:normal", "agent")])
def test_pettingzoo_selfplay_game_ends(controllers, backend):
    pytest.importorskip("pettingzoo")
    from polygym.envs import aec_env
    e = aec_env(tribes=("imperius", "bardur", "oumaji"), controllers=controllers, max_turns=6, backend=backend)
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


def test_infos_never_share_the_mask_array():
    """Gymnasium's checker: data returned by reset/step must not alias (it did in 'penalty' mode)."""
    from polygym.envs import PolytopiaEnv
    env = PolytopiaEnv(max_turns=3, invalid_action="penalty")
    _, info0 = env.reset(seed=0)
    bad = int(np.flatnonzero(~info0["action_mask"])[0])
    _, r, _, _, info1 = env.step(bad)
    assert r == -0.1 and info1["action_mask"] is not info0["action_mask"]
    assert info1["action_mask"] is not env.action_masks()


def test_legal_actions_are_the_mask_entries(backend):
    env = PolytopiaEnv(tribes=("imperius", "bardur", "oumaji"), opponents="random", max_turns=4, backend=backend)
    _, info = env.reset(seed=4)
    rng = np.random.default_rng(0)
    done = False
    while not done:
        legal = env.legal_actions()
        assert legal.dtype == np.int64
        assert np.array_equal(legal, np.flatnonzero(info["action_mask"]))
        assert np.array_equal(legal, np.flatnonzero(env.action_masks()))
        legal[:] = -1                                 # a copy: the env keeps its own
        legal = env.legal_actions()
        _, _, term, trunc, info = env.step(int(legal[rng.integers(legal.size)]))
        done = term or trunc
    assert np.array_equal(env.legal_actions(), np.flatnonzero(env.action_masks()))
