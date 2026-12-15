"""The C++ engine (polygym._core) against the Python engine: same config and seed -> identical games.

Every check compares the full game state (tiles, units, players, diplomacy, bot opinion caches, pending triggers),
the action mask, both observation formats and the ASCII render (tests/parity.py). For a longer run use
`python scripts/cpp_parity.py --games 500 --steps 600`.
"""
import random

import numpy as np
import pytest

from polygym.engine.api import EngineConfig, IllegalAction, PyEngine, cpp_available
from tests.parity import engine_difference, play_both

pytestmark = pytest.mark.skipif(not cpp_available(), reason="C++ engine (polygym._core) not built")

PRESETS = ["lakes", "dryland", "continents", "archipelago", "waterworld", "pangea"]
MODES = ["domination", "perfection", "glory", "might"]


def _random_config(rng, **over):
    n = rng.choice([2, 2, 3, 4, 6, 8, 12, 16])
    kw = dict(tribes="random" if n <= 16 else "random_regular", n_players=n, map_width=rng.choice([11, 13, 16, 20]),
              map_preset=rng.choice(PRESETS), game_mode=rng.choice(MODES))
    kw.update(over)
    return EngineConfig(**kw)


def test_new_games_are_identical():
    """Map generation, setup and the opening state for many seeds, sizes, presets and tribe sets."""
    from polygym.engine.cpp_backend import CppEngine
    rng = random.Random(7)
    for i in range(60):
        cfg = _random_config(rng)
        py, cpp = PyEngine(cfg), CppEngine(cfg)
        seed = rng.randrange(1 << 31)
        py.reset(seed)
        cpp.reset(seed)
        d = engine_difference(py, cpp, observe=i % 4 == 0)
        assert d is None, f"{cfg} seed={seed}: {d}"


@pytest.mark.parametrize("game", range(8))
def test_random_play_is_identical(game):
    rng = random.Random(100 + game)
    ctrl_pool = ["agent", "agent", "bot:easy", "bot:normal", "bot:hard", "bot:crazy"]
    n = rng.choice([2, 3, 4])
    controllers = ["agent"] + [rng.choice(ctrl_pool) for _ in range(n - 1)]
    cfg = _random_config(rng, n_players=n, controllers=controllers, max_turns=30,
                         obs_format=rng.choice(["onehot", "compact"]))
    steps, d = play_both(cfg, rng.randrange(1 << 30), 150, policy_seed=game, bot_share=0.3)
    assert d is None, f"{cfg}: {d}"


@pytest.mark.parametrize("level", ["easy", "hard"])
def test_bot_games_are_identical(level):
    """Whole bot-vs-bot games: every command of every seat is the built-in bot's."""
    cfg = EngineConfig(tribes="random_regular", n_players=3, map_width=12, map_preset="continents",
                       controllers=("agent", f"bot:{level}", f"bot:{level}"), max_turns=25)
    steps, d = play_both(cfg, 11, 4000, policy_seed=0, observe=False, bot_share=1.0)
    assert d is None, d


def test_describe_and_bot_commands_match():
    from polygym.engine.cpp_backend import CppEngine
    cfg = EngineConfig(tribes=("xinxi", "aquarion", "polaris"), controllers=("agent", "agent", "bot:normal"))
    py, cpp = PyEngine(cfg), CppEngine(cfg)
    py.reset(5)
    cpp.reset(5)
    rng = random.Random(5)
    for _ in range(40):
        legal = py.get_legal_actions()
        assert [py.describe_action(int(a)) for a in legal] == [cpp.describe_action(int(a)) for a in legal]
        assert py.bot_action_command() == cpp.bot_action_command()
        a = int(legal[rng.randrange(len(legal))])
        py.step(a)
        cpp.step(a)
    assert engine_difference(py, cpp) is None


def test_cpp_snapshots_clone_and_errors():
    from polygym.engine.cpp_backend import CppEngine
    e = CppEngine(EngineConfig(controllers=("agent", "bot:hard")))
    e.reset(3)
    snap = e.get_state()
    mask = e.action_mask().copy()
    f = e.clone()
    rng = np.random.default_rng(0)
    for _ in range(30):
        f.step(int(rng.choice(f.get_legal_actions())))
    assert e.get_state() == snap and np.array_equal(e.action_mask(), mask)
    e.set_state(f.get_state())
    assert e.get_state() == f.get_state()
    with pytest.raises(IllegalAction):
        e.step(int(np.flatnonzero(~e.action_mask())[0]))
    py = PyEngine(EngineConfig())
    py.reset(0)
    with pytest.raises(ValueError):          # snapshots are backend-specific
        e.set_state(py.get_state())


def test_replays_are_identical():
    """A replay recorded on the C++ engine (listeners get Python copies of the state) equals the Python one."""
    from polygym.viz import play_bot_game
    a = play_bot_game(["bardur", "imperius", "xinxi"], seed=3, max_turns=6, map_width=12, backend="python")
    b = play_bot_game(["bardur", "imperius", "xinxi"], seed=3, max_turns=6, map_width=12, backend="cpp")
    assert a.to_dict() == b.to_dict()
