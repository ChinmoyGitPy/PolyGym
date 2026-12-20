"""The C++ engine lists legal commands with a fast enumeration (legal.cpp legal_commands_fast) that skips checks the
enumeration already settles. `set_legal_check(True)` compares every list with the validate-every-candidate reference
and raises on any difference; these games run with it on. For a longer run see the scratchpad tool legal_check.py
(several hundred thousand decisions)."""
import random

import numpy as np
import pytest

from polygym.engine.api import EngineConfig, cpp_available, make_engine

pytestmark = pytest.mark.skipif(not cpp_available(), reason="C++ engine (polygym._core) not built")

PRESETS = ["lakes", "dryland", "continents", "archipelago", "waterworld", "pangea"]
MODES = ["domination", "perfection", "glory", "might"]


@pytest.fixture
def legal_check():
    from polygym import _core
    _core.set_legal_check(True)
    yield
    _core.set_legal_check(False)


@pytest.mark.parametrize("seed", range(6))
def test_fast_legal_commands_equal_the_reference(legal_check, seed):
    rng = random.Random(seed)
    n = rng.choice([2, 3, 4])
    cfg = EngineConfig(tribes="random", n_players=n, map_width=rng.choice([11, 14, 16]),
                       map_preset=rng.choice(PRESETS), game_mode=rng.choice(MODES), max_turns=40)
    e = make_engine(cfg, backend="cpp")
    e.reset(1000 + seed)
    pick = np.random.default_rng(seed)
    end_turn = e.end_turn_action
    for _ in range(1500):
        if e.is_terminal() or e.is_truncated():
            break
        legal = e.get_legal_actions()                  # raises on any difference from the reference
        if end_turn in legal and pick.random() < 0.15:
            e.step(end_turn)
        else:
            e.step(int(legal[pick.integers(len(legal))]))
