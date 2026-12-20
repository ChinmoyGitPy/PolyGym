"""Observations show only what the observer's own screen shows (polygym/engine/observation.py).

Bot-vs-bot games on both backends; at many points, each player's observation in both formats is checked against
the game's own visibility rules read from the state: resources as `TileData.GetResource` gives them, and no
moved/attacked flags, DoubleReady, carried unit type or capital connection for other players' units and cities.
"""
import numpy as np
import pytest

from polygym import EngineConfig, make_engine
from polygym.engine import rules as R
from polygym.engine.enums import UnitEffect
from polygym.engine.observation import PLANE, RESOURCES, map_channel_names


def _checkpoints(backend, fmt, seed, steps=900, every=15):
    """(engine, state) at every `every`-th step of a bot-vs-bot game, for each observation format."""
    e = make_engine(EngineConfig(tribes=("imperius", "bardur"), obs_format=fmt), backend)
    e.reset(seed)
    for i in range(steps):
        if e.is_terminal():
            break
        if i % every == 0:
            yield e, e._state
        e.step_bot()


def _tiles(state, pid):
    for t in state.map.tiles:
        if t.get_explored(pid):
            yield t


@pytest.mark.parametrize("seed", [2, 7])
def test_onehot_shows_only_what_the_screen_shows(backend, seed):
    names = map_channel_names(2)
    ch = {n: i for i, n in enumerate(names)}
    res_ch = [ch["resource_" + r.name.lower()] for r in RESOURCES]
    seen = {"hidden_resource": 0, "foreign_unit_acted": 0, "foreign_city": 0}
    for e, st in _checkpoints(backend, "onehot", seed):
        for pid in (1, 2):
            m = e.observe(pid)["map"]
            for t in _tiles(st, pid):
                cell = m[t.y, t.x]
                shown = R.get_resource(st, t, pid)
                want = np.zeros(len(RESOURCES), dtype=np.float32)
                if shown is not None:
                    want[RESOURCES.index(shown)] = 1.0
                assert np.array_equal(cell[res_ch], want), (pid, t.coordinates)
                if t.resource and shown is None:
                    seen["hidden_resource"] += 1
                if t.is_city and t.owner != pid:
                    seen["foreign_city"] += 1
                    assert cell[ch["city_connected"]] == 0
                u = R.visible_unit(st, t, pid)
                if u is None:
                    continue
                if u.owner == pid:
                    assert cell[ch["unit_moved"]] == float(u.moved)
                    assert cell[ch["unit_attacked"]] == float(u.attacked)
                else:
                    seen["foreign_unit_acted"] += int(u.moved or u.attacked)
                    assert cell[ch["unit_moved"]] == 0 and cell[ch["unit_attacked"]] == 0
                    assert cell[ch["unit_effect_doubleready"]] == 0
    # the game hid something in this run, so the checks above were not vacuous
    assert seen["hidden_resource"] > 0 and seen["foreign_unit_acted"] > 0 and seen["foreign_city"] > 0, seen


@pytest.mark.parametrize("seed", [2, 7])
def test_compact_shows_only_what_the_screen_shows(backend, seed):
    double_ready = 1 << int(UnitEffect.DoubleReady)
    for e, st in _checkpoints(backend, "compact", seed):
        for pid in (1, 2):
            tiles = e.observe(pid)["tiles"]
            for t in _tiles(st, pid):
                at = (slice(None), t.y, t.x)
                v = tiles[at]
                shown = R.get_resource(st, t, pid)
                assert v[PLANE["resource"]] == (int(shown) if shown is not None else 0), (pid, t.coordinates)
                u = R.visible_unit(st, t, pid)
                if u is None:
                    continue
                flags = int(v[PLANE["unit_flags"]])
                assert flags >> 2 & 1 == int(u.promotion_level > 0)
                if u.owner == pid:
                    assert flags & 3 == int(u.moved) | int(u.attacked) << 1
                    want = int(u.passenger.type) if u.passenger is not None else 0
                    assert v[PLANE["unit_passenger"]] == want
                else:
                    assert flags & 3 == 0
                    assert v[PLANE["unit_passenger"]] == 0
                    assert int(v[PLANE["unit_effects"]]) & double_ready == 0


def test_text_view_hides_what_an_enemy_ship_carries():
    from polygym.llm.text import pretty, unit_status

    e = make_engine(EngineConfig(), "python")
    e.reset(1)
    st = e._state
    ship = next(u for t in st.map.tiles if (u := t.unit) is not None)
    ship.passenger = next(t.unit for t in reversed(st.map.tiles) if t.unit is not None and t.unit is not ship)
    try:
        assert "carrying a unit" in unit_status(st, ship, owner_view=False)
        assert f"carrying {pretty(ship.passenger.type.name)}" in unit_status(st, ship, owner_view=True)
    finally:
        ship.passenger = None
