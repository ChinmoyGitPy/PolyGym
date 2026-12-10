"""Whole-game checks: random legal play keeps the state consistent and is deterministic given the seeds."""
import collections
import hashlib
import random

import pytest

from polygym import Game, GameSettings
from polygym.engine import rules as R
from polygym.engine.enums import NATURE_PLAYER_ID, GameMode, MapPreset, TribeType


def invariants(st):
    errs = []
    for p in st.players:
        if p.id == NATURE_PLAYER_ID:
            continue
        n = sum(1 for t in st.map.tiles if t.is_city and t.owner == p.id)
        if n != p.cities:
            errs.append(f"player {p.id}: cities field {p.cities} != owned city tiles {n}")
        if p.currency < 0:
            errs.append(f"player {p.id}: negative currency {p.currency}")
    ids = collections.Counter()
    for t in st.map.tiles:
        u = t.unit
        if u is None:
            continue
        ids[u.id] += 1
        if u.coordinates != t.coordinates:
            errs.append(f"unit {u.id} thinks it is at {u.coordinates}, stands on {t.coordinates}")
        if not 0 < u.health <= R.max_health(u):
            errs.append(f"unit {u.id} health {u.health} outside (0, {R.max_health(u)}]")
    if any(v > 1 for v in ids.values()):
        errs.append("duplicate unit ids on the map")
    return errs


def fingerprint(st):
    parts = [st.current_turn, st.current_player_index, st.current_unit_id]
    for p in st.players:
        parts += [p.id, p.currency, p.score, p.cities, tuple(p.available_tech), tuple(p.known_players)]
    for t in st.map.tiles:
        parts += [t.terrain, t.owner, tuple(t.explorers), t.resource, t.has_road, t.has_route]
        if t.improvement:
            parts += [t.improvement.type, t.improvement.level, t.improvement.xp, t.improvement.production]
        if t.unit:
            parts += [t.unit.id, t.unit.type, t.unit.health, t.unit.moved, t.unit.attacked]
    return hashlib.sha256(repr(parts).encode()).hexdigest()


def play(tribes, preset, map_seed, seed, choice_seed, max_steps):
    g = Game.new(tribes, map_seed=map_seed, seed=seed,
                 settings=GameSettings(map_preset=preset, map_width=11, game_mode=GameMode.Domination))
    rng = random.Random(choice_seed)
    for step in range(max_steps):
        if g.is_over:
            break
        cmds = g.legal_commands()
        assert cmds, "a running game always offers at least one legal command"
        non_end = [c for c in cmds if type(c).__name__ != "EndTurnCommand"]
        cmd = rng.choice(non_end) if non_end and rng.random() < 0.8 else cmds[-1]
        g.step(cmd)
        errs = invariants(g.state)
        assert not errs, f"step {step} after {cmd}: {errs}"
    return g


GAMES = [
    ((TribeType.Imperius, TribeType.Bardur), MapPreset.Lakes, 12345, 7, 0),
    ((TribeType.Xinxi, TribeType.Oumaji, TribeType.Hoodrick), MapPreset.Continents, 99, 3, 1),
    ((TribeType.Luxidoor, TribeType.Vengir), MapPreset.Dryland, 2024, 11, 2),
    ((TribeType.Kickoo, TribeType.Zebasi), MapPreset.Archipelago, 31337, 5, 3),
    ((TribeType.Aimo, TribeType.Quetzali, TribeType.Yadakk, TribeType.Imperius), MapPreset.Pangea, 777, 9, 4),
]


@pytest.mark.parametrize("tribes,preset,map_seed,seed,choice_seed", GAMES)
def test_random_play_keeps_invariants(tribes, preset, map_seed, seed, choice_seed):
    play(tribes, preset, map_seed, seed, choice_seed, max_steps=250)


def test_same_seeds_and_choices_give_identical_games():
    """Spec 09 §7: with fixed map seed and GameState.Seed, the engine is deterministic."""
    a = play(*GAMES[0], max_steps=200)
    b = play(*GAMES[0], max_steps=200)
    assert fingerprint(a.state) == fingerprint(b.state)


def test_map_seed_changes_the_map():
    a = Game.new([TribeType.Imperius, TribeType.Bardur], map_seed=1, seed=1)
    b = Game.new([TribeType.Imperius, TribeType.Bardur], map_seed=2, seed=1)
    assert [t.terrain for t in a.state.map.tiles] != [t.terrain for t in b.state.map.tiles]


def test_clone_is_independent():
    g = Game.new([TribeType.Imperius, TribeType.Bardur], map_seed=5, seed=5)
    h = g.clone()
    g.step(g.legal_commands()[0])
    assert fingerprint(g.state) != fingerprint(h.state) or len(g.state.command_stack) != len(h.state.command_stack)
