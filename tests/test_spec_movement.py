"""Movement, terrain access and pathfinding (spec 04, spec 10 §4)."""
from polygym.engine import rules as R
from polygym.engine.commands import MoveCommand
from polygym.engine.enums import ImprovementType, TechType, Terrain, UnitEffect, UnitType
from polygym.engine.gamedata import DATA
from polygym.engine.state import ImprovementState
from tests.builder import add_city, add_unit, blank_state, game


def test_unlocked_movements_adds_water_with_ocean():
    """GetUnlockedMovements 0x02806ebc: Ocean without Water appends Water."""
    st = blank_state(techs=[TechType.Basic, TechType.Sailing])
    moves = DATA.unlocked_movements(st.player(1))
    assert Terrain.Ocean in moves and Terrain.Water in moves


def test_warrior_moves_one_tile_on_field():
    """Spec 04 §1, spec 10 §4.2: movement 1 -> budget 10, every field neighbour reachable."""
    st = blank_state()
    u = add_unit(st, 1, UnitType.Warrior, (4, 4))
    assert sorted(R.move_options(st, u)) == sorted(t.coordinates for t in st.neighbors((4, 4)))


def test_forest_ends_movement_but_is_reachable():
    """Spec 04 §3.11: Mountain/Forest cost 1000 (finish-only), still offered as a destination."""
    st = blank_state(techs=[TechType.Basic, TechType.Riding])
    st.tile((5, 4)).terrain = Terrain.Forest
    u = add_unit(st, 1, UnitType.Rider, (4, 4))
    opts = R.move_options(st, u)
    assert (5, 4) in opts and (6, 4) in opts             # (6,4) through the open field (5,3)/(5,5)
    st2 = blank_state(techs=[TechType.Basic, TechType.Riding])
    for y in range(9):
        st2.tile((5, y)).terrain = Terrain.Forest
    u2 = add_unit(st2, 1, UnitType.Rider, (4, 4))
    assert (6, 4) not in R.move_options(st2, u2)


def test_mountain_requires_climbing():
    """Spec 04 §2: terrain must be in GetUnlockedMovements (Climbing unlocks Mountain)."""
    st = blank_state()
    st.tile((5, 4)).terrain = Terrain.Mountain
    u = add_unit(st, 1, UnitType.Warrior, (4, 4))
    assert (5, 4) not in R.move_options(st, u)
    st.player(1).available_tech.append(TechType.Climbing)
    assert (5, 4) in R.move_options(st, u)


def test_zone_of_control_stops_movement():
    """Spec 04 §3.3: entering a tile next to a visible enemy costs 1000."""
    st = blank_state(techs=[TechType.Basic, TechType.Riding])
    u = add_unit(st, 1, UnitType.Rider, (2, 4))
    add_unit(st, 2, UnitType.Warrior, (4, 4))
    s = R.settings_for_unit(st, u)
    assert R.movement_cost(st, st.tile((3, 4)), st.tile((2, 4)), s) == 1000
    opts = R.move_options(st, u)
    assert (3, 4) in opts and (4, 3) not in opts and (4, 5) not in opts


def test_roads_cost_half():
    """Spec 04 §3.9 HasRoadTo: road-to-road (or city) costs 5, so a 1-move unit goes 2 tiles."""
    st = blank_state()
    for x in (2, 3, 4):
        st.tile((x, 2)).has_road = True
    u = add_unit(st, 1, UnitType.Warrior, (2, 2))
    assert (4, 2) in R.move_options(st, u)


def test_unexplored_tiles_are_inaccessible():
    """Spec 10 §4.3 step 2: IsTileAccessible rejects tiles the player has not explored."""
    st = blank_state(explored=False)
    u = add_unit(st, 1, UnitType.Warrior, (4, 4))
    assert R.move_options(st, u) == []


def test_move_command_requires_path_and_marks_moved():
    """Spec 02 §3 MoveCommand.IsValid/Execute 0x0279b014."""
    st = blank_state()
    u = add_unit(st, 1, UnitType.Warrior, (4, 4))
    g = game(st)
    assert not MoveCommand(1, u.id, (4, 4), (6, 4)).is_valid(st)[0]
    g.step(MoveCommand(1, u.id, (4, 4), (5, 4)))
    assert st.tile((5, 4)).unit is u and u.moved and not u.attacked
    assert u.can_attack()                                # Dash


def test_port_embarks_land_unit():
    """Spec 04 §3.1 / §4 EmbarkAction 0x0276a0e8: a land unit entering an own port becomes a boat."""
    st = blank_state(techs=[TechType.Basic, TechType.Fishing])
    add_city(st, 1, (2, 2), capital=True)
    st.tile((3, 2)).terrain = Terrain.Water
    st.tile((3, 2)).improvement = ImprovementState(ImprovementType.Port, owner=1)
    st.tile((4, 2)).terrain = Terrain.Water
    u = add_unit(st, 1, UnitType.Warrior, (2, 2))
    assert (3, 2) in R.move_options(st, u)
    game(st).step(MoveCommand(1, u.id, (2, 2), (3, 2)))
    boat = st.tile((3, 2)).unit
    assert boat.type == UnitType.Transportship and boat.passenger is u and boat.moved and boat.attacked


def test_poison_reduces_movement_to_min_one():
    """Spec 04 §1.4 GetMovement 0x027e4bc4: Poisoned -> max(1, movement - 1)."""
    st = blank_state(techs=[TechType.Basic, TechType.Riding])
    u = add_unit(st, 1, UnitType.Rider, (4, 4))
    u.add_effect(UnitEffect.Poisoned)
    assert R.get_movement(st, u) == 1
